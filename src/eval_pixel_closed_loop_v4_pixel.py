"""End-to-end latent-edit -> pixel-decode evaluation for Inc-JEPA V4.

Locked test latents/frames are the Phase-1 V2-validation seeds.  Methods:
Global Recompute Oracle, Naive V2, V3 Phase-2 automatic sparse refresh, and
Toonflow User-Guided Spatial Lock.  Toonflow directly reuses original pixels
outside its cumulative user-selected spatial cells; other methods decode the
full frame.

Metric references:
  * Edited-region PSNR/SSIM/L1: predicted pixels inside the cumulative user
    region vs the true counterfactual (edited) frames at horizon K.
  * Background PSNR/flicker: predicted background outside the cumulative user
    region vs the un-edited original K=0 video, mirroring the V3 latent
    zero-drift-to-baseline criterion.  Toonflow pastes those original pixels
    into the background, so its background error is exactly zero by
    construction; all other methods are decoded on the full frame.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import (  # noqa: E402
    CHECKPOINT_DIR,
    QWEN_DIR,
    RESULTS_DIR,
    check_available_disk,
    collect_environment,
    configure_environment,
    project_disk_report,
    write_json,
)

configure_environment()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from baseline_residual_reuse_v3_bench import cuda_timed  # noqa: E402
from cascading_data_v3 import load_cascade_meta, load_cascade_payload  # noqa: E402
from eval_benchmark_v3_bench import rollout_cached  # noqa: E402
from eval_cascading_v3 import make_step_context  # noqa: E402
from model_cascading_v3_p2 import CascadingJEPAV3P2  # noqa: E402
from model_inc_jepa import IncJEPAConfig, cuda_memory_report, set_cuda_memory_limit  # noqa: E402
from pixel_data_v4_pixel import resize_frames_batch  # noqa: E402
from pixel_decoder_v4_pixel import (  # noqa: E402
    SpatioTemporalPixelDecoder,
    parameter_count,
    ssim_map,
)
from toonflow_interactive_lock_v3_bench import rollout_toonflow_lock  # noqa: E402


P2_CKPT = PROJECT_ROOT / "checkpoints_v3_p2" / "checkpoint-best_v3_p2"
DECODER_CKPT = PROJECT_ROOT / "checkpoints_v4_pixel" / "pixel_decoder_best_v4_pixel.pt"
METHODS = ["oracle", "naive", "v3_phase2", "toonflow_lock"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", nargs="+", type=int, default=[32, 64])
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    p.add_argument("--figure", type=str, default=str(RESULTS_DIR / "fig_pixel_rollout_comparison_v4_pixel.png"))
    p.add_argument("--result-prefix", type=str, default="pixel_closed_loop_v4_pixel")
    p.add_argument("--visual-seq", type=int, default=1024)
    p.add_argument("--visual-base", type=int, default=0)
    return p.parse_args()


@torch.inference_mode()
def build_gt_frames(payload, meta, T):
    """Re-render locked simulator trajectories in RAM only (never written)."""
    from prepare_cascading_data_v3 import simulate_cumulative
    from stage2_extract_latents import Simulator

    sim = Simulator()
    out = []
    n = int(payload["n_base"])
    for b in range(n):
        bm = meta["base"][b]
        s0 = np.asarray(bm["initial_state"], dtype=np.float64)
        theta = float(bm["approach_theta"])
        schedule = [int(x) for x in bm["schedule_frames"]]
        instructions = [int(x) for x in bm["instructions"]]
        per_k = []
        for K in range(9):
            roll = simulate_cumulative(
                sim, s0, theta, T, schedule, instructions, K, keep_frames=True
            )
            per_k.append(roll["frames"])
        out.append(per_k)
        if b == 0 or (b + 1) % 8 == 0 or b + 1 == n:
            print(f"[gt] T={T} state {b+1}/{n}", flush=True)
    sim.close()
    return out


@torch.inference_mode()
def vit_encode_frames(vit, frames_u8: np.ndarray, device: torch.device):
    """Same frozen ViT-L/16 pooling as the V2/V3 latent pipeline."""
    x = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False).to(torch.bfloat16).to(device)
    feat = vit.forward_features(x)
    if feat.ndim != 3:
        raise RuntimeError(f"Unexpected ViT feature shape {tuple(feat.shape)}")
    patches = feat[:, 1:, :] if feat.shape[1] == 197 else feat
    if patches.shape[1] != 196:
        raise RuntimeError(f"Unexpected ViT token count {patches.shape[1]}")
    T = frames_u8.shape[0]
    grid = patches.reshape(T, 14, 14, 1024).permute(0, 3, 1, 2)
    pooled = F.adaptive_avg_pool2d(grid, (4, 8)).flatten(2).transpose(1, 2)
    return pooled


def edit_pixel_mask(meta, T: int, b: int, K: int, device: torch.device) -> torch.Tensor:
    """Pixels in the cumulative user-selected 4x8 cells after K edits."""
    cells = torch.zeros(4, 8, dtype=torch.bool)
    for s in range(K):
        q = torch.tensor(meta["steps"][b][s]["query_natural"], dtype=torch.long)
        cells.view(-1)[q % 32] = True
    pix = cells.repeat_interleave(64, dim=0).repeat_interleave(32, dim=1)
    return pix.to(device)


def frames_to_256(frames_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(frames_u8)).permute(0, 3, 1, 2).unsqueeze(0)
    return resize_frames_batch(x, 256).to(device)


def pixel_metrics(
    pred: torch.Tensor,
    true_edit: torch.Tensor,
    edit_mask: torch.Tensor,
    true_orig: torch.Tensor | None = None,
):
    """Pixel metrics for one K-step prediction.

    Edited-region fidelity is measured against the true counterfactual frame
    ``true_edit`` at horizon K.  Background zero-drift is measured against the
    un-edited original video ``true_orig`` (K=0), mirroring the V3 latent
    benchmark where Toonflow-locked tokens are compared with the no-edit
    baseline z0.  This is essential: Toonflow pastes original pixels outside
    the cumulative user region, so comparing its background against the edited
    ground truth (or pasting that ground truth) would be test leakage.

    pred/true_* [1,T,3,256,256] in [0,1]; edit_mask [256,256] bool.
    """
    p = pred[0].float()
    t = true_edit[0].float()
    t_orig = true_orig[0].float() if true_orig is not None else t
    T, C, H, W = p.shape
    diff = p - t
    bg_mask = ~edit_mask
    # edited-region metrics
    pe = p[:, :, edit_mask]
    te = t[:, :, edit_mask]
    de = pe - te
    edit_mse = float(de.pow(2).mean().item())
    edit_l1 = float(de.abs().mean().item())
    edit_psnr = -10.0 * math.log10(max(edit_mse, 1e-12))
    sm = ssim_map(p, t)
    edit_ssim = float(sm[:, :, edit_mask].mean().item())
    # background metrics
    pb = p[:, :, bg_mask]
    tb = t_orig[:, :, bg_mask]
    db = pb - tb
    bg_mse = float(db.pow(2).mean().item())
    if bg_mask.any():
        bg_psnr = -10.0 * math.log10(bg_mse) if bg_mse > 0 else float("inf")
    else:
        bg_psnr = float("nan")
    bg_l1 = float(db.abs().mean().item())
    sm_bg = float(sm[:, :, bg_mask].mean().item())
    # temporal error variance per background pixel/channel
    if bg_mask.any():
        flicker = float(db.var(dim=0, unbiased=False).mean().item())
    else:
        flicker = 0.0
    return {
        "edit_MSE": edit_mse,
        "edit_PSNR": edit_psnr,
        "edit_SSIM": edit_ssim,
        "edit_L1": edit_l1,
        "bg_MSE": bg_mse,
        "bg_PSNR": bg_psnr,
        "bg_SSIM": sm_bg,
        "bg_L1": bg_l1,
        "bg_flicker_var": flicker,
        "bg_flicker_var_2552": flicker * (255.0 ** 2),
        "bg_pixels": int(bg_mask.sum().item()),
        "edit_pixels": int(edit_mask.sum().item()),
        "frames": int(T),
    }


def make_records_for_latent_rows(
    method, decoder, payload, meta, b, T, rows, true_frames, edit_masks, device,
    vit_ms, visual_capture, selected_visual=False, visual_Ks=None,
):
    recs = []
    decode_cum = 0.0
    orig256 = frames_to_256(true_frames[0], device)
    for row in rows:
        K = int(row["K"])
        z = row["z_state"]
        true256 = frames_to_256(true_frames[K], device)
        edit_mask = edit_masks[K]
        bg_mask = ~edit_mask

        def fn():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = decoder(z.reshape(1, T, 32, 1024).float().to(device))
            pred = pred.float()
            if method == "toonflow_lock":
                pred = pred.clone()
                # Reuse the un-edited original pixels outside the cumulative
                # user-selected region (never the edited ground truth).
                pred[..., bg_mask] = orig256[..., bg_mask]
            return pred

        dec_ms, pred = cuda_timed(fn)
        decode_cum += dec_ms
        met = pixel_metrics(pred, true256, edit_mask, orig256)
        latent_ms = float(row["latent_cold_ms"])
        e2e = float(vit_ms + latent_ms + decode_cum)
        rec = {
            "seq_len": int(T * 32), "T": int(T), "K": K, "method": method,
            "base_index": int(b), **met,
            "vit_encode_ms": float(vit_ms),
            "latent_cold_ms": latent_ms,
            "decode_ms": float(dec_ms),
            "decode_cum_ms": float(decode_cum),
            "e2e_ms": e2e,
        }
        recs.append(rec)
        if selected_visual and visual_Ks and K in visual_Ks and method in ("oracle", "toonflow_lock"):
            visual_capture[(K, method)] = {
                "true": true256[0, -1].detach().cpu(),  # [3,H,W] final frame
                "orig": orig256[0, -1].detach().cpu(),  # [3,H,W] un-edited K=0 frame
                "pred": pred[0, -1].detach().cpu(),
                "bg_mask": bg_mask.detach().cpu(),
            }
    return recs


def latent_rows_oracle(model, payload, meta, b, contexts, device):
    from eval_cascading_v3 import oracle_step, make_step_context

    z = payload["latent"][b, 0].float().to(device).unsqueeze(0)
    times = []
    rows = []
    for s in range(8):
        ms, zn = cuda_timed(lambda: oracle_step(model, z, contexts[s]))
        times.append(float(ms))
        z = zn
        rows.append({
            "K": s + 1, "z_state": z, "latent_cold_ms": float(sum(times)),
            "instruction": int(contexts[s]["instruction"]),
        })
    return rows


def main():
    args = parse_args()
    print("=" * 80)
    print("Inc-JEPA V4.0 end-to-end pixel closed-loop evaluation")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    check_available_disk(min_free_gb=25.0)
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("V4 pixel eval requires CUDA torch.")
    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    torch.manual_seed(20261231)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if not DECODER_CKPT.exists():
        raise FileNotFoundError(f"Pixel decoder checkpoint missing: {DECODER_CKPT}")
    datasets = {}
    for T in args.lengths:
        payload = load_cascade_payload("eval", T)
        meta = load_cascade_meta("eval", T)
        n = int(payload["n_base"])
        if args.max_samples > 0:
            n = min(n, args.max_samples)
        datasets[T] = (payload, meta, n)
        print(f"[data] locked T={T} Seq={T*32} states={n}")

    # Ground-truth pixels are re-rendered in RAM only.
    t_gt = time.perf_counter()
    gt_frames = {}
    for T, (payload, meta, n) in datasets.items():
        all_gt = build_gt_frames(payload, meta, T)
        gt_frames[T] = [all_gt[b] for b in range(n)]
        # keep only first n states when max_samples is used
        del all_gt
    print(f"[gt] frames rendered in {time.perf_counter()-t_gt:.1f}s (RAM only)", flush=True)

    # Shared one-time ViT encoding latency for the initial (K=0) sequence.
    from stage2_extract_latents import build_vit, ensure_vit_weights

    vit = build_vit(ensure_vit_weights(), device)
    vit_times = {}
    with torch.inference_mode():
        # warm up kernels
        for T in args.lengths:
            sample_frames = gt_frames[T][0][0]
            _ = vit_encode_frames(vit, sample_frames, device)
        for T in args.lengths:
            for b in range(datasets[T][2]):
                ms, _ = cuda_timed(lambda: vit_encode_frames(vit, gt_frames[T][b][0], device))
                vit_times[(T, b)] = float(ms)
                print(f"[vit-timing] T={T} b={b} {ms:.1f}ms", flush=True)
    del vit
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[vit-timing] mean T32={np.mean([v for (T,_),v in vit_times.items() if T==32]):.1f}ms "
          f"T64={np.mean([v for (T,_),v in vit_times.items() if T==64]):.1f}ms", flush=True)

    # Load decoder
    ckpt = torch.load(DECODER_CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    decoder = SpatioTemporalPixelDecoder(
        latent_dim=int(cfg.get("latent_dim", 1024)),
        base_channels=int(cfg.get("base_channels", 384)),
        lowres_blocks=int(cfg.get("lowres_blocks", 7)),
        output_size=int(cfg.get("output_size", 256)),
    ).to(device)
    decoder.load_state_dict(ckpt["model_state_dict"], strict=True)
    decoder.eval()
    for p in decoder.parameters():
        p.requires_grad_(False)
    print(f"[decoder] loaded {DECODER_CKPT} params={parameter_count(decoder):,} "
          f"val_psnr={ckpt.get('val_psnr')} val_ssim={ckpt.get('val_ssim')}")

    # Precompute pixel masks on device.
    edit_masks_all = {}
    for T, (payload, meta, n) in datasets.items():
        for b in range(n):
            for K in range(1, 9):
                edit_masks_all[(T, b, K)] = edit_pixel_mask(meta, T, b, K, device)

    # Build model stack: V2 for oracle/naive, then P2 for v3_phase2/toonflow.
    config = IncJEPAConfig.load(CHECKPOINT_DIR / "checkpoint-best" / "config.json")
    config.llm_path = str(QWEN_DIR)
    config.max_vram_gb = args.max_vram_gb
    config.gradient_checkpointing = False
    model = CascadingJEPAV3P2(config)
    model.load_checkpoint(CHECKPOINT_DIR / "checkpoint-best")
    model.eval()
    records: List[Dict[str, Any]] = []
    visual_capture = {}
    visual_Ks = {1, 2, 4, 8}
    visual_seq = int(args.visual_seq)
    visual_base = int(args.visual_base)
    selected_visual_for = set()

    def run_method_stage(method, stage):
        for T, (payload, meta, n) in datasets.items():
            for b in range(n):
                contexts = [make_step_context(payload, meta, b, s, device) for s in range(8)]
                if method == "oracle":
                    rows = latent_rows_oracle(model, payload, meta, b, contexts, device)
                elif method in ("naive", "v3_phase2"):
                    selector = "naive" if method == "naive" else "p2"
                    rows = []
                    for row in rollout_cached(model, payload, meta, b, contexts, device, selector):
                        rows.append({
                            "K": int(row["K"]),
                            "z_state": row["z_state"],
                            "latent_cold_ms": float(row["flat"]["cold_ms"]),
                            "instruction": int(row["instruction"]),
                        })
                elif method == "toonflow_lock":
                    res = rollout_toonflow_lock(model, payload, b, contexts, device)
                    rows = [
                        {
                            "K": int(r["K"]), "z_state": r["z_state"],
                            "latent_cold_ms": float(r["cold_ms"]),
                            "instruction": int(r["instruction"]),
                        }
                        for r in res["rows"]
                    ]
                else:
                    raise ValueError(method)
                selected = (T * 32 == visual_seq and b == visual_base)
                recs = make_records_for_latent_rows(
                    method, decoder, payload, meta, b, T, rows, gt_frames[T][b],
                    {K: edit_masks_all[(T, b, K)] for K in range(1, 9)},
                    device, vit_times[(T, b)], visual_capture,
                    selected_visual=selected, visual_Ks=visual_Ks,
                )
                records.extend(recs)
                if selected:
                    selected_visual_for.add(method)
                print(
                    f"[pixel-eval] T={T} {method} {b+1}/{n} "
                    f"K8 editedPSNR={recs[-1]['edit_PSNR']:.2f} bgPSNR={recs[-1]['bg_PSNR']:.2f} "
                    f"e2e={recs[-1]['e2e_ms']:.0f}ms",
                    flush=True,
                )
                del contexts, rows, recs
                gc.collect()
                torch.cuda.empty_cache()

    if "oracle" in args.methods or "naive" in args.methods:
        print("[stage] V2 weights for oracle/naive")
        for m in ("oracle", "naive"):
            if m in args.methods:
                run_method_stage(m, "v2")
    if "v3_phase2" in args.methods or "toonflow_lock" in args.methods:
        model.load_checkpoint_v3_p2(P2_CKPT)
        model.eval()
        # Match the benchmark task's specified automatic event trigger.
        model.v3_p2_settings.update(
            {"refresh_budget_fraction": 0.03125, "gate_threshold": 0.65,
             "delta_rms_threshold": 0.008, "refresh_max_tokens": 0, "rank": "gate_probability"}
        )
        print(f"[stage] P2 weights for phase2/toonflow settings={model.v3_p2_settings}")
        for m in ("v3_phase2", "toonflow_lock"):
            if m in args.methods:
                run_method_stage(m, "p2")

    # Aggregate per Seq/K/method.
    aggregate = []
    for T in args.lengths:
        seq = T * 32
        for method in args.methods:
            for K in range(1, 9):
                rs = [
                    r for r in records
                    if r["seq_len"] == seq and r["method"] == method and r["K"] == K
                ]
                if not rs:
                    continue
                bg_mses = [r["bg_MSE"] for r in rs]
                bg_psnrs = [r["bg_PSNR"] for r in rs]
                edit_psnrs = [r["edit_PSNR"] for r in rs]
                agg = {
                    "seq_len": seq, "T": T, "K": K, "method": method, "samples": len(rs),
                    "edit_PSNR": float(np.mean(edit_psnrs)),
                    "edit_PSNR_from_mean_MSE": -10.0 * math.log10(max(float(np.mean([r["edit_MSE"] for r in rs])), 1e-12)),
                    "edit_SSIM": float(np.mean([r["edit_SSIM"] for r in rs])),
                    "edit_L1": float(np.mean([r["edit_L1"] for r in rs])),
                    "bg_MSE": float(np.mean(bg_mses)),
                    "bg_PSNR_from_mean_MSE": (-10.0 * math.log10(float(np.mean(bg_mses)))) if float(np.mean(bg_mses)) > 0 else float("inf"),
                    "bg_PSNR_mean": float(np.mean(bg_psnrs)),
                    "bg_SSIM": float(np.mean([r["bg_SSIM"] for r in rs])),
                    "bg_L1": float(np.mean([r["bg_L1"] for r in rs])),
                    "bg_PSNR_infinite_fraction": float(np.mean([math.isinf(x) for x in bg_psnrs])),
                    "bg_flicker_var": float(np.mean([r["bg_flicker_var"] for r in rs])),
                    "bg_flicker_var_2552": float(np.mean([r["bg_flicker_var_2552"] for r in rs])),
                    "vit_encode_ms": float(np.mean([r["vit_encode_ms"] for r in rs])),
                    "latent_cold_ms": float(np.mean([r["latent_cold_ms"] for r in rs])),
                    "decode_cum_ms": float(np.mean([r["decode_cum_ms"] for r in rs])),
                    "e2e_ms": float(np.mean([r["e2e_ms"] for r in rs])),
                    "decode_ms_last": float(np.mean([r["decode_ms"] for r in rs])),
                }
                aggregate.append(agg)
    for row in aggregate:
        oracle = next(
            (x for x in aggregate if x["seq_len"] == row["seq_len"] and x["K"] == row["K"] and x["method"] == "oracle"),
            None,
        )
        row["speedup_e2e_vs_oracle"] = (
            oracle["e2e_ms"] / max(row["e2e_ms"], 1e-9) if oracle else float("nan")
        )
    # Write outputs
    out_json = RESULTS_DIR / f"{args.result_prefix}.json"
    out_csv = RESULTS_DIR / f"{args.result_prefix}_metrics.csv"
    out_samples = RESULTS_DIR / f"{args.result_prefix}_samples.csv"
    fieldnames = [
        "seq_len", "K", "method", "samples", "edit_PSNR", "edit_PSNR_from_mean_MSE",
        "edit_SSIM", "edit_L1", "bg_MSE", "bg_PSNR_from_mean_MSE", "bg_PSNR_mean",
        "bg_SSIM", "bg_L1", "bg_PSNR_infinite_fraction", "bg_flicker_var", "bg_flicker_var_2552",
        "vit_encode_ms", "latent_cold_ms", "decode_cum_ms", "decode_ms_last", "e2e_ms",
        "speedup_e2e_vs_oracle",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(aggregate)
    sample_keys = [
        "seq_len", "T", "K", "method", "base_index", "edit_PSNR", "edit_SSIM", "edit_L1",
        "bg_MSE", "bg_PSNR", "bg_flicker_var", "bg_flicker_var_2552", "vit_encode_ms",
        "latent_cold_ms", "decode_ms", "decode_cum_ms", "e2e_ms",
    ]
    with open(out_samples, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sample_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows([{k: r.get(k) for k in sample_keys} for r in records])
    peak = cuda_memory_report()
    result = {
        "status": "ok",
        "version": "v4.0-pixel",
        "methods": args.methods,
        "lengths_T": args.lengths,
        "max_samples": args.max_samples,
        "decoder_checkpoint": str(DECODER_CKPT),
        "decoder_params": int(parameter_count(decoder)),
        "decoder_val_psnr": ckpt.get("val_psnr"),
        "decoder_val_ssim": ckpt.get("val_ssim"),
        "aggregate_rows": aggregate,
        "visual_sample": {"seq_len": visual_seq, "base": visual_base, "Ks": sorted(visual_Ks),
                          "captured_methods": sorted(selected_visual_for)},
        "timing_definition": {
            "vit_encode_ms": "one-time shared ViT-L/16 encode of initial sequence in RAM",
            "latent_cold_ms": "latent rollout including initial cache prefill, measured in latent stage",
            "decode_cum_ms": "sum of per-step full-frame pixel decodes through horizon K",
            "e2e_ms": "vit_encode_ms + latent_cold_ms + decode_cum_ms (Toonflow includes pixel blend)",
        },
        "peak_memory": peak,
        "evaluation_seconds": time.perf_counter() - t_gt,
        "environment": env,
        "disk": project_disk_report(),
        "outputs": {"json": str(out_json), "metrics_csv": str(out_csv), "samples_csv": str(out_samples)},
    }
    write_json(out_json, result)
    print("\n" + "=" * 80)
    for T in args.lengths:
        seq = T * 32
        for method in args.methods:
            for K in (1, 2, 4, 8):
                r = next((x for x in aggregate if x["seq_len"] == seq and x["K"] == K and x["method"] == method), None)
                if r:
                    print(
                        f"Seq={seq} K={K} {method:<14} editPSNR={r['edit_PSNR']:.2f} "
                        f"editSSIM={r['edit_SSIM']:.4f} bgPSNR={r['bg_PSNR_from_mean_MSE']:.2f} "
                        f"flicker={r['bg_flicker_var']:.3e} e2e={r['e2e_ms']:.0f}ms "
                        f"sp={r['speedup_e2e_vs_oracle']:.2f}x"
                    )
    print(f"Peak CUDA reserved={peak['peak_reserved_gb']:.3f} GiB")
    print(f"Metrics: {out_csv}")
    print(f"JSON: {out_json}")
    print("=" * 80)

    # Visual evidence grid is built directly from in-memory tensors; no raw
    # video frames are written to disk, only the final comparison PNG.
    if visual_capture:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = sorted(visual_Ks)
        fig, axes = plt.subplots(len(rows), 5, figsize=(15.5, 12.2))
        # use a shared 10x difference scale from the Global background maps
        all_bg_diffs = []
        for K in rows:
            if (K, "oracle") in visual_capture:
                cap = visual_capture[(K, "oracle")]
                d = (cap["pred"] - cap["orig"]).abs().mean(0) * 10.0
                d = d * cap["bg_mask"].float()
                all_bg_diffs.append(d.flatten())
        if all_bg_diffs:
            vmax = float(torch.quantile(torch.cat(all_bg_diffs), 0.995).item())
            vmax = max(vmax, 0.01)
        else:
            vmax = 0.1
        for ri, K in enumerate(rows):
            gt_cap = visual_capture.get((K, "oracle"))
            tf_cap = visual_capture.get((K, "toonflow_lock"))
            if gt_cap is None:
                continue
            true_frame = gt_cap["true"]  # [3,H,W]
            bg_mask = gt_cap["bg_mask"]
            global_frame = gt_cap["pred"]
            toon_frame = tf_cap["pred"] if tf_cap else None
            orig_frame = gt_cap["orig"]
            panels = [
                (true_frame, "Ground Truth", None),
                (global_frame, "Global Recompute", None),
                (toon_frame if toon_frame is not None else torch.zeros_like(true_frame),
                 "Toonflow User-Guided Lock", None),
            ]
            for ci, (img, title, _) in enumerate(panels):
                ax = axes[ri][ci] if len(rows) > 1 else axes[ci]
                ax.imshow(img.clamp(0, 1).permute(1, 2, 0).numpy())
                ax.axis("off")
                if ri == 0:
                    ax.set_title(title, fontsize=10)
                if ci == 0:
                    ax.text(-0.06, 0.5, f"K={K}", transform=ax.transAxes, rotation=90,
                            va="center", ha="center", fontsize=12, fontweight="bold")
            for ci, (src, title) in enumerate(
                ((global_frame, "10× |Global − original| (background only)"),
                 (toon_frame if toon_frame is not None else global_frame, "10× |Toonflow − original| (background only)"))
            ):
                ax = axes[ri][3 + ci] if len(rows) > 1 else axes[3 + ci]
                d = (src - orig_frame).abs().mean(0) * 10.0
                d = d * bg_mask.float()
                im = ax.imshow(d.numpy(), cmap="inferno", vmin=0.0, vmax=vmax)
                ax.axis("off")
                if ri == 0:
                    ax.set_title(title, fontsize=10)
        fig.suptitle(
            "V4 Pixel Closed-Loop · Final frame after K edits · background 10× |pred − un-edited original|",
            fontsize=13, y=1.002,
        )
        fig.tight_layout()
        fig.savefig(args.figure, dpi=190, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure: {args.figure}")


if __name__ == "__main__":
    main()
