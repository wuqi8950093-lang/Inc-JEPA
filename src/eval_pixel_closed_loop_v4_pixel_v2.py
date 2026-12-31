"""V4.0-v2 closed-loop pixel evaluation with active-step sparse decoding.

Methods: Global Recompute Oracle (V2), Naive V2.0 KV reuse, V3 Phase-2
automatic sparse refresh, Toonflow User-Guided Lock.  All methods decode with
the reference-conditioned residual decoder.

The reference I_orig is the un-edited K=0 video.  Edited-region metrics are
against the true cumulative-edit frame I_gt(K).  Background metrics are against
I_orig, mirroring the V3 latent zero-drift criterion.  Toonflow reuses I_orig
outside the cumulative user-selected cells, so its background error is exactly
zero by construction.

For Toonflow only, active-step sparse decoding decodes a frame only when its
latent state changed relative to the previous cascade step (or relative to
z_orig at K=1).  Frames that did not change reuse the previous decoded/original
frame buffer.  As edit steps only affect frames at/after the current
intervention frame, this reduces the number of expensive 256x256 decodes from
8*T to sum_{s=1..8}(T - edit_frame_s).  A tensor assignment is still performed
to maintain the frame buffer; the decoder network is not run for those frames.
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
from typing import Any, Dict, List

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
from eval_pixel_closed_loop_v4_pixel import (  # noqa: E402
    build_gt_frames,
    edit_pixel_mask,
    frames_to_256,
    pixel_metrics,
    vit_encode_frames,
)
from model_cascading_v3_p2 import CascadingJEPAV3P2  # noqa: E402
from model_inc_jepa import (  # noqa: E402
    IncJEPAConfig,
    cuda_memory_report,
    set_cuda_memory_limit,
)
from pixel_decoder_v4_pixel_v2 import (  # noqa: E402
    ReferenceConditionedResidualDecoder,
    normalize_latents,
)
from toonflow_interactive_lock_v3_bench import rollout_toonflow_lock  # noqa: E402


P2_CKPT = PROJECT_ROOT / "checkpoints_v3_p2" / "checkpoint-best_v3_p2"
DECODER_CKPT = PROJECT_ROOT / "checkpoints_v4_pixel_v2" / "pixel_decoder_best_v4_pixel_v2.pt"
METHODS = ["oracle", "naive", "v3_phase2", "toonflow_lock"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", nargs="+", type=int, default=[32, 64])
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    p.add_argument("--frame-chunk", type=int, default=16)
    p.add_argument("--feature-change-eps", type=float, default=1e-6)
    p.add_argument("--figure", type=str, default=str(RESULTS_DIR / "fig_pixel_rollout_comparison_v4_pixel_v2.png"))
    p.add_argument("--result-prefix", type=str, default="pixel_closed_loop_v4_pixel_v2")
    p.add_argument("--visual-seq", type=int, default=1024)
    p.add_argument("--visual-base", type=int, default=24)
    return p.parse_args()


@torch.inference_mode()
def latent_rows_oracle(model, payload, b, contexts, device):
    from eval_cascading_v3 import oracle_step

    z = payload["latent"][b, 0].float().to(device).unsqueeze(0)
    times = []
    rows = []
    for s in range(8):
        ms, zn = cuda_timed(lambda: oracle_step(model, z, contexts[s]))
        times.append(float(ms))
        z = zn
        rows.append({
            "K": s + 1,
            "z_state": z,
            "latent_cold_ms": float(sum(times)),
            "latent_warm_ms": float(sum(times)),
        })
    return rows


@torch.inference_mode()
def decode_reference(
    decoder,
    z_pred: torch.Tensor,
    z_orig: torch.Tensor,
    orig256: torch.Tensor,
    T: int,
    frame_chunk: int,
):
    """Decode all frames with the reference-conditioned residual decoder."""
    B, TV, _, _, _ = orig256.shape
    lowres = decoder.lowres_features(
        z_pred.reshape(1, T, 32, 1024), z_orig.reshape(1, T, 32, 1024)
    )
    outs = []
    indices = torch.arange(T, device=orig256.device, dtype=torch.long)
    step = frame_chunk if frame_chunk > 0 else T
    for start in range(0, T, max(step, 1)):
        chunk, _ = decoder.decode_frames(
            lowres, orig256, indices[start : start + step]
        )
        outs.append(chunk)
    return torch.cat(outs, dim=0).reshape(1, T, 3, 256, 256)


def main():
    args = parse_args()
    print("=" * 80)
    print("Inc-JEPA V4.0-v2 end-to-end pixel closed-loop evaluation (sparse Toonflow)")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    check_available_disk(min_free_gb=25.0)
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("V4.0-v2 pixel eval requires CUDA torch.")
    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    torch.manual_seed(20261231)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if not DECODER_CKPT.exists():
        raise FileNotFoundError(f"V4.0-v2 decoder checkpoint missing: {DECODER_CKPT}")
    datasets = {}
    for T in args.lengths:
        payload = load_cascade_payload("eval", T)
        meta = load_cascade_meta("eval", T)
        n = int(payload["n_base"])
        if args.max_samples > 0:
            n = min(n, args.max_samples)
        datasets[T] = (payload, meta, n)
        print(f"[data] locked T={T} Seq={T*32} states={n}")

    t_gt = time.perf_counter()
    gt_frames = {}
    for T, (payload, meta, n) in datasets.items():
        all_gt = build_gt_frames(payload, meta, T)
        gt_frames[T] = [all_gt[b] for b in range(n)]
        del all_gt
    print(f"[gt] frames rendered in {time.perf_counter()-t_gt:.1f}s (RAM only)", flush=True)

    from stage2_extract_latents import build_vit, ensure_vit_weights

    vit = build_vit(ensure_vit_weights(), device)
    vit_times = {}
    with torch.inference_mode():
        for T in args.lengths:
            _ = vit_encode_frames(vit, gt_frames[T][0][0], device)
        for T in args.lengths:
            for b in range(datasets[T][2]):
                ms, _ = cuda_timed(lambda: vit_encode_frames(vit, gt_frames[T][b][0], device))
                vit_times[(T, b)] = float(ms)
                print(f"[vit-timing] T={T} b={b} {ms:.1f}ms", flush=True)
    del vit
    gc.collect()
    torch.cuda.empty_cache()

    ckpt = torch.load(DECODER_CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    decoder = ReferenceConditionedResidualDecoder(
        latent_dim=int(cfg.get("latent_dim", 1024)),
        base_channels=int(cfg.get("base_channels", 256)),
        lowres_blocks=int(cfg.get("lowres_blocks", 2)),
        ref_base=int(cfg.get("ref_base", 32)),
        output_size=int(cfg.get("output_size", 256)),
    ).to(device)
    decoder.load_state_dict(ckpt["model_state_dict"], strict=True)
    decoder.eval()
    for p in decoder.parameters():
        p.requires_grad_(False)
    params = sum(p.numel() for p in decoder.parameters())
    print(f"[decoder] loaded {DECODER_CKPT} params={params:,} "
          f"val_psnr_kpos={ckpt.get('val_psnr_kpos')} val_changed_psnr={ckpt.get('val_changed_psnr')}", flush=True)

    edit_masks_all = {}
    for T, (payload, meta, n) in datasets.items():
        for b in range(n):
            for K in range(1, 9):
                edit_masks_all[(T, b, K)] = edit_pixel_mask(meta, T, b, K, device)

    config = IncJEPAConfig.load(CHECKPOINT_DIR / "checkpoint-best" / "config.json")
    config.llm_path = str(QWEN_DIR)
    config.max_vram_gb = args.max_vram_gb
    config.gradient_checkpointing = False
    model = CascadingJEPAV3P2(config)
    model.load_checkpoint(CHECKPOINT_DIR / "checkpoint-best")
    model.eval()
    records: List[Dict[str, Any]] = []
    visual_capture: Dict[Any, Dict[str, Any]] = {}
    visual_Ks = {1, 2, 4, 8}
    visual_seq = int(args.visual_seq)
    visual_base = int(args.visual_base)
    selected_visual_for = set()

    def run_method_stage(method):
        for T, (payload, meta, n) in datasets.items():
            for b in range(n):
                contexts = [make_step_context(payload, meta, b, s, device) for s in range(8)]
                if method == "oracle":
                    rows = latent_rows_oracle(model, payload, b, contexts, device)
                elif method in ("naive", "v3_phase2"):
                    selector = "naive" if method == "naive" else "p2"
                    rows = []
                    for row in rollout_cached(model, payload, meta, b, contexts, device, selector):
                        flat = row["flat"]
                        rows.append({
                            "K": int(row["K"]),
                            "z_state": row["z_state"],
                            "latent_cold_ms": float(flat["cold_ms"]),
                            "latent_warm_ms": float(flat["warm_ms"]),
                        })
                elif method == "toonflow_lock":
                    res = rollout_toonflow_lock(model, payload, b, contexts, device)
                    rows = [
                        {
                            "K": int(r["K"]),
                            "z_state": r["z_state"],
                            "latent_cold_ms": float(r["cold_ms"]),
                            "latent_warm_ms": float(r["warm_ms"]),
                        }
                        for r in res["rows"]
                    ]
                else:
                    raise ValueError(method)
                z_orig_raw = payload["latent"][b, 0].float().to(device).unsqueeze(0)
                orig256 = frames_to_256(gt_frames[T][b][0], device)
                if method == "toonflow_lock":
                    z_prev = normalize_latents(z_orig_raw).reshape(1, -1, 1024)
                    z_orig_norm = z_prev
                    z_orig_nat = z_orig_norm.reshape(1, T, 32, 1024)
                    lowres_prev = decoder.lowres_features(z_orig_nat, z_orig_nat)
                    pixel_buf = orig256.clone()
                decode_cum = 0.0
                decoded_frames_cum = 0
                selected = (T * 32 == visual_seq and b == visual_base)
                for row in rows:
                    K = int(row["K"])
                    z_state = row["z_state"]
                    true256 = frames_to_256(gt_frames[T][b][K], device)
                    edit_mask = edit_masks_all[(T, b, K)]
                    bg_mask = ~edit_mask
                    active_count = T
                    skipped_count = 0
                    if method == "toonflow_lock":
                        z_cur = normalize_latents(z_state).reshape(1, -1, 1024)
                        zc = z_cur.reshape(1, T, 32, 1024)

                        def update():
                            lowres_cur = decoder.lowres_features(zc, z_orig_nat)
                            active = (
                                (lowres_cur - lowres_prev).abs().amax(dim=(2, 3, 4))
                                > args.feature_change_eps
                            )[0]
                            active_count = int(active.sum().item())
                            if active_count > 0:
                                with torch.autocast("cuda", dtype=torch.bfloat16):
                                    idx = active.nonzero(as_tuple=False).squeeze(-1).to(device)
                                    outs = []
                                    step = max(int(args.frame_chunk), 1)
                                    for start in range(0, idx.numel(), step):
                                        out_chunk, _ = decoder.decode_frames(
                                            lowres_cur, orig256, idx[start : start + step]
                                        )
                                        outs.append(out_chunk)
                                    frames_out = torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]
                                pixel_buf[0, idx] = frames_out.to(dtype=pixel_buf.dtype)
                            # Toonflow user lock: never-selected pixels are original.
                            pixel_buf[..., bg_mask] = orig256[..., bg_mask]
                            return pixel_buf, active, lowres_cur, active_count

                        dec_ms, update_out = cuda_timed(update)
                        _, active, lowres_prev, active_count = update_out
                        skipped_count = T - active_count
                        z_prev = z_cur
                        pred = pixel_buf
                    else:
                        def full_decode():
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                return decode_reference(
                                    decoder, z_state, z_orig_raw, orig256, T, args.frame_chunk
                                )

                        dec_ms, pred = cuda_timed(full_decode)
                        pred = pred.float()
                    decode_cum += dec_ms
                    decoded_frames_cum += active_count
                    met = pixel_metrics(pred, true256, edit_mask, orig256)
                    vit_ms = vit_times[(T, b)]
                    latent_cold = float(row["latent_cold_ms"])
                    latent_warm = float(row.get("latent_warm_ms", latent_cold))
                    e2e = float(vit_ms + latent_cold + decode_cum)
                    steady = float(latent_warm + decode_cum)
                    rec = {
                        "seq_len": int(T * 32), "T": int(T), "K": K, "method": method,
                        "base_index": int(b), **met,
                        "vit_encode_ms": float(vit_ms),
                        "latent_cold_ms": latent_cold,
                        "latent_warm_ms": latent_warm,
                        "decode_ms": float(dec_ms),
                        "decode_cum_ms": float(decode_cum),
                        "e2e_ms": e2e,
                        "steady_e2e_ms": steady,
                        "active_frames": int(active_count),
                        "skipped_frames": int(skipped_count),
                        "decode_frame_fraction": float(active_count / max(T, 1)),
                        "decoded_frames_cum": int(decoded_frames_cum),
                        "full_decode_frames_cum": int(T * K),
                    }
                    records.append(rec)
                    if selected and K in visual_Ks and method in ("oracle", "toonflow_lock"):
                        visual_capture[(K, method)] = {
                            "true": true256[0, -1].detach().cpu(),
                            "orig": orig256[0, -1].detach().cpu(),
                            "pred": pred[0, -1].detach().cpu(),
                            "bg_mask": bg_mask.detach().cpu(),
                        }
                        selected_visual_for.add(method)
                    if selected and K == 8:
                        print(
                            f"[pixel-eval] T={T} {method} b={b} K=8 active={active_count}/{T} "
                            f"decodeCum={decode_cum:.0f}ms e2e={e2e:.0f}ms steady={steady:.0f}ms "
                            f"editPSNR={met['edit_PSNR']:.2f} bgPSNR={met['bg_PSNR']:.2f}",
                            flush=True,
                        )
                print(
                    f"[eval] T={T} {method} {b+1}/{n} done viz={'yes' if selected else 'no'}",
                    flush=True,
                )
                del contexts, rows
                gc.collect()
                torch.cuda.empty_cache()

    if "oracle" in args.methods or "naive" in args.methods:
        print("[stage] V2 weights for oracle/naive", flush=True)
        for m in ("oracle", "naive"):
            if m in args.methods:
                run_method_stage(m)
    if "v3_phase2" in args.methods or "toonflow_lock" in args.methods:
        model.load_checkpoint_v3_p2(P2_CKPT)
        model.eval()
        model.v3_p2_settings.update(
            {"refresh_budget_fraction": 0.03125, "gate_threshold": 0.65,
             "delta_rms_threshold": 0.008, "refresh_max_tokens": 0, "rank": "gate_probability"}
        )
        print(f"[stage] P2 weights settings={model.v3_p2_settings}", flush=True)
        for m in ("v3_phase2", "toonflow_lock"):
            if m in args.methods:
                run_method_stage(m)

    aggregate = []
    for T in args.lengths:
        seq = T * 32
        for method in args.methods:
            for K in range(1, 9):
                rs = [r for r in records if r["seq_len"] == seq and r["method"] == method and r["K"] == K]
                if not rs:
                    continue
                bg_mses = [r["bg_MSE"] for r in rs]
                edit_psnrs = [r["edit_PSNR"] for r in rs]
                agg = {
                    "seq_len": seq, "T": T, "K": K, "method": method, "samples": len(rs),
                    "edit_PSNR": float(np.mean(edit_psnrs)),
                    "edit_PSNR_from_mean_MSE": -10.0 * math.log10(max(float(np.mean([r["edit_MSE"] for r in rs])), 1e-12)),
                    "edit_SSIM": float(np.mean([r["edit_SSIM"] for r in rs])),
                    "edit_L1": float(np.mean([r["edit_L1"] for r in rs])),
                    "bg_MSE": float(np.mean(bg_mses)),
                    "bg_PSNR_from_mean_MSE": (-10.0 * math.log10(float(np.mean(bg_mses)))) if float(np.mean(bg_mses)) > 0 else float("inf"),
                    "bg_PSNR_mean": float(np.mean([r["bg_PSNR"] for r in rs])),
                    "bg_SSIM": float(np.mean([r["bg_SSIM"] for r in rs])),
                    "bg_L1": float(np.mean([r["bg_L1"] for r in rs])),
                    "bg_PSNR_infinite_fraction": float(np.mean([math.isinf(x) for x in [r["bg_PSNR"] for r in rs]])),
                    "bg_flicker_var": float(np.mean([r["bg_flicker_var"] for r in rs])),
                    "bg_flicker_var_2552": float(np.mean([r["bg_flicker_var_2552"] for r in rs])),
                    "vit_encode_ms": float(np.mean([r["vit_encode_ms"] for r in rs])),
                    "latent_cold_ms": float(np.mean([r["latent_cold_ms"] for r in rs])),
                    "latent_warm_ms": float(np.mean([r["latent_warm_ms"] for r in rs])),
                    "decode_cum_ms": float(np.mean([r["decode_cum_ms"] for r in rs])),
                    "decode_ms_last": float(np.mean([r["decode_ms"] for r in rs])),
                    "e2e_ms": float(np.mean([r["e2e_ms"] for r in rs])),
                    "steady_e2e_ms": float(np.mean([r["steady_e2e_ms"] for r in rs])),
                    "active_frames": float(np.mean([r["active_frames"] for r in rs])),
                    "skipped_frames": float(np.mean([r["skipped_frames"] for r in rs])),
                    "decode_frame_fraction": float(np.mean([r["decode_frame_fraction"] for r in rs])),
                    "decoded_frames_cum": float(np.mean([r["decoded_frames_cum"] for r in rs])),
                    "full_decode_frames_cum": float(np.mean([r["full_decode_frames_cum"] for r in rs])),
                }
                aggregate.append(agg)
    for row in aggregate:
        orc = next(
            (x for x in aggregate if x["seq_len"] == row["seq_len"] and x["K"] == row["K"] and x["method"] == "oracle"),
            None,
        )
        row["speedup_e2e_vs_oracle"] = (orc["e2e_ms"] / max(row["e2e_ms"], 1e-9)) if orc else float("nan")
        row["speedup_steady_vs_oracle"] = (orc["steady_e2e_ms"] / max(row["steady_e2e_ms"], 1e-9)) if orc else float("nan")

    out_json = RESULTS_DIR / f"{args.result_prefix}.json"
    out_csv = RESULTS_DIR / f"{args.result_prefix}_metrics.csv"
    out_samples = RESULTS_DIR / f"{args.result_prefix}_samples.csv"
    fieldnames = [
        "seq_len", "K", "method", "samples", "edit_PSNR", "edit_PSNR_from_mean_MSE",
        "edit_SSIM", "edit_L1", "bg_MSE", "bg_PSNR_from_mean_MSE", "bg_PSNR_mean",
        "bg_SSIM", "bg_L1", "bg_PSNR_infinite_fraction", "bg_flicker_var", "bg_flicker_var_2552",
        "vit_encode_ms", "latent_cold_ms", "latent_warm_ms", "decode_cum_ms", "decode_ms_last",
        "e2e_ms", "steady_e2e_ms", "active_frames", "skipped_frames", "decode_frame_fraction",
        "decoded_frames_cum", "full_decode_frames_cum",
        "speedup_e2e_vs_oracle", "speedup_steady_vs_oracle",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(aggregate)
    sample_keys = [
        "seq_len", "T", "K", "method", "base_index", "edit_PSNR", "edit_SSIM", "edit_L1",
        "bg_MSE", "bg_PSNR", "bg_flicker_var", "bg_flicker_var_2552", "vit_encode_ms",
        "latent_cold_ms", "latent_warm_ms", "decode_ms", "decode_cum_ms", "e2e_ms",
        "steady_e2e_ms", "active_frames", "skipped_frames", "decode_frame_fraction",
        "decoded_frames_cum", "full_decode_frames_cum",
    ]
    with open(out_samples, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sample_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows([{k: r.get(k) for k in sample_keys} for r in records])

    peak = cuda_memory_report()
    result = {
        "status": "ok",
        "version": "v4.0-pixel-v2",
        "methods": args.methods,
        "lengths_T": args.lengths,
        "max_samples": args.max_samples,
        "decoder_checkpoint": str(DECODER_CKPT),
        "decoder_params": int(params),
        "decoder_val_psnr_kpos": ckpt.get("val_psnr_kpos"),
        "decoder_val_psnr_all": (ckpt.get("metrics") or {}).get("val_psnr_all"),
        "decoder_val_ssim_kpos": ckpt.get("val_ssim_kpos"),
        "decoder_val_changed_psnr": ckpt.get("val_changed_psnr"),
        "decoder_val_changed_psnr_copy": (ckpt.get("metrics") or {}).get("copy_changed_psnr"),
        "aggregate_rows": aggregate,
        "visual_sample": {
            "seq_len": visual_seq, "base": visual_base,
            "Ks": sorted(visual_Ks), "captured_methods": sorted(selected_visual_for),
        },
        "timing_definition": {
            "vit_encode_ms": "one-time shared frozen ViT-L/16 encode of initial sequence",
            "latent_cold_ms": "latent rollout including one-time initial cache build",
            "latent_warm_ms": "latent rollout excluding initial cache build",
            "decode_cum_ms": "sum of actual reference-decoder decode time through horizon K (Toonflow sparse: active frames only)",
            "e2e_ms": "vit_encode_ms + latent_cold_ms + decode_cum_ms (primary cold-session E2E)",
            "steady_e2e_ms": "latent_warm_ms + decode_cum_ms (steady-state, excludes one-time ViT/cache initialization)",
        },
        "sparse_decoding": {
            "applied_to": "toonflow_lock only",
            "rule": "decode a frame only if its latent state differs from the previous cascade step (or from z_orig at K=1)",
                    "feature_change_eps": args.feature_change_eps,
                    "frame_chunk": args.frame_chunk,
                    "rule_detail": "active frames are those whose low-resolution decoder features changed versus the previous cascade step; this includes the temporal-mixer neighbors, so the reuse is exact for the per-frame pixel decoder",
                    "temporal_receptive_field_radius": 2,
                    "reuse": "unchanged frames reuse the previous decoded/original tensor; no pixel decoder network call",
            "zero_copy_note": "reuse avoids decoder compute; assembling a full frame buffer still performs tensor indexing copies",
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
                        f"flicker={r['bg_flicker_var']:.3e} active={r['active_frames']:.1f}/{T} "
                        f"e2e={r['e2e_ms']:.0f}ms sp={r['speedup_e2e_vs_oracle']:.2f}x "
                        f"steady={r['steady_e2e_ms']:.0f}ms spSteady={r['speedup_steady_vs_oracle']:.2f}x",
                        flush=True,
                    )
    print(f"Peak CUDA reserved={peak['peak_reserved_gb']:.3f} GiB")
    print(f"Metrics: {out_csv}")
    print(f"JSON: {out_json}")
    print("=" * 80)

    if visual_capture:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = sorted(visual_Ks)
        fig, axes = plt.subplots(len(rows), 5, figsize=(15.5, 12.2))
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
            true_frame = gt_cap["true"]
            orig_frame = gt_cap["orig"]
            bg_mask = gt_cap["bg_mask"]
            global_frame = gt_cap["pred"]
            toon_frame = tf_cap["pred"] if tf_cap else None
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
                 (toon_frame if toon_frame is not None else global_frame,
                  "10× |Toonflow − original| (background only)"))
            ):
                ax = axes[ri][3 + ci] if len(rows) > 1 else axes[3 + ci]
                d = (src - orig_frame).abs().mean(0) * 10.0
                d = d * bg_mask.float()
                im = ax.imshow(d.numpy(), cmap="inferno", vmin=0.0, vmax=vmax)
                ax.axis("off")
                if ri == 0:
                    ax.set_title(title, fontsize=10)
        fig.suptitle(
            "V4.0-v2 Reference-Residual · final frame after K edits · background 10× |pred − un-edited original|",
            fontsize=13, y=1.002,
        )
        fig.tight_layout()
        fig.savefig(args.figure, dpi=190, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure: {args.figure}")


if __name__ == "__main__":
    main()
