"""Train the V4.0-v2 reference-conditioned residual decoder.

Training data are rendered in memory with gym-pusht and encoded by the frozen
ViT-L/16.  Each sample pairs a cumulative-edit trajectory K with the same
state's un-edited K=0 trajectory.  The target is the edited frame, the
reference is the original frame, and the conditioning is
(z_pred - z_orig, z_pred, I_orig).
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import (  # noqa: E402
    RESULTS_DIR,
    check_available_disk,
    collect_environment,
    configure_environment,
    project_disk_report,
    write_json,
)

configure_environment()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from pixel_ref_data_v4_pixel_v2 import (  # noqa: E402
    ReferenceClipDataset,
    build_reference_sequences,
    load_v2_train_pairs,
)
from pixel_decoder_v4_pixel_v2 import (  # noqa: E402
    ReferenceConditionedResidualDecoder,
)
from pixel_decoder_v4_pixel import (  # noqa: E402
    multi_scale_gradient_loss,
    ssim_torch,
    temporal_flicker_loss,
)
from model_inc_jepa import cuda_memory_report, set_cuda_memory_limit  # noqa: E402


CKPT_DIR = PROJECT_ROOT / "checkpoints_v4_pixel_v2"
BEST_CKPT = CKPT_DIR / "pixel_decoder_best_v4_pixel_v2.pt"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--max-minutes", type=float, default=24.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--t-window", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.03)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--grad-weight", type=float, default=0.5)
    p.add_argument("--temporal-weight", type=float, default=0.2)
    p.add_argument("--mse-weight", type=float, default=10.0)
    p.add_argument("--change-weight", type=float, default=8.0)
    p.add_argument("--change-threshold", type=float, default=0.01)
    p.add_argument("--static-weight", type=float, default=6.0)
    p.add_argument("--init-checkpoint", type=str, default="")
    p.add_argument("--base-channels", type=int, default=256)
    p.add_argument("--lowres-blocks", type=int, default=2)
    p.add_argument("--ref-base", type=int, default=32)
    p.add_argument("--max-vram-gb", type=float, default=10.5)
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--train-states", type=int, default=64)
    p.add_argument("--val-states", type=int, default=8)
    p.add_argument("--train-Ks", nargs="+", type=int, default=[0, 1, 2, 4, 6, 8])
    p.add_argument("--val-Ks", nargs="+", type=int, default=[0, 1, 4, 8])
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--debug-name", type=str, default="")
    p.add_argument("--quick-steps", type=int, default=0)
    return p.parse_args()


def _accumulate_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    orig: torch.Tensor,
    K: torch.Tensor,
    acc: Dict[str, float],
    per_k: Dict[int, Dict[str, float]],
    change_threshold: float = 0.01,
):
    """Accumulate validation metrics for [B,T,3,256,256] tensors."""
    B, T, C, H, W = target.shape
    k = K.to(target.device).long()
    kpos = (k > 0).unsqueeze(1).expand(B, T)
    frames = B * T
    diff = (pred - target) ** 2
    mse = diff.mean(dim=2)
    sse_frame = mse.sum(dim=(2, 3))
    psnr = -10.0 * torch.log10(mse.mean(dim=(2, 3)).clamp_min(1e-12))
    copy_diff = (orig - target) ** 2
    copy_mse = copy_diff.mean(dim=2)
    copy_psnr = -10.0 * torch.log10(copy_mse.mean(dim=(2, 3)).clamp_min(1e-12))
    ssim = ssim_torch(
        pred.reshape(B * T, C, H, W), target.reshape(B * T, C, H, W)
    ).reshape(B, T)
    copy_ssim = ssim_torch(
        orig.reshape(B * T, C, H, W), target.reshape(B * T, C, H, W)
    ).reshape(B, T)
    l1_frame = (pred - target).abs().mean(dim=(2, 3, 4))
    copy_l1_frame = (orig - target).abs().mean(dim=(2, 3, 4))
    change = (target - orig).abs().mean(dim=2, keepdim=True) > change_threshold
    has_change = change.flatten(2).any(dim=-1) & kpos
    change_f = change.float()

    def add(name, value, weight=1.0):
        acc[name] = acc.get(name, 0.0) + float(value) * float(weight)

    add("frames_all", 1.0, frames)
    add("frames_kpos", 1.0, float(kpos.sum().item()))
    add("psnr_all", float(psnr.sum().item()))
    add("ssim_all", float(ssim.sum().item()))
    add("sse_all", float(sse_frame.sum().item()))
    add("l1_all", float(l1_frame.sum().item()))
    add("psnr_kpos", float(psnr[kpos].sum().item()))
    add("ssim_kpos", float(ssim[kpos].sum().item()))
    add("sse_kpos", float(sse_frame[kpos].sum().item()))
    add("l1_kpos", float(l1_frame[kpos].sum().item()))
    add("copy_psnr_kpos", float(copy_psnr[kpos].sum().item()))
    add("copy_ssim_kpos", float(copy_ssim[kpos].sum().item()))
    add("copy_sse_kpos", float(copy_mse.sum(dim=(2, 3))[kpos].sum().item()))
    add("copy_l1_kpos", float(copy_l1_frame[kpos].sum().item()))
    if has_change.any():
        denom = (change_f.sum(dim=(2, 3, 4)) * 3).clamp_min(1.0)
        mse_ch = ((diff) * change_f).sum(dim=(2, 3, 4)) / denom
        copy_mse_ch = ((copy_diff) * change_f).sum(dim=(2, 3, 4)) / denom
        psnr_ch = -10.0 * torch.log10(mse_ch.clamp_min(1e-12))
        copy_psnr_ch = -10.0 * torch.log10(copy_mse_ch.clamp_min(1e-12))
        add("changed_psnr_sum", float(psnr_ch[has_change].sum().item()))
        add("copy_changed_psnr_sum", float(copy_psnr_ch[has_change].sum().item()))
        add("changed_frames", 1.0, float(has_change.sum().item()))
        add("changed_pixels", 1.0, float((change & kpos.view(B, T, 1, 1, 1)).sum().item()))
        add("changed_l1_sum", float((((pred - target).abs() * change_f).sum()).item()))
        add("copy_changed_l1_sum", float((((orig - target).abs() * change_f).sum()).item()))
        add("changed_weights", float((change_f.sum() * 3).item()))
    k0 = ~kpos
    if k0.any():
        add("k0_identity_l1_sum", float((pred - orig).abs().mean(dim=(2, 3, 4))[k0].sum().item()))
        add("k0_frames", 1.0, float(k0.sum().item()))
        add("k0_identity_maxabs", float((pred - orig).abs().amax(dim=(2, 3, 4))[k0].max().item()))
    for kk in per_k:
        mk = (k == kk).unsqueeze(1).expand(B, T)
        if not mk.any():
            continue
        d = per_k[kk]
        d["frames"] += int(mk.sum().item())
        d["psnr_sum"] += float(psnr[mk].sum().item())
        d["ssim_sum"] += float(ssim[mk].sum().item())
        d["copy_psnr_sum"] += float(copy_psnr[mk].sum().item())
        d["copy_ssim_sum"] += float(copy_ssim[mk].sum().item())
        d["l1_sum"] += float(l1_frame[mk].sum().item())
        if kk > 0:
            d["sse_kpos_sum"] += float(sse_frame[mk].sum().item())
            d["copy_sse_kpos_sum"] += float(copy_mse.sum(dim=(2, 3))[mk].sum().item())


def _finalize_metrics(acc: Dict[str, float], per_k: Dict[int, Dict[str, float]]) -> Dict[str, Any]:
    def mean(name, denom):
        return acc.get(name, 0.0) / max(denom, 1e-9)

    n_all = acc.get("frames_all", 0.0)
    n_kpos = acc.get("frames_kpos", 0.0)
    out: Dict[str, Any] = {
        "val_frames_all": int(n_all),
        "val_frames_kpos": int(n_kpos),
        "val_psnr_all": mean("psnr_all", n_all),
        "val_ssim_all": mean("ssim_all", n_all),
        "val_l1_all": mean("l1_all", n_all),
        "val_psnr_kpos": mean("psnr_kpos", n_kpos),
        "val_ssim_kpos": mean("ssim_kpos", n_kpos),
        "val_l1_kpos": mean("l1_kpos", n_kpos),
        "val_psnr_from_mse_kpos": float(
            -10.0 * math.log10(max(acc.get("sse_kpos", 0.0) / max(n_kpos * 3 * 256 * 256, 1.0), 1e-12))
        ),
        "val_psnr_from_mse_all": float(
            -10.0 * math.log10(max(acc.get("sse_all", 0.0) / max(n_all * 3 * 256 * 256, 1.0), 1e-12))
        ),
        "copy_psnr_kpos": mean("copy_psnr_kpos", n_kpos),
        "copy_ssim_kpos": mean("copy_ssim_kpos", n_kpos),
        "copy_l1_kpos": mean("copy_l1_kpos", n_kpos),
        "copy_psnr_from_mse_kpos": float(
            -10.0 * math.log10(max(acc.get("copy_sse_kpos", 0.0) / max(n_kpos * 3 * 256 * 256, 1.0), 1e-12))
        ),
        "val_changed_psnr": mean("changed_psnr_sum", acc.get("changed_frames", 0.0)),
        "copy_changed_psnr": mean("copy_changed_psnr_sum", acc.get("changed_frames", 0.0)),
        "val_changed_l1": mean("changed_l1_sum", acc.get("changed_weights", 0.0)),
        "copy_changed_l1": mean("copy_changed_l1_sum", acc.get("changed_weights", 0.0)),
        "changed_pixels": int(acc.get("changed_pixels", 0.0)),
        "val_k0_identity_l1": mean("k0_identity_l1_sum", acc.get("k0_frames", 0.0)),
        "val_k0_identity_maxabs": acc.get("k0_identity_maxabs", 0.0),
    }
    per_k_out = {}
    for k, d in per_k.items():
        n = d["frames"]
        if n <= 0:
            continue
        entry = {
            "frames": n,
            "psnr": d["psnr_sum"] / n,
            "ssim": d["ssim_sum"] / n,
            "copy_psnr": d["copy_psnr_sum"] / n,
            "copy_ssim": d["copy_ssim_sum"] / n,
            "l1": d["l1_sum"] / n,
        }
        if k > 0:
            entry["psnr_from_mse"] = float(
                -10.0 * math.log10(max(d["sse_kpos_sum"] / max(n * 3 * 256 * 256, 1.0), 1e-12))
            )
            entry["copy_psnr_from_mse"] = float(
                -10.0 * math.log10(max(d["copy_sse_kpos_sum"] / max(n * 3 * 256 * 256, 1.0), 1e-12))
            )
        per_k_out[int(k)] = entry
    out["per_k"] = per_k_out
    return out


@torch.no_grad()
def validate(model, loader, device, max_batches: int = 0, change_threshold: float = 0.01):
    model.eval()
    acc: Dict[str, float] = {}
    per_k = {
        int(k): {
            "frames": 0, "psnr_sum": 0.0, "ssim_sum": 0.0,
            "copy_psnr_sum": 0.0, "copy_ssim_sum": 0.0, "l1_sum": 0.0,
            "sse_kpos_sum": 0.0, "copy_sse_kpos_sum": 0.0,
        }
        for k in loader.dataset.Ks
    }
    for bi, (lat_pred, lat_orig, orig, target, _state, K) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        lat_pred = lat_pred.to(device)
        lat_orig = lat_orig.to(device)
        orig = orig.to(device)
        target = target.to(device)
        K = K.to(device)
        B, T, C, H, W = target.shape
        orig256 = F.interpolate(
            orig.reshape(B * T, C, H, W), size=(256, 256), mode="bicubic", align_corners=False
        ).clamp(0, 1).reshape(B, T, C, 256, 256)
        target256 = F.interpolate(
            target.reshape(B * T, C, H, W), size=(256, 256), mode="bicubic", align_corners=False
        ).clamp(0, 1).reshape(B, T, C, 256, 256)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(lat_pred, lat_orig, orig256)["frames"].float()
        _accumulate_metrics(pred, target256, orig256, K, acc, per_k, change_threshold)
    return _finalize_metrics(acc, per_k)


def main():
    args = parse_args()
    suffix = "_v4_pixel_v2" if not args.debug_name else f"_v4_pixel_v2_{args.debug_name}"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("Inc-JEPA V4.0-v2 reference-conditioned residual decoder training")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    check_available_disk(min_free_gb=25.0)
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("V4.0-v2 training requires CUDA torch.")
    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    all_train_pairs = load_v2_train_pairs()
    train_pairs = all_train_pairs[0:args.train_states]
    val_pairs = all_train_pairs[88:88 + args.val_states]
    t_data = time.perf_counter()
    print(
        f"[data] train={len(train_pairs)} states K={args.train_Ks}; "
        f"val={len(val_pairs)} states K={args.val_Ks}",
        flush=True,
    )
    train_data = build_reference_sequences(train_pairs, args.train_Ks, T=32, device=device)
    val_data = build_reference_sequences(val_pairs, args.val_Ks, T=32, device=device)
    print(f"[data] built in {time.perf_counter()-t_data:.1f}s", flush=True)
    train_ds = ReferenceClipDataset(train_data, T_win=args.t_window)
    val_ds = ReferenceClipDataset(val_data, T_win=args.t_window)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)
    print(f"[data] train_clips={len(train_ds)} val_clips={len(val_ds)}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = ReferenceConditionedResidualDecoder(
        latent_dim=1024,
        base_channels=args.base_channels,
        lowres_blocks=args.lowres_blocks,
        ref_base=args.ref_base,
        output_size=256,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[model] parameters={params:,}", flush=True)
    best_score = -1e18
    best = None
    if args.init_checkpoint:
        init = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(init["model_state_dict"], strict=True)
        init_metrics = init.get("metrics") or {}
        if init_metrics:
            best = dict(init_metrics)
            best.update({
                "epoch": init.get("epoch", 0),
                "step": init.get("step", 0),
                "score": float(init.get("val_psnr_kpos", 0.0))
                + 0.25 * float(init.get("val_changed_psnr", 0.0))
                + 20.0 * float(init.get("val_ssim_kpos", 0.0)),
            })
            best_score = float(best["score"])
        else:
            best_score = float(init.get("val_psnr_kpos", 0.0)) + 0.25 * float(init.get("val_changed_psnr", 0.0)) + 20.0 * float(init.get("val_ssim_kpos", 0.0))
        print(f"[model] initialized from {args.init_checkpoint} best_score={best_score:.4f}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    train_log = RESULTS_DIR / f"pixel_training_log{suffix}.csv"
    with open(train_log, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "epoch", "step", "loss", "l1", "mse", "grad", "temporal", "static", "lr",
            "peak_allocated_gb", "peak_reserved_gb", "elapsed_s",
        ])
    val_log = RESULTS_DIR / f"pixel_validation_log{suffix}.csv"
    with open(val_log, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "epoch", "step", "val_psnr_all", "val_psnr_kpos", "val_ssim_kpos",
            "val_psnr_from_mse_kpos", "val_changed_psnr", "copy_changed_psnr",
            "val_changed_l1", "copy_changed_l1", "val_k0_identity_l1", "elapsed_s",
        ])
    steps_per_epoch = math.ceil(len(train_loader))
    total_planned_steps = steps_per_epoch * args.epochs
    print(f"[train] steps/epoch={steps_per_epoch} max_minutes={args.max_minutes} batch={args.batch_size}", flush=True)

    def lr_at(step: int):
        if args.quick_steps:
            return 1.0
        if step < args.warmup_steps:
            return float(step + 1) / float(max(args.warmup_steps, 1))
        prog = min(1.0, float(step - args.warmup_steps) / float(max(total_planned_steps - args.warmup_steps, 1)))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    t_train = time.perf_counter()
    global_step = 0
    history = []
    stop = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        ep_loss = ep_l1 = ep_mse = ep_grad = ep_temp = ep_static = 0.0
        ep_steps = 0
        for lat_pred, lat_orig, orig, target, _state, _K in train_loader:
            lat_pred = lat_pred.to(device, non_blocking=True)
            lat_orig = lat_orig.to(device, non_blocking=True)
            orig = orig.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            B, T, C, H, W = target.shape
            orig256 = F.interpolate(
                orig.reshape(B * T, C, H, W), size=(256, 256), mode="bicubic", align_corners=False
            ).clamp(0, 1).reshape(B, T, C, 256, 256)
            target256 = F.interpolate(
                target.reshape(B * T, C, H, W), size=(256, 256), mode="bicubic", align_corners=False
            ).clamp(0, 1).reshape(B, T, C, 256, 256)
            lr_now = args.lr * lr_at(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.zero_grad(set_to_none=True)
            change = (
                (target256 - orig256).abs().mean(dim=2, keepdim=True) > args.change_threshold
            ).float()
            weight = 1.0 + args.change_weight * change
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(lat_pred, lat_orig, orig256)
                pred = out["frames"].float()
                err_l1 = (pred - target256).abs()
                err_mse = (pred - target256) ** 2
                l1 = (weight * err_l1).mean() / weight.mean().clamp_min(1e-6)
                mse_loss = (weight * err_mse).mean() / weight.mean().clamp_min(1e-6)
                grad = multi_scale_gradient_loss(pred, target256)
                temp = temporal_flicker_loss(pred, target256)
                static = 1.0 - change
                static_l1 = (
                    (pred - orig256).abs() * static
                ).mean() / static.mean().clamp_min(1e-6)
                loss = (
                    l1 + args.mse_weight * mse_loss + args.grad_weight * grad
                    + args.temporal_weight * temp + args.static_weight * static_l1
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            ep_steps += 1
            ep_loss += float(loss.detach().item())
            ep_l1 += float(l1.detach().item())
            ep_mse += float(mse_loss.detach().item())
            ep_grad += float(grad.detach().item())
            ep_temp += float(temp.detach().item())
            ep_static += float(static_l1.detach().item())
            peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
            peak_res = torch.cuda.max_memory_reserved() / 1024**3
            if peak_res > args.max_vram_gb:
                raise RuntimeError(
                    f"V4.0-v2 training exceeded VRAM cap {args.max_vram_gb} GiB: reserved={peak_res:.3f}"
                )
            elapsed = time.perf_counter() - t_train
            with open(train_log, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    epoch, global_step, f"{float(loss.detach().item()):.6f}",
                    f"{float(l1.detach().item()):.6f}", f"{float(mse_loss.detach().item()):.6f}",
                    f"{float(grad.detach().item()):.6f}", f"{float(temp.detach().item()):.6f}",
                    f"{float(static_l1.detach().item()):.6f}",
                    f"{lr_now:.8f}", f"{peak_alloc:.4f}", f"{peak_res:.4f}", f"{elapsed:.2f}",
                ])
            if args.quick_steps and global_step >= args.quick_steps:
                stop = True
                break
            if global_step == 1 or global_step % 50 == 0:
                print(
                    f"[train] ep={epoch} step={global_step} loss={ep_loss/ep_steps:.4f} "
                    f"l1={ep_l1/ep_steps:.4f} mse={ep_mse/ep_steps:.6f} grad={ep_grad/ep_steps:.4f} "
                    f"temp={ep_temp/ep_steps:.4f} lr={lr_now:.2e} peak_res={peak_res:.2f}GiB "
                    f"static={ep_static/ep_steps:.4f} "
                    f"elapsed={elapsed/60:.1f}m",
                    flush=True,
                )
            if args.max_minutes > 0 and elapsed >= args.max_minutes * 60:
                stop = True
                break
        val = validate(
            model, val_loader, device,
            max_batches=0 if not args.quick_steps else 4,
            change_threshold=args.change_threshold,
        )
        elapsed = time.perf_counter() - t_train
        with open(val_log, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, global_step, f"{val['val_psnr_all']:.5f}", f"{val['val_psnr_kpos']:.5f}",
                f"{val['val_ssim_kpos']:.6f}", f"{val['val_psnr_from_mse_kpos']:.5f}",
                f"{val['val_changed_psnr']:.5f}", f"{val['copy_changed_psnr']:.5f}",
                f"{val['val_changed_l1']:.6f}", f"{val['copy_changed_l1']:.6f}",
                f"{val['val_k0_identity_l1']:.6f}", f"{elapsed:.2f}",
            ])
        changed_for_score = val["val_changed_psnr"] if math.isfinite(val["val_changed_psnr"]) else 0.0
        score = val["val_psnr_kpos"] + 0.25 * changed_for_score + 20.0 * val["val_ssim_kpos"]
        improved = score > best_score
        if improved:
            best_score = score
            best = dict(val)
            best.update({"epoch": epoch, "step": global_step, "score": score})
            if not args.no_save:
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": {
                            "latent_dim": 1024,
                            "base_channels": args.base_channels,
                            "lowres_blocks": args.lowres_blocks,
                            "ref_base": args.ref_base,
                            "output_size": 256,
                            "t_window": args.t_window,
                        },
                        "val_psnr_kpos": val["val_psnr_kpos"],
                        "val_ssim_kpos": val["val_ssim_kpos"],
                        "val_changed_psnr": val["val_changed_psnr"],
                        "epoch": epoch,
                        "step": global_step,
                        "args": vars(args),
                        "metrics": val,
                    },
                    BEST_CKPT,
                )
        rec = {
            "epoch": epoch, "global_step": global_step,
            "train_loss": ep_loss / max(ep_steps, 1), "train_l1": ep_l1 / max(ep_steps, 1),
            "train_mse": ep_mse / max(ep_steps, 1), "train_grad": ep_grad / max(ep_steps, 1),
            "train_temporal": ep_temp / max(ep_steps, 1),
            "train_static_l1": ep_static / max(ep_steps, 1),
            **{k: v for k, v in val.items() if k != "per_k"},
            "per_k": val["per_k"],
            "is_best": bool(improved),
            "epoch_seconds": time.perf_counter() - ep_t0,
            "elapsed_seconds": elapsed,
            "peak_memory": cuda_memory_report(),
        }
        history.append(rec)
        print(
            f"[val] ep={epoch} step={global_step} PSNR(all)={val['val_psnr_all']:.3f} "
            f"PSNR(K>0)={val['val_psnr_kpos']:.3f} SSIM(K>0)={val['val_ssim_kpos']:.4f} "
            f"changedPSNR={val['val_changed_psnr']:.3f} (copy {val['copy_changed_psnr']:.3f}) "
            f"changedL1={val['val_changed_l1']:.5f} best={best_score:.4f} "
            f"peak={cuda_memory_report()['peak_reserved_gb']:.2f}GiB",
            flush=True,
        )
        if stop:
            break
    summary = {
        "status": "ok",
        "version": "v4.0-pixel-v2",
        "parameters": params,
        "train_states": args.train_states,
        "val_states": args.val_states,
        "Ks_train": args.train_Ks,
        "Ks_val": args.val_Ks,
        "T": 32,
        "output_size": 256,
        "training_seconds": time.perf_counter() - t_train,
        "total_seconds": time.perf_counter() - t_data,
        "global_steps": global_step,
        "best": best,
        "history": history,
        "checkpoint": str(BEST_CKPT) if not args.no_save else None,
        "peak_memory": cuda_memory_report(),
        "disk": project_disk_report(),
        "environment": env,
        "raw_frames_persisted": False,
        "loss": {
            "l1": 1.0, "mse": args.mse_weight, "multi_scale_gradient": args.grad_weight,
            "temporal_flicker": args.temporal_weight, "change_weight": args.change_weight,
            "static_residual_l1": args.static_weight,
            "change_threshold": args.change_threshold,
            "lpips_note": "No local LPIPS/VAE weights; multi-scale Laplacian/gradient perceptual loss used instead of LPIPS.",
        },
    }
    write_json(RESULTS_DIR / f"pixel_training{suffix}.json", summary)
    print("=" * 80)
    print(f"V4 PIXEL V2 TRAINING DONE steps={global_step} best={best}")
    print(f"checkpoint={BEST_CKPT}")
    print(f"peak_reserved={summary['peak_memory']['peak_reserved_gb']:.3f} GiB")
    print("=" * 80)


if __name__ == "__main__":
    main()
