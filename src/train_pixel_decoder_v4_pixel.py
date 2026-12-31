"""Train the V4 lightweight spatio-temporal latent-to-pixel decoder.

Data are rendered in memory from gym-pusht and encoded with the frozen local
ViT-L/16; no raw frames are persisted.  Training uses L1 + multi-scale
gradient/perceptual loss + temporal flicker consistency under BF16 autocast.
Peak process memory is hard-capped below 8 GiB during training.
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

from pixel_data_v4_pixel import (  # noqa: E402
    PixelClipDataset,
    build_pixel_sequences,
    load_v2_train_pairs,
)
from pixel_decoder_v4_pixel import (  # noqa: E402
    SpatioTemporalPixelDecoder,
    multi_scale_gradient_loss,
    parameter_count,
    psnr_torch,
    ssim_torch,
    temporal_flicker_loss,
)
from model_inc_jepa import cuda_memory_report, set_cuda_memory_limit  # noqa: E402


CKPT_DIR = PROJECT_ROOT / "checkpoints_v4_pixel"
BEST_CKPT = CKPT_DIR / "pixel_decoder_best_v4_pixel.pt"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--max-minutes", type=float, default=26.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--t-window", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--grad-weight", type=float, default=0.5)
    p.add_argument("--temporal-weight", type=float, default=0.2)
    p.add_argument("--mse-weight", type=float, default=10.0)
    p.add_argument("--init-checkpoint", type=str, default="")
    p.add_argument("--max-vram-gb", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--train-states", type=int, default=64)
    p.add_argument("--val-states", type=int, default=8)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--debug-name", type=str, default="")
    p.add_argument("--quick-steps", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def validate(model, loader, device, max_batches: int = 0):
    model.eval()
    n_frames = 0
    sse = 0.0
    l1_sum = 0.0
    psnr_sum = 0.0
    ssim_sum = 0.0
    for bi, (lat, frames) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        lat = lat.to(device)
        frames = frames.to(device)
        B, T, C, H, W = frames.shape
        target = F.interpolate(
            frames.reshape(B * T, C, H, W), size=(256, 256), mode="bicubic", align_corners=False
        ).clamp(0, 1)
        pred = model(lat).float().reshape(B * T, C, 256, 256)
        sse += float(((pred - target) ** 2).sum().item())
        l1_sum += float(F.l1_loss(pred, target, reduction="sum").item())
        psnr_sum += float(psnr_torch(pred, target).sum().item())
        ssim_sum += float(ssim_torch(pred, target).sum().item())
        n_frames += B * T
    mse = sse / max(n_frames * 3 * 256 * 256, 1)
    psnr_direct = -10.0 * math.log10(max(mse, 1e-12))
    return {
        "val_psnr": psnr_sum / max(n_frames, 1),
        "val_psnr_from_mse": psnr_direct,
        "val_ssim": ssim_sum / max(n_frames, 1),
        "val_l1": l1_sum / max(n_frames * 3 * 256 * 256, 1),
        "val_frames": n_frames,
    }


def main():
    args = parse_args()
    suffix = "_v4_pixel" if not args.debug_name else f"_v4_pixel_{args.debug_name}"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("Inc-JEPA V4.0 pixel decoder training (25.95M params, in-memory frames)")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    check_available_disk(min_free_gb=25.0)
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("V4 pixel training requires CUDA torch.")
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
    val_pairs = all_train_pairs[88:88 + args.val_states]  # isolated training seeds, never locked test
    Ks = [0, 1, 4, 8]
    t_data = time.perf_counter()
    print(f"[data] rendering train={len(train_pairs)} val={len(val_pairs)} states, K={Ks}", flush=True)
    train_data = build_pixel_sequences(train_pairs, Ks, T=32, device=device)
    val_data = build_pixel_sequences(val_pairs, Ks, T=32, device=device)
    print(f"[data] built in {time.perf_counter()-t_data:.1f}s", flush=True)
    train_ds = PixelClipDataset(train_data, T_win=args.t_window)
    val_ds = PixelClipDataset(val_data, T_win=args.t_window)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)
    print(f"[data] train_clips={len(train_ds)} val_clips={len(val_ds)}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = SpatioTemporalPixelDecoder(latent_dim=1024, base_channels=384, lowres_blocks=7, output_size=256).to(device)
    print(f"[model] parameters={parameter_count(model):,}")
    best_score = -1e9
    best = None
    if args.init_checkpoint:
        init_ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
        best_score = float(init_ckpt["val_psnr"]) + 20.0 * float(init_ckpt["val_ssim"])
        best = {
            "val_psnr": float(init_ckpt["val_psnr"]),
            "val_ssim": float(init_ckpt["val_ssim"]),
            "val_l1": float(init_ckpt["val_l1"]),
            "epoch": init_ckpt.get("epoch", 0),
            "step": init_ckpt.get("step", 0),
            "score": best_score,
            "loaded_from": args.init_checkpoint,
        }
        print(f"[model] initialized from {args.init_checkpoint} best_score={best_score:.4f}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    train_log = RESULTS_DIR / f"pixel_training_log{suffix}.csv"
    with open(train_log, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "epoch", "step", "loss", "l1", "mse", "grad", "temporal", "lr",
            "peak_allocated_gb", "peak_reserved_gb", "elapsed_s",
        ])
    val_log = RESULTS_DIR / f"pixel_validation_log{suffix}.csv"
    with open(val_log, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "step", "val_psnr", "val_ssim", "val_l1", "val_frames", "elapsed_s"])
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
        ep_loss = ep_l1 = ep_mse = ep_grad = ep_temp = 0.0
        ep_steps = 0
        for lat, frames in train_loader:
            lat = lat.to(device, non_blocking=True)
            frames = frames.to(device, non_blocking=True)
            B, T, C, H, W = frames.shape
            target = F.interpolate(
                frames.reshape(B * T, C, H, W), size=(256, 256), mode="bicubic", align_corners=False
            ).clamp(0, 1).reshape(B, T, C, 256, 256)
            lr_now = args.lr * lr_at(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(lat)
                l1 = F.l1_loss(pred.float(), target)
                mse_loss = F.mse_loss(pred.float(), target)
                grad = multi_scale_gradient_loss(pred.float(), target)
                temp = temporal_flicker_loss(pred.float(), target)
                loss = l1 + args.mse_weight * mse_loss + args.grad_weight * grad + args.temporal_weight * temp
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
            peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
            peak_res = torch.cuda.max_memory_reserved() / 1024**3
            if peak_res >= 8.0:
                raise RuntimeError(f"V4 pixel training VRAM >8GiB: reserved={peak_res:.3f}")
            elapsed = time.perf_counter() - t_train
            with open(train_log, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    epoch, global_step, f"{float(loss.detach().item()):.6f}",
                    f"{float(l1.detach().item()):.6f}", f"{float(mse_loss.detach().item()):.6f}",
                    f"{float(grad.detach().item()):.6f}",
                    f"{float(temp.detach().item()):.6f}", f"{lr_now:.8f}",
                    f"{peak_alloc:.4f}", f"{peak_res:.4f}", f"{elapsed:.2f}",
                ])
            if args.quick_steps and global_step >= args.quick_steps:
                stop = True
                break
            if global_step == 1 or global_step % 25 == 0:
                print(
                    f"[train] ep={epoch} step={global_step} loss={ep_loss/ep_steps:.4f} "
                    f"l1={ep_l1/ep_steps:.4f} mse={ep_mse/ep_steps:.6f} grad={ep_grad/ep_steps:.4f} temp={ep_temp/ep_steps:.4f} "
                    f"lr={lr_now:.2e} peak_res={peak_res:.2f}GiB elapsed={elapsed/60:.1f}m",
                    flush=True,
                )
            if args.max_minutes > 0 and elapsed >= args.max_minutes * 60:
                stop = True
                break
        val = validate(model, val_loader, device, max_batches=0 if not args.quick_steps else 4)
        elapsed = time.perf_counter() - t_train
        with open(val_log, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, global_step, f"{val['val_psnr']:.5f}", f"{val['val_ssim']:.6f}",
                f"{val['val_l1']:.6f}", val["val_frames"], f"{elapsed:.2f}",
            ])
        score = val["val_psnr"] + 20.0 * val["val_ssim"]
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
                            "base_channels": 384,
                            "lowres_blocks": 7,
                            "output_size": 256,
                            "t_window": args.t_window,
                        },
                        "val_psnr": val["val_psnr"],
                        "val_ssim": val["val_ssim"],
                        "val_l1": val["val_l1"],
                        "epoch": epoch,
                        "step": global_step,
                        "args": vars(args),
                    },
                    BEST_CKPT,
                )
        rec = {
            "epoch": epoch, "global_step": global_step, "train_loss": ep_loss / max(ep_steps, 1),
            "train_l1": ep_l1 / max(ep_steps, 1), "train_mse": ep_mse / max(ep_steps, 1),
            "train_grad": ep_grad / max(ep_steps, 1),
            "train_temporal": ep_temp / max(ep_steps, 1), **val,
            "is_best": bool(improved), "epoch_seconds": time.perf_counter() - ep_t0,
            "elapsed_seconds": elapsed,
            "peak_memory": cuda_memory_report(),
        }
        history.append(rec)
        print(
            f"[val] ep={epoch} step={global_step} PSNR={val['val_psnr']:.3f} "
            f"SSIM={val['val_ssim']:.4f} L1={val['val_l1']:.5f} best={best_score:.4f} "
            f"peak={cuda_memory_report()['peak_reserved_gb']:.2f}GiB",
            flush=True,
        )
        if stop:
            break
    summary = {
        "status": "ok",
        "version": "v4.0-pixel",
        "parameters": parameter_count(model),
        "train_states": args.train_states,
        "val_states": args.val_states,
        "Ks": Ks,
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
            "l1": 1.0, "multi_scale_gradient": args.grad_weight,
            "temporal_flicker": args.temporal_weight, "mse": args.mse_weight,
            "lpips_note": "No local LPIPS/VAE weights; multi-scale Laplacian/gradient perceptual loss used instead of LPIPS.",
        },
    }
    write_json(RESULTS_DIR / f"pixel_training{suffix}.json", summary)
    print("=" * 80)
    print(f"V4 PIXEL TRAINING DONE steps={global_step} best={best} peak={summary['peak_memory']['peak_reserved_gb']:.3f}GiB")
    print(f"checkpoint={BEST_CKPT}")
    print("=" * 80)


if __name__ == "__main__":
    main()
