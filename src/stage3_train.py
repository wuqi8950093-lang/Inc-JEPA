"""Stage 3 (V2.0): QLoRA fine-tuning on counterfactual pairs.

V2 training objective
---------------------
For every token:
    pred_z = baseline_z + sigmoid(pred_mask) * latent_predictor(hidden)

Loss:
    L = BCE(pred_mask, M_causal) + w_dyn * SmoothL1(pred_z[M=1], branch_z[M=1])
        + w_zero * SmoothL1(pred_z[M=0], baseline_z[M=0])

The model is trained on mixed sequence lengths Seq=256/512/1024. Gradient
checkpointing is enabled per sample only for Seq>512 (measured peak is safe),
so short sequences stay fast while Seq=1024 remains below the 11GiB redline.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import (  # noqa: E402
    CHECKPOINT_DIR,
    LATENT_DIR,
    QWEN_DIR,
    RESULTS_DIR,
    check_available_disk,
    collect_environment,
    configure_environment,
    ensure_project_dirs,
    human_bytes,
    project_disk_report,
    read_json,
    write_json,
)

configure_environment()
ensure_project_dirs()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from model_inc_jepa import (  # noqa: E402
    IncJEPAConfig,
    IncrementalJEPAWorldModel,
    cuda_memory_report,
    set_cuda_memory_limit,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default=str(LATENT_DIR))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=80)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--zero-drift-weight", type=float, default=0.5)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    p.add_argument("--gc-mode", choices=["auto", "all", "none"], default="auto")
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument("--max-val-samples", type=int, default=0)
    p.add_argument("--debug-name", type=str, default="")
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


def prune_checkpoints(keep_names=("checkpoint-best", "checkpoint-last")):
    removed = []
    for child in CHECKPOINT_DIR.iterdir():
        if child.is_dir() and child.name not in keep_names and child.name.startswith(("checkpoint-", "epoch-")):
            shutil.rmtree(child)
            removed.append(child.name)
    return removed


def load_v2_data(data_dir: Path):
    manifest = read_json(data_dir / "manifest_v2.json")
    splits = read_json(data_dir / "splits_v2.json")
    if manifest is None or splits is None:
        raise FileNotFoundError(f"V2 manifest/splits missing in {data_dir}")
    groups: Dict[str, Dict[str, Any]] = {}
    total_bytes = 0
    for tag, info in manifest["groups"].items():
        orig = torch.load(data_dir / info["files"]["orig"], map_location="cpu", weights_only=True)
        target = torch.load(data_dir / info["files"]["target"], map_location="cpu", weights_only=True)
        masks = torch.load(data_dir / info["files"]["masks"], map_location="cpu", weights_only=True)
        if orig.dtype != torch.float16 or target.dtype != torch.float16:
            raise RuntimeError(f"Expected FP16 latents for {tag}, got {orig.dtype}/{target.dtype}")
        groups[tag] = {"orig": orig, "target": target, "masks": masks, "info": info}
        total_bytes += orig.numel() * orig.element_size() + target.numel() * target.element_size()
    return manifest, splits, groups, total_bytes


def set_gc(model, enabled: bool) -> None:
    bb = model.backbone
    currently = bool(getattr(bb, "is_gradient_checkpointing", False))
    if enabled and not currently:
        bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        bb.config.use_cache = False
    elif not enabled and currently:
        bb.gradient_checkpointing_disable()


def batch_for_sample(groups, desc: Dict[str, Any], device: torch.device):
    tag = desc["group"]
    row = int(desc["row"])
    g = groups[tag]
    masks = g["masks"]
    out = {
        "orig": g["orig"][row : row + 1].to(device, non_blocking=True),
        "target": g["target"][row : row + 1].to(device, non_blocking=True),
        "edit_mask": masks["edit_mask"][row : row + 1].to(device, non_blocking=True),
        "causal_target": masks["causal_target"][row : row + 1].to(device, non_blocking=True),
        "time_ids": masks["time_ids"][row : row + 1].to(device, non_blocking=True),
        "role_ids": masks["role_ids"][row : row + 1].to(device, non_blocking=True),
        "object_ids": masks["object_ids"][row : row + 1].to(device, non_blocking=True),
        "instruction_ids": masks["instruction_ids"][row : row + 1].to(device, non_blocking=True),
    }
    return out


@torch.no_grad()
def validate(model, groups, sample_ids, id_to_desc, device, pos_weight, zero_drift_weight, max_samples=0):
    model.eval()
    set_gc(model, False)
    ids = sample_ids[:max_samples] if max_samples and max_samples > 0 else sample_ids
    total = c = d = z = 0.0
    for sid in ids:
        b = batch_for_sample(groups, id_to_desc[int(sid)], device)
        out = model(b["orig"], b["edit_mask"], b["time_ids"], b["role_ids"], b["object_ids"], b["instruction_ids"])
        losses = model.compute_loss(
            out,
            b["orig"],
            b["causal_target"],
            b["edit_mask"],
            target_latents=b["target"],
            dynamics_mask=b["causal_target"],
            pos_weight=pos_weight,
            zero_drift_weight=zero_drift_weight,
        )
        total += float(losses["loss"].detach().item())
        c += float(losses["causal_bce"].item())
        d += float(losses["dynamics_smooth_l1"].item())
        z += float(losses["zero_drift"].item())
    n = max(len(ids), 1)
    model.train()
    return {"val_loss": total / n, "val_causal_bce": c / n, "val_dynamics": d / n, "val_zero_drift": z / n, "val_n": len(ids)}


def main() -> None:
    args = parse_args()
    debug = bool(args.debug_name)
    suffix = "_v2" if not debug else f"_v2_{args.debug_name}"
    data_dir = Path(args.data_dir)
    train_log_path = RESULTS_DIR / f"training_log{suffix}.csv"
    val_log_path = RESULTS_DIR / f"validation_log{suffix}.csv"
    summary_path = RESULTS_DIR / f"stage3_training{suffix}.json"
    print("=" * 80)
    print(f"Inc-JEPA Stage 3 V2.0: QLoRA training ({args.epochs} epochs, batch=1, accum={args.grad_accum})")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    check_available_disk()
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("Stage 3 requires CUDA torch.")
    manifest, splits, groups, latent_bytes = load_v2_data(data_dir)
    samples = {int(s["sample_id"]): s for s in manifest["samples"]}
    train_ids = list(map(int, splits["train"]))
    val_ids = list(map(int, splits["val"]))
    if args.max_train_samples > 0:
        train_ids = train_ids[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_ids = val_ids[: args.max_val_samples]
    print(f"[data] loaded {human_bytes(latent_bytes)} latents into host RAM | groups={list(groups)}")
    print(f"[data] samples total={manifest['total_samples']} train_selected={len(train_ids)} val_selected={len(val_ids)}")
    for tag, g in groups.items():
        print(f"[data] {tag}: orig={tuple(g['orig'].shape)} target={tuple(g['target'].shape)} dtype={g['orig'].dtype} T={g['info']['time_steps']} Seq={g['info']['seq_len']}")
    pos_num = 0
    pos_den = 0
    for sid in train_ids:
        desc = samples[sid]
        m = groups[desc["group"]]["masks"]["causal_target"][int(desc["row"])]
        pos_num += int(m.sum().item())
        pos_den += int(m.numel())
    positive_rate = pos_num / max(pos_den, 1)
    pos_weight = (1.0 - positive_rate) / max(positive_rate, 1e-6)
    print(f"[data] train causal positive rate={positive_rate:.4f} -> pos_weight={pos_weight:.3f}")

    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    torch.manual_seed(20261227)
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    config = IncJEPAConfig(
        llm_path=str(QWEN_DIR),
        latent_dim=int(manifest["latent_dim"]),
        max_time_steps=64,
        tokens_per_frame=int(manifest["tokens_per_frame"]),
        anchor_dim=256,
        anchor_layers=2,
        anchor_heads=4,
        query_layers=2,
        query_heads=4,
        lora_r=8,
        lora_alpha=16,
        load_in_4bit=True,
        gradient_checkpointing=False,
        causal_pos_weight=pos_weight,
        zero_drift_weight=args.zero_drift_weight,
        max_vram_gb=args.max_vram_gb,
    )
    print("[model] loading 4-bit Qwen + LoRA + V2 residual/gated modules ...", flush=True)
    t_model = time.perf_counter()
    model = IncrementalJEPAWorldModel(config)
    model.train()
    set_gc(model, False)
    print(f"[model] loaded in {time.perf_counter()-t_model:.1f}s | {model.parameter_summary()}")
    trainable = model.trainable_parameters()
    if not trainable:
        raise RuntimeError("No trainable parameters.")

    from bitsandbytes.optim import PagedAdamW8bit

    optimizer = PagedAdamW8bit(trainable, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay)
    optimizer_name = "paged_adamw_8bit (PagedAdamW8bit)"
    print(f"[optim] {optimizer_name} | trainable_params={sum(p.numel() for p in trainable):,}")

    steps_per_epoch = math.ceil(len(train_ids) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(args.warmup_steps, 1))
        prog = min(1.0, float(step - args.warmup_steps) / float(max(total_steps - args.warmup_steps, 1)))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    for g in optimizer.param_groups:
        g["lr"] = args.lr * lr_at(0)

    with open(train_log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["epoch", "global_step", "epoch_step", "mean_seq_len_in_group", "max_seq_len_in_group", "loss", "causal_bce", "dynamics_smooth_l1", "zero_drift", "lr", "grad_norm", "peak_allocated_gb", "peak_reserved_gb", "gc", "elapsed_s"]
        )
    with open(val_log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["epoch", "global_step", "val_loss", "val_causal_bce", "val_dynamics_smooth_l1", "val_zero_drift", "val_n", "elapsed_s", "peak_reserved_gb"]
        )
    print(f"[train] steps/epoch={steps_per_epoch} total_optimizer_steps={total_steps} log_every={args.log_every}")
    print(f"[train] logs: {train_log_path}")
    print(f"[train] gc_mode={args.gc_mode} zero_drift_weight={args.zero_drift_weight}")

    best_val = float("inf")
    best_epoch = 0
    global_step = 0
    t_start = time.perf_counter()
    removed = prune_checkpoints()
    if removed:
        print(f"[checkpoints] pruned old checkpoint dirs: {removed}")
    torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(20261227)
    epoch_history: List[Dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order = [train_ids[int(i)] for i in rng.permutation(len(train_ids))]
        epoch_t0 = time.perf_counter()
        ep_loss = ep_c = ep_d = ep_z = 0.0
        ep_batches = 0
        epoch_step = 0
        for step_start in range(0, len(order), args.grad_accum):
            group = order[step_start : step_start + args.grad_accum]
            step_loss = step_c = step_d = step_z = 0.0
            group_seq_lens = []
            group_gc = []
            for sid in group:
                desc = samples[int(sid)]
                seq_len = int(desc["seq_len"])
                use_gc = args.gc_mode == "all" or (args.gc_mode == "auto" and seq_len > 512)
                set_gc(model, use_gc)
                group_seq_lens.append(seq_len)
                group_gc.append(use_gc)
                b = batch_for_sample(groups, desc, device)
                out = model(b["orig"], b["edit_mask"], b["time_ids"], b["role_ids"], b["object_ids"], b["instruction_ids"])
                losses = model.compute_loss(
                    out,
                    b["orig"],
                    b["causal_target"],
                    b["edit_mask"],
                    target_latents=b["target"],
                    dynamics_mask=b["causal_target"],
                    pos_weight=pos_weight,
                    zero_drift_weight=args.zero_drift_weight,
                )
                if not torch.isfinite(losses["loss"]):
                    raise RuntimeError(f"Non-finite loss at epoch={epoch} step={global_step} sample={sid}")
                (losses["loss"] / float(len(group))).backward()
                step_loss += float(losses["loss"].detach().item())
                step_c += float(losses["causal_bce"].item())
                step_d += float(losses["dynamics_smooth_l1"].item())
                step_z += float(losses["zero_drift"].item())
            set_gc(model, False)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad norm at epoch={epoch} step={global_step}")
            lr_now = args.lr * lr_at(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            epoch_step += 1
            n_micro = len(group)
            step_loss /= n_micro
            step_c /= n_micro
            step_d /= n_micro
            step_z /= n_micro
            ep_loss += step_loss
            ep_c += step_c
            ep_d += step_d
            ep_z += step_z
            ep_batches += 1
            peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
            peak_res = torch.cuda.max_memory_reserved() / 1024**3
            if peak_res >= 11.0:
                raise RuntimeError(f"VRAM redline exceeded: peak_reserved={peak_res:.2f} GiB")
            elapsed = time.perf_counter() - t_start
            with open(train_log_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [epoch, global_step, epoch_step, int(round(float(np.mean(group_seq_lens)))), int(max(group_seq_lens)), f"{step_loss:.6f}", f"{step_c:.6f}", f"{step_d:.6f}", f"{step_z:.6f}", f"{lr_now:.8f}", f"{float(grad_norm):.4f}", f"{peak_alloc:.4f}", f"{peak_res:.4f}", int(any(group_gc)), f"{elapsed:.2f}"]
                )
            if global_step == 1 or global_step % args.log_every == 0:
                dt = max(time.perf_counter() - epoch_t0, 1e-6)
                samples_per_s = (epoch_step * n_micro) / dt
                print(
                    f"[epoch {epoch}/{args.epochs}] step {global_step}/{total_steps} (epoch_step {epoch_step}/{steps_per_epoch}) "
                    f"lens={group_seq_lens} loss={step_loss:.4f} bce={step_c:.4f} dyn={step_d:.4f} zero={step_z:.4f} "
                    f"lr={lr_now:.2e} grad_norm={float(grad_norm):.3f} samples/s={samples_per_s:.2f} "
                    f"peak_alloc={peak_alloc:.2f} peak_res={peak_res:.2f}GB",
                    flush=True,
                )
        epoch_time = time.perf_counter() - epoch_t0
        set_gc(model, False)
        t_val = time.perf_counter()
        v = validate(model, groups, val_ids, samples, device, pos_weight, args.zero_drift_weight, max_samples=args.max_val_samples)
        val_time = time.perf_counter() - t_val
        peak_res = torch.cuda.max_memory_reserved() / 1024**3
        elapsed = time.perf_counter() - t_start
        with open(val_log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, global_step, f"{v['val_loss']:.6f}", f"{v['val_causal_bce']:.6f}", f"{v['val_dynamics']:.6f}", f"{v['val_zero_drift']:.6f}", v["val_n"], f"{time.perf_counter()-t_start:.2f}", f"{peak_res:.4f}"])
        improved = v["val_loss"] < best_val
        if improved:
            best_val = v["val_loss"]
            best_epoch = epoch
        meta = {
            "epoch": epoch,
            "global_step": global_step,
            "val_loss": v["val_loss"],
            "val_causal_bce": v["val_causal_bce"],
            "val_dynamics": v["val_dynamics"],
            "val_zero_drift": v["val_zero_drift"],
            "best_val": best_val,
            "best_epoch": best_epoch,
            "is_best": bool(improved),
            "pos_weight": pos_weight,
            "optimizer": optimizer_name,
            "epochs_completed": epoch,
            "zero_drift_weight": args.zero_drift_weight,
        }
        if not args.no_save:
            model.save_checkpoint(CHECKPOINT_DIR / "checkpoint-last", metadata={**meta, "kind": "last"})
            if improved:
                model.save_checkpoint(CHECKPOINT_DIR / "checkpoint-best", metadata={**meta, "kind": "best"})
        peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
        record = {
            "epoch": epoch,
            "train_loss": ep_loss / max(ep_batches, 1),
            "train_causal_bce": ep_c / max(ep_batches, 1),
            "train_dynamics": ep_d / max(ep_batches, 1),
            "train_zero_drift": ep_z / max(ep_batches, 1),
            "val_loss": v["val_loss"],
            "val_causal_bce": v["val_causal_bce"],
            "val_dynamics": v["val_dynamics"],
            "val_zero_drift": v["val_zero_drift"],
            "val_n": v["val_n"],
            "is_best": bool(improved),
            "epoch_seconds": epoch_time,
            "validation_seconds": val_time,
            "peak_allocated_gb": peak_alloc,
            "peak_reserved_gb": peak_res,
            "global_step": global_step,
        }
        epoch_history.append(record)
        print(
            f"[epoch {epoch}] done in {epoch_time:.1f}s (+val {val_time:.1f}s) | train_loss={record['train_loss']:.4f} "
            f"| val_loss={v['val_loss']:.4f} bce={v['val_causal_bce']:.4f} dyn={v['val_dynamics']:.4f} zero={v['val_zero_drift']:.4f} "
            f"| best={best_val:.4f}@{best_epoch} | peak_alloc={peak_alloc:.2f} peak_res={peak_res:.2f}GB",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    if not args.no_save:
        removed = prune_checkpoints()
    checkpoints = sorted([p.name for p in CHECKPOINT_DIR.iterdir() if p.is_dir()])
    if not args.no_save and len(checkpoints) > 2:
        raise RuntimeError(f"Too many checkpoint directories: {checkpoints}")
    final_peak = cuda_memory_report()
    summary = {
        "status": "ok",
        "version": "v2.0",
        "data_dir": str(data_dir),
        "epochs": args.epochs,
        "epochs_completed": len(epoch_history),
        "batch_size": 1,
        "grad_accum": args.grad_accum,
        "optimizer": optimizer_name,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "gc_mode": args.gc_mode,
        "zero_drift_weight": args.zero_drift_weight,
        "latent_dim": int(manifest["latent_dim"]),
        "train_samples": len(train_ids),
        "val_samples": len(val_ids),
        "positive_rate_train": positive_rate,
        "pos_weight": pos_weight,
        "parameter_summary": model.parameter_summary(),
        "config": config.to_dict(),
        "global_step": global_step,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "total_seconds": time.perf_counter() - t_start,
        "epoch_history": epoch_history,
        "peak_memory": final_peak,
        "checkpoint_dirs": checkpoints,
        "training_log": str(train_log_path),
        "validation_log": str(val_log_path),
        "debug": debug,
        "debug_name": args.debug_name,
        "disk": project_disk_report(),
        "environment": env,
    }
    write_json(summary_path, summary)
    print("\n" + "=" * 80)
    print("STAGE 3 V2 COMPLETE" if not debug else "STAGE 3 V2 DEBUG COMPLETE")
    print(f"Best val_loss={best_val:.6f} at epoch {best_epoch} | completed {len(epoch_history)} epochs | total {summary['total_seconds']/60:.1f} min")
    print(f"Peak CUDA reserved={final_peak['peak_reserved_gb']:.3f} GiB | allocated={final_peak['peak_allocated_gb']:.3f} GiB (< 11 GiB)")
    print(f"Checkpoints: {checkpoints}")
    print(f"Summary: {summary_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
