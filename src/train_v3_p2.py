"""Phase-2 mixed-scale QLoRA training on 64/24 cascade states.

Initialization is read-only from the Phase-1 best checkpoint.  All 448
Seq=1024 transitions and 168 Seq=2048 transitions are used for two epochs with
the V2 counterfactual objective (causal BCE + full-domain Smooth-L1 + zero
drift).  The deterministic Phase-2 selector does not require the MLP monitor,
so the monitor is frozen and Phase-2 checkpoints are written only under
``checkpoints_v3_p2``.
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

from cascading_data_v3_p2 import build_step_tensors, load_cascade_meta, load_cascade_payload  # noqa: E402
from model_cascading_v3_p2 import CascadingJEPAV3P2  # noqa: E402
from model_inc_jepa import IncJEPAConfig, cuda_memory_report, set_cuda_memory_limit  # noqa: E402


P1_CKPT = PROJECT_ROOT / "checkpoints_v3" / "checkpoint-best_v3"
P2_CKPT_DIR = PROJECT_ROOT / "checkpoints_v3_p2"
KEEP_P2 = ("checkpoint-best_v3_p2", "checkpoint-last_v3_p2")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--zero-drift-weight", type=float, default=0.5)
    p.add_argument("--val-max-units", type=int, default=0)
    p.add_argument("--max-train-units", type=int, default=0)
    p.add_argument("--gc-threshold-seq", type=int, default=2048)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    p.add_argument("--debug-name", type=str, default="")
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


def set_gc(model, enabled: bool) -> None:
    bb = model.backbone
    currently = bool(getattr(bb, "is_gradient_checkpointing", False))
    if enabled and not currently:
        bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        bb.config.use_cache = False
    elif not enabled and currently:
        bb.gradient_checkpointing_disable()


def to_device(sample: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = dict(sample)
    for key in (
        "orig",
        "target",
        "edit_mask",
        "causal_target",
        "time_ids",
        "role_ids",
        "object_ids",
        "instruction_ids",
    ):
        out[key] = sample[key].to(device, non_blocking=True)
    return out


def build_units(split: str, T: int, n_base: int):
    return [(split, T, int(b), int(s)) for b in range(n_base) for s in range(7)]


def load_sources():
    out = {}
    for T in (32, 64):
        tr = load_cascade_payload("train", T)
        tr_m = load_cascade_meta("train", T)
        dv = load_cascade_payload("dev", T)
        dv_m = load_cascade_meta("dev", T)
        out[T] = {"train": (tr, tr_m), "dev": (dv, dv_m)}
    return out


@torch.no_grad()
def validate(model, sources, val_units, device, args, pos_weight):
    model.eval()
    set_gc(model, False)
    total = c = d = z = 0.0
    for split, T, b, s in val_units:
        payload, meta = sources[T]["dev"]
        bd = to_device(build_step_tensors(payload, meta, b, s), device)
        out = model(
            bd["orig"], bd["edit_mask"], bd["time_ids"], bd["role_ids"],
            bd["object_ids"], bd["instruction_ids"],
        )
        loss = model.compute_loss(
            out, bd["orig"], bd["causal_target"], bd["edit_mask"],
            target_latents=bd["target"], dynamics_mask=bd["causal_target"],
            pos_weight=pos_weight, zero_drift_weight=args.zero_drift_weight,
        )
        total += float(loss["loss"].item())
        c += float(loss["causal_bce"].item())
        d += float(loss["dynamics_smooth_l1"].item())
        z += float(loss["zero_drift"].item())
    n = max(len(val_units), 1)
    return {
        "val_loss": total / n,
        "val_causal_bce": c / n,
        "val_dynamics": d / n,
        "val_zero_drift": z / n,
        "val_n": len(val_units),
    }


def main():
    args = parse_args()
    debug = bool(args.debug_name)
    suffix = "_v3_p2" if not debug else f"_v3_p2_{args.debug_name}"
    P2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("Inc-JEPA V3.0 Phase-2 mixed-scale training (64/24 states; Seq=1024/2048)")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    free = check_available_disk(min_free_gb=25.0)
    print(f"[disk] free={free:.2f} GiB")
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("Phase-2 training requires CUDA torch.")
    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    torch.manual_seed(20261230)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sources = load_sources()
    train_units = []
    for T in (32, 64):
        train_units.extend(build_units("train", T, int(sources[T]["train"][0]["n_base"])))
    if args.max_train_units > 0:
        train_units = train_units[: args.max_train_units]
    val_units = []
    for T in (32, 64):
        val_units.extend(build_units("dev", T, int(sources[T]["dev"][0]["n_base"])))
    if args.val_max_units > 0:
        val_units = val_units[: args.val_max_units]
    n32 = sum(1 for u in train_units if u[1] == 32)
    n64 = sum(1 for u in train_units if u[1] == 64)
    print(f"[data] train_units={len(train_units)} (Seq1024={n32}, Seq2048={n64}); val_units={len(val_units)}")

    if not P1_CKPT.exists():
        raise FileNotFoundError(f"Phase-1 checkpoint required as read-only initialization: {P1_CKPT}")
    v2_ckpt = CHECKPOINT_DIR / "checkpoint-best"
    config = IncJEPAConfig.load(v2_ckpt / "config.json")
    config.llm_path = str(QWEN_DIR)
    config.max_vram_gb = args.max_vram_gb
    config.gradient_checkpointing = False
    config.zero_drift_weight = args.zero_drift_weight
    print(f"[model] init read-only: V2={v2_ckpt} -> Phase1={P1_CKPT}", flush=True)
    t0 = time.perf_counter()
    model = CascadingJEPAV3P2(config)
    model.load_checkpoint(v2_ckpt)
    model.load_checkpoint_v3(P1_CKPT)
    for p in model.drift_monitor.parameters():
        p.requires_grad_(False)
    model.train()
    set_gc(model, False)
    print(f"[model] loaded in {time.perf_counter()-t0:.1f}s | {model.parameter_summary()}")
    trainable = [p for p in model.parameters() if p.requires_grad]
    from bitsandbytes.optim import PagedAdamW8bit

    optimizer = PagedAdamW8bit(
        trainable, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay
    )
    optimizer_name = "paged_adamw_8bit (PagedAdamW8bit)"
    print(f"[optim] {optimizer_name} trainable={sum(p.numel() for p in trainable):,} lr={args.lr}")
    pos_weight = 4.103364554943289  # retain V2/P1 router calibration for the high-gate selector
    steps_per_epoch = math.ceil(len(train_units) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(args.warmup_steps, 1))
        prog = min(1.0, float(step - args.warmup_steps) / float(max(total_steps - args.warmup_steps, 1)))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    train_log = RESULTS_DIR / f"training_log{suffix}.csv"
    val_log = RESULTS_DIR / f"validation_log{suffix}.csv"
    train_cols = [
        "epoch", "global_step", "epoch_unit", "mean_seq_len", "max_seq_len", "loss",
        "causal_bce", "dynamics_smooth_l1", "zero_drift", "lr", "grad_norm",
        "peak_allocated_gb", "peak_reserved_gb", "gc", "elapsed_s",
    ]
    with open(train_log, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(train_cols)
    with open(val_log, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "epoch", "global_step", "val_loss", "val_causal_bce", "val_dynamics_smooth_l1",
            "val_zero_drift", "val_n", "elapsed_s", "peak_reserved_gb",
        ])
    for child in P2_CKPT_DIR.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-") and child.name not in KEEP_P2:
            shutil.rmtree(child)
            print(f"[checkpoints_v3_p2] pruned {child.name}")

    rng = np.random.default_rng(20261230)
    best_val = float("inf")
    best_epoch = 0
    global_step = 0
    epoch_history = []
    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order = [train_units[int(i)] for i in rng.permutation(len(train_units))]
        epoch_t0 = time.perf_counter()
        ep = {"loss": 0.0, "causal_bce": 0.0, "dynamics": 0.0, "zero": 0.0}
        ep_steps = 0
        epoch_unit = 0
        for start in range(0, len(order), args.grad_accum):
            group = order[start : start + args.grad_accum]
            step_loss = step_bce = step_dyn = step_zero = 0.0
            group_seq = []
            group_gc = []
            for split, T, b, s in group:
                payload, meta = sources[T]["train"]
                seq_len = int(payload["seq_len"])
                use_gc = seq_len >= args.gc_threshold_seq
                set_gc(model, use_gc)
                group_seq.append(seq_len)
                group_gc.append(use_gc)
                bd = to_device(build_step_tensors(payload, meta, b, s), device)
                out = model(
                    bd["orig"], bd["edit_mask"], bd["time_ids"], bd["role_ids"],
                    bd["object_ids"], bd["instruction_ids"],
                )
                loss = model.compute_loss(
                    out, bd["orig"], bd["causal_target"], bd["edit_mask"],
                    target_latents=bd["target"], dynamics_mask=bd["causal_target"],
                    pos_weight=pos_weight, zero_drift_weight=args.zero_drift_weight,
                )
                if not torch.isfinite(loss["loss"]):
                    raise RuntimeError(f"Non-finite loss epoch={epoch} unit={b}/{s}")
                (loss["loss"] / float(len(group))).backward()
                step_loss += float(loss["loss"].detach().item())
                step_bce += float(loss["causal_bce"].item())
                step_dyn += float(loss["dynamics_smooth_l1"].item())
                step_zero += float(loss["zero_drift"].item())
                epoch_unit += 1
                del bd, out, loss
                if epoch_unit % 50 == 0:
                    print(
                        f"[epoch {epoch}] unit {epoch_unit}/{len(order)} step_loss={step_loss:.4f} "
                        f"peak_res={torch.cuda.max_memory_reserved()/1024**3:.2f}GiB",
                        flush=True,
                    )
            set_gc(model, False)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad norm epoch={epoch} step={global_step}")
            lr_now = args.lr * lr_at(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            ep_steps += 1
            n = len(group)
            m = {k: v / n for k, v in (
                ("loss", step_loss), ("causal_bce", step_bce),
                ("dynamics", step_dyn), ("zero", step_zero),
            )}
            for k in ep:
                ep[k] += m[k]
            peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
            peak_res = torch.cuda.max_memory_reserved() / 1024**3
            if peak_res >= 11.0:
                raise RuntimeError(f"VRAM redline exceeded: peak_reserved={peak_res:.2f} GiB")
            elapsed = time.perf_counter() - t_start
            with open(train_log, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    epoch, global_step, epoch_unit, int(round(float(np.mean(group_seq)))),
                    int(max(group_seq)), f"{m['loss']:.6f}", f"{m['causal_bce']:.6f}",
                    f"{m['dynamics']:.6f}", f"{m['zero']:.6f}", f"{lr_now:.8f}",
                    f"{float(grad_norm):.4f}", f"{peak_alloc:.4f}", f"{peak_res:.4f}",
                    int(any(group_gc)), f"{elapsed:.2f}",
                ])
            if global_step == 1 or global_step % args.log_every == 0:
                print(
                    f"[epoch {epoch}/{args.epochs}] step {global_step}/{total_steps} units={n} "
                    f"loss={m['loss']:.4f} bce={m['causal_bce']:.4f} dyn={m['dynamics']:.4f} "
                    f"zero={m['zero']:.4f} lr={lr_now:.2e} grad={float(grad_norm):.3f} "
                    f"peak_res={peak_res:.2f}GiB",
                    flush=True,
                )
        t_val = time.perf_counter()
        v = validate(model, sources, val_units, device, args, pos_weight)
        val_seconds = time.perf_counter() - t_val
        peak_res = torch.cuda.max_memory_reserved() / 1024**3
        elapsed = time.perf_counter() - t_start
        with open(val_log, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, global_step, f"{v['val_loss']:.6f}", f"{v['val_causal_bce']:.6f}",
                f"{v['val_dynamics']:.6f}", f"{v['val_zero_drift']:.6f}", v["val_n"],
                f"{elapsed:.2f}", f"{peak_res:.4f}",
            ])
        improved = v["val_loss"] < best_val
        if improved:
            best_val = v["val_loss"]
            best_epoch = epoch
        meta = {
            "epoch": epoch, "global_step": global_step, "val": v, "best_val": best_val,
            "best_epoch": best_epoch, "is_best": bool(improved), "optimizer": optimizer_name,
            "init_phase1_checkpoint": str(P1_CKPT), "train_units": len(train_units),
            "val_units": len(val_units), "train_lengths": [32, 64],
            "selector": "dual_gate_0.80_0.008_topK_0.03125_dev_calibrated",
        }
        if not args.no_save:
            model.save_checkpoint_v3_p2(
                P2_CKPT_DIR / "checkpoint-last_v3_p2", metadata={**meta, "kind": "last"}
            )
            if improved:
                model.save_checkpoint_v3_p2(
                    P2_CKPT_DIR / "checkpoint-best_v3_p2", metadata={**meta, "kind": "best"}
                )
        rec = {
            "epoch": epoch,
            "train_loss": ep["loss"] / max(ep_steps, 1),
            "train_causal_bce": ep["causal_bce"] / max(ep_steps, 1),
            "train_dynamics": ep["dynamics"] / max(ep_steps, 1),
            "train_zero_drift": ep["zero"] / max(ep_steps, 1),
            "val": v,
            "is_best": bool(improved),
            "validation_seconds": val_seconds,
            "global_step": global_step,
            "peak_reserved_gb": peak_res,
        }
        epoch_history.append(rec)
        print(
            f"[epoch {epoch}] val_loss={v['val_loss']:.5f} best={best_val:.5f}@{best_epoch} "
            f"peak_res={peak_res:.2f}GiB",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
    final_peak = cuda_memory_report()
    ckpts = sorted(p.name for p in P2_CKPT_DIR.iterdir() if p.is_dir())
    if not args.no_save and (len(ckpts) > 2 or any(n not in KEEP_P2 for n in ckpts)):
        raise RuntimeError(f"Unexpected Phase-2 checkpoint directories: {ckpts}")
    summary = {
        "status": "ok",
        "version": "v3.0-phase2",
        "init_phase1_checkpoint": str(P1_CKPT),
        "checkpoint_v3_p2_dir": str(P2_CKPT_DIR),
        "checkpoint_dirs": ckpts,
        "epochs": args.epochs,
        "epochs_completed": len(epoch_history),
        "grad_accum": args.grad_accum,
        "batch_size": 1,
        "optimizer": optimizer_name,
        "lr": args.lr,
        "zero_drift_weight": args.zero_drift_weight,
        "pos_weight": pos_weight,
        "train_units": len(train_units),
        "val_units": len(val_units),
        "train_units_seq1024": n32,
        "train_units_seq2048": n64,
        "global_step": global_step,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "total_seconds": time.perf_counter() - t_start,
        "epoch_history": epoch_history,
        "peak_memory": final_peak,
        "v3_p2_settings": model.v3_p2_settings,
        "parameter_summary": model.parameter_summary(),
        "training_log": str(train_log),
        "validation_log": str(val_log),
        "disk": project_disk_report(),
        "environment": env,
    }
    write_json(RESULTS_DIR / f"stage3_training{suffix}.json", summary)
    print(f"Peak reserved={final_peak['peak_reserved_gb']:.3f} GiB; checkpoints={ckpts}")
    print(f"Summary: {RESULTS_DIR / f'stage3_training{suffix}.json'}")


if __name__ == "__main__":
    main()
