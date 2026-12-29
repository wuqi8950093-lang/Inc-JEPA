"""V3.0 phase-1 QLoRA fine-tuning with cascading consistency.

Objective per consecutive cascade pair (s, s+1):

    L = L_V2(step s) + L_V2(step s+1 from the model's own step-s output)
        + lambda_mon * (BCE_monitor(s) + BCE_monitor(s+1))
        + lambda_cc * CascadingConsistencyLoss(s+1 -> s+2)

The consistency term compares the closed-loop student's step-(s+2) prediction
with a detached full-recompute teacher that starts from the ground-truth
step-(s+1) state.  Training uses 4-bit QLoRA, BF16, Paged AdamW 8-bit, batch
size one, gradient accumulation, and a hard CUDA allocator cap below 11 GiB.
Only two lightweight V3 checkpoints are retained under ``checkpoints_v3``.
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
import torch.nn.functional as F  # noqa: E402

from cascading_data_v3 import (  # noqa: E402
    build_step_tensors,
    load_cascade_meta,
    load_cascade_payload,
    reordered_to_natural,
)
from model_cascading_v3 import CascadingJEPAV3  # noqa: E402
from model_inc_jepa import (  # noqa: E402
    IncJEPAConfig,
    cuda_memory_report,
    set_cuda_memory_limit,
)


CHECKPOINT_V3_DIR = PROJECT_ROOT / "checkpoints_v3"
KEEP_V3 = ("checkpoint-best_v3", "checkpoint-last_v3")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-lengths", nargs="+", type=int, default=[32])
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--monitor-lr", type=float, default=1e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--zero-drift-weight", type=float, default=0.5)
    p.add_argument("--monitor-loss-weight", type=float, default=0.2)
    p.add_argument("--consistency-weight", type=float, default=0.5)
    p.add_argument("--consistency-bg-weight", type=float, default=0.25)
    p.add_argument("--refresh-budget-fraction", type=float, default=0.125)
    p.add_argument("--refresh-threshold", type=float, default=0.25)
    p.add_argument("--refresh-min-gate", type=float, default=0.05)
    p.add_argument("--refresh-min-delta", type=float, default=0.002)
    p.add_argument("--val-bases", type=int, default=8)
    p.add_argument("--max-train-units", type=int, default=0)
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    p.add_argument("--log-every", type=int, default=4)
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


def unit_key(split: str, T: int, base: int, step: int) -> str:
    return f"{split}_t{T}_b{base}_s{step}"


def build_units(split: str, T: int, n_base: int, max_steps: int = 7):
    return [(split, T, int(b), int(s)) for b in range(n_base) for s in range(max_steps)]


def load_sources(lengths: List[int]):
    sources = {}
    for T in lengths:
        tr_data = load_cascade_payload("train", T)
        tr_meta = load_cascade_meta("train", T)
        ev_data = load_cascade_payload("eval", T)
        ev_meta = load_cascade_meta("eval", T)
        sources[T] = {
            "train": (tr_data, tr_meta),
            "eval": (ev_data, ev_meta),
        }
    return sources


@torch.no_grad()
def teacher_step(model, sample):
    """Deterministic full-recompute teacher (no cache, no gradient)."""
    was_training = model.training
    model.eval()
    out = model(
        sample["orig"],
        sample["edit_mask"],
        sample["time_ids"],
        sample["role_ids"],
        sample["object_ids"],
        sample["instruction_ids"],
    )
    if was_training:
        model.train()
    return out


def consistency_loss(student_out, teacher_out, sample, payload, step_index: int, bg_weight: float):
    order = sample["order"]
    N = int(sample["seq_len"])
    device = student_out["pred_latents"].device
    s_nat = reordered_to_natural(student_out["pred_latents"], order.to(device), N)
    t_nat = reordered_to_natural(teacher_out["pred_latents"], order.to(device), N).detach()
    causal_nat = payload["causal_targets"][sample["base_index"], step_index].to(device).bool()
    bg_nat = ~causal_nat
    loss_c = F.smooth_l1_loss(s_nat[0][causal_nat], t_nat[0][causal_nat], beta=0.1, reduction="mean")
    loss_bg = F.smooth_l1_loss(s_nat[0][bg_nat], t_nat[0][bg_nat], beta=0.1, reduction="mean")
    return loss_c + float(bg_weight) * loss_bg, loss_c.detach(), loss_bg.detach()


@torch.no_grad()
def validate_v3(model, sources, val_units, device, args, pos_weight):
    model.eval()
    set_gc(model, False)
    totals = {
        "val_loss": 0.0,
        "val_loss_a": 0.0,
        "val_loss_b": 0.0,
        "val_causal_bce": 0.0,
        "val_dynamics": 0.0,
        "val_zero_drift": 0.0,
        "val_monitor": 0.0,
        "val_consistency": 0.0,
        "val_consistency_causal": 0.0,
        "val_consistency_bg": 0.0,
    }
    n = 0
    for split, T, b, s in val_units:
        payload, meta = sources[T]["eval"]
        samp_a = to_device(build_step_tensors(payload, meta, b, s), device)
        out_a = model(
            samp_a["orig"], samp_a["edit_mask"], samp_a["time_ids"], samp_a["role_ids"],
            samp_a["object_ids"], samp_a["instruction_ids"],
        )
        loss_a = model.compute_loss(
            out_a, samp_a["orig"], samp_a["causal_target"], samp_a["edit_mask"],
            target_latents=samp_a["target"], dynamics_mask=samp_a["causal_target"],
            pos_weight=pos_weight, zero_drift_weight=args.zero_drift_weight,
        )
        mon_a = model.monitor_loss(
            out_a, samp_a["causal_target"], pos_weight=float(model.v3_settings["monitor_pos_weight"])
        )
        zhat = reordered_to_natural(out_a["pred_latents"], samp_a["order"].to(device), samp_a["seq_len"]).detach()
        samp_b_true = build_step_tensors(payload, meta, b, s + 1)
        samp_b = to_device(build_step_tensors(payload, meta, b, s + 1, z_in_override=zhat[0]), device)
        t_out = teacher_step(model, to_device(samp_b_true, device))
        out_b = model(
            samp_b["orig"], samp_b["edit_mask"], samp_b["time_ids"], samp_b["role_ids"],
            samp_b["object_ids"], samp_b["instruction_ids"],
        )
        loss_b = model.compute_loss(
            out_b, samp_b["orig"], samp_b["causal_target"], samp_b["edit_mask"],
            target_latents=samp_b["target"], dynamics_mask=samp_b["causal_target"],
            pos_weight=pos_weight, zero_drift_weight=args.zero_drift_weight,
        )
        mon_b = model.monitor_loss(
            out_b, samp_b["causal_target"], pos_weight=float(model.v3_settings["monitor_pos_weight"])
        )
        cc, cc_c, cc_bg = consistency_loss(
            out_b, t_out, samp_b, payload, s + 1, args.consistency_bg_weight
        )
        total = (
            loss_a["loss"] + loss_b["loss"]
            + args.monitor_loss_weight * (mon_a + mon_b)
            + args.consistency_weight * cc
        )
        totals["val_loss"] += float(total.item())
        totals["val_loss_a"] += float(loss_a["loss"].item())
        totals["val_loss_b"] += float(loss_b["loss"].item())
        totals["val_causal_bce"] += float(loss_a["causal_bce"].item() + loss_b["causal_bce"].item())
        totals["val_dynamics"] += float(loss_a["dynamics_smooth_l1"].item() + loss_b["dynamics_smooth_l1"].item())
        totals["val_zero_drift"] += float(loss_a["zero_drift"].item() + loss_b["zero_drift"].item())
        totals["val_monitor"] += float((mon_a + mon_b).item())
        totals["val_consistency"] += float(cc.item())
        totals["val_consistency_causal"] += float(cc_c.item())
        totals["val_consistency_bg"] += float(cc_bg.item())
        n += 1
    denom = max(n, 1)
    for k in list(totals):
        totals[k] /= denom
    totals["val_n"] = n
    return totals


def main():
    args = parse_args()
    debug = bool(args.debug_name)
    suffix = "_v3" if not debug else f"_v3_{args.debug_name}"
    CHECKPOINT_V3_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("Inc-JEPA V3.0 phase-1 training: drift monitor + cascading consistency")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    free = check_available_disk(min_free_gb=25.0)
    print(f"[disk] project free={free:.2f} GiB")
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("V3 training requires CUDA torch.")
    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    torch.manual_seed(20261228)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    sources = load_sources(args.train_lengths)
    if 32 not in sources:
        sources.update(load_sources([32]))
    train_units: List[tuple] = []
    for T in args.train_lengths:
        payload, meta = sources[T]["train"]
        n_base = int(payload["n_base"])
        train_units.extend(build_units("train", T, n_base, max_steps=7))
    if args.max_train_units > 0:
        train_units = train_units[: args.max_train_units]
    # Validation always uses the held-out eval base trajectories at Seq=1024.
    ev_payload, ev_meta = sources[32]["eval"] if 32 in sources else load_sources([32])[32]["eval"]
    val_units = build_units("eval", 32, min(args.val_bases, int(ev_payload["n_base"])), max_steps=7)
    print(f"[data] train_units={len(train_units)} val_units={len(val_units)} train_lengths={args.train_lengths}")
    print("[data] each unit = two consecutive closed-loop student transitions plus one detached full-recompute teacher")

    # V2 best checkpoint is read-only; V3 starts from its weights.
    v2_ckpt = CHECKPOINT_DIR / "checkpoint-best"
    config = IncJEPAConfig.load(v2_ckpt / "config.json")
    config.llm_path = str(QWEN_DIR)
    config.max_vram_gb = args.max_vram_gb
    config.gradient_checkpointing = False
    config.zero_drift_weight = args.zero_drift_weight
    print(f"[model] loading read-only V2 weights from {v2_ckpt}", flush=True)
    t0 = time.perf_counter()
    model = CascadingJEPAV3(config)
    model.load_checkpoint(v2_ckpt)
    model.v3_settings.update(
        {
            "refresh_budget_fraction": args.refresh_budget_fraction,
            "refresh_threshold": args.refresh_threshold,
            "refresh_min_gate": args.refresh_min_gate,
            "refresh_min_delta_rms": args.refresh_min_delta,
        }
    )
    model.train()
    set_gc(model, False)
    print(f"[model] loaded in {time.perf_counter() - t0:.1f}s | {model.parameter_summary()}")
    trainable = model.trainable_parameters()
    if not trainable:
        raise RuntimeError("No trainable V3 parameters.")
    from bitsandbytes.optim import PagedAdamW8bit

    monitor_params = [
        p for n, p in model.named_parameters() if p.requires_grad and n.startswith("drift_monitor")
    ]
    other_params = [
        p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("drift_monitor")
    ]
    optimizer = PagedAdamW8bit(
        [
            {"params": other_params, "lr": args.lr, "base_lr": args.lr},
            {"params": monitor_params, "lr": args.monitor_lr, "base_lr": args.monitor_lr},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    optimizer_name = "paged_adamw_8bit (PagedAdamW8bit)"
    print(
        f"[optim] {optimizer_name} | trainable_params={sum(p.numel() for p in trainable):,} "
        f"| lr={args.lr:.1e} monitor_lr={args.monitor_lr:.1e}"
    )

    steps_per_epoch = math.ceil(len(train_units) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    pos_weight = 4.103364554943289  # V2 training positive-rate balance, retained for comparability

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(args.warmup_steps, 1))
        prog = min(1.0, float(step - args.warmup_steps) / float(max(total_steps - args.warmup_steps, 1)))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    train_log = RESULTS_DIR / f"training_log{suffix}.csv"
    val_log = RESULTS_DIR / f"validation_log{suffix}.csv"
    train_cols = [
        "epoch", "global_step", "epoch_unit", "loss", "loss_a", "loss_b", "causal_bce",
        "dynamics_smooth_l1", "zero_drift", "monitor", "cascading_consistency",
        "cascading_consistency_causal", "cascading_consistency_bg", "lr", "monitor_lr", "grad_norm",
        "peak_allocated_gb", "peak_reserved_gb", "elapsed_s",
    ]
    with open(train_log, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(train_cols)
    with open(val_log, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["epoch", "global_step", "val_loss", "val_loss_a", "val_loss_b", "val_causal_bce",
             "val_dynamics_smooth_l1", "val_zero_drift", "val_monitor", "val_consistency",
             "val_consistency_causal", "val_consistency_bg", "val_n", "elapsed_s", "peak_reserved_gb"]
        )

    # Keep only V3 best/last directories; V2 checkpoints live in a different directory.
    for child in CHECKPOINT_V3_DIR.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-") and child.name not in KEEP_V3:
            shutil.rmtree(child)
            print(f"[checkpoints_v3] pruned {child.name}")

    rng = np.random.default_rng(20261228)
    best_val = float("inf")
    best_epoch = 0
    global_step = 0
    epoch_history = []
    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        model.train()
        set_gc(model, True)
        optimizer.zero_grad(set_to_none=True)
        order = [train_units[int(i)] for i in rng.permutation(len(train_units))]
        epoch_t0 = time.perf_counter()
        ep = {k: 0.0 for k in (
            "loss", "loss_a", "loss_b", "causal_bce", "dynamics", "zero", "monitor", "cc", "cc_c", "cc_bg"
        )}
        ep_steps = 0
        epoch_unit = 0
        for start in range(0, len(order), args.grad_accum):
            group = order[start : start + args.grad_accum]
            step_acc = {k: 0.0 for k in ep}
            for split, T, b, s in group:
                payload, meta = sources[T]["train"]
                # --- student step s (ground-truth input, target state s+1)
                sa = to_device(build_step_tensors(payload, meta, b, s), device)
                out_a = model(
                    sa["orig"], sa["edit_mask"], sa["time_ids"], sa["role_ids"],
                    sa["object_ids"], sa["instruction_ids"],
                )
                loss_a = model.compute_loss(
                    out_a, sa["orig"], sa["causal_target"], sa["edit_mask"],
                    target_latents=sa["target"], dynamics_mask=sa["causal_target"],
                    pos_weight=pos_weight, zero_drift_weight=args.zero_drift_weight,
                )
                mon_a = model.monitor_loss(
                    out_a, sa["causal_target"], pos_weight=float(model.v3_settings["monitor_pos_weight"])
                )
                total_a = loss_a["loss"] + args.monitor_loss_weight * mon_a
                if not torch.isfinite(total_a):
                    raise RuntimeError(f"Non-finite step-A loss epoch={epoch} unit={b}/{s}")
                zhat = reordered_to_natural(
                    out_a["pred_latents"], sa["order"].to(device), sa["seq_len"]
                ).detach()
                (total_a / float(len(group))).backward()
                # --- detached full-recompute teacher for the next transition
                sb_true_cpu = build_step_tensors(payload, meta, b, s + 1)
                teacher_out = teacher_step(model, to_device(sb_true_cpu, device))
                # --- student step s+1 from its own previous output
                sb = to_device(build_step_tensors(payload, meta, b, s + 1, z_in_override=zhat[0]), device)
                model.train()
                set_gc(model, True)
                out_b = model(
                    sb["orig"], sb["edit_mask"], sb["time_ids"], sb["role_ids"],
                    sb["object_ids"], sb["instruction_ids"],
                )
                loss_b = model.compute_loss(
                    out_b, sb["orig"], sb["causal_target"], sb["edit_mask"],
                    target_latents=sb["target"], dynamics_mask=sb["causal_target"],
                    pos_weight=pos_weight, zero_drift_weight=args.zero_drift_weight,
                )
                mon_b = model.monitor_loss(
                    out_b, sb["causal_target"], pos_weight=float(model.v3_settings["monitor_pos_weight"])
                )
                cc, cc_c, cc_bg = consistency_loss(
                    out_b, teacher_out, sb, payload, s + 1, args.consistency_bg_weight
                )
                total_b = (
                    loss_b["loss"] + args.monitor_loss_weight * mon_b
                    + args.consistency_weight * cc
                )
                if not torch.isfinite(total_b):
                    raise RuntimeError(f"Non-finite step-B loss epoch={epoch} unit={b}/{s}")
                (total_b / float(len(group))).backward()
                unit_loss = float((total_a + total_b).detach().item())
                vals = {
                    "loss": unit_loss,
                    "loss_a": float(loss_a["loss"].detach().item()),
                    "loss_b": float(loss_b["loss"].detach().item()),
                    "causal_bce": float(loss_a["causal_bce"].item() + loss_b["causal_bce"].item()),
                    "dynamics": float(loss_a["dynamics_smooth_l1"].item() + loss_b["dynamics_smooth_l1"].item()),
                    "zero": float(loss_a["zero_drift"].item() + loss_b["zero_drift"].item()),
                    "monitor": float((mon_a + mon_b).detach().item()),
                    "cc": float(cc.detach().item()),
                    "cc_c": float(cc_c.item()),
                    "cc_bg": float(cc_bg.item()),
                }
                for k in step_acc:
                    step_acc[k] += vals[k]
                for k in ep:
                    ep[k] += vals[k]
                epoch_unit += 1
                del sa, sb, sb_true_cpu, out_a, out_b, teacher_out, loss_a, loss_b, mon_a, mon_b, total_a, total_b, cc, zhat
                if epoch_unit % 20 == 0:
                    print(
                        f"[epoch {epoch}] unit {epoch_unit}/{len(order)} loss={vals['loss']:.4f} "
                        f"cc={vals['cc']:.5f} mon={vals['monitor']:.4f} peak_res="
                        f"{torch.cuda.max_memory_reserved()/1024**3:.2f}GiB",
                        flush=True,
                    )
            set_gc(model, False)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad norm epoch={epoch} step={global_step}")
            lr_now = args.lr * lr_at(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = float(pg.get("base_lr", args.lr)) * lr_at(global_step)
            monitor_lr_now = args.monitor_lr * lr_at(global_step)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            set_gc(model, True)
            global_step += 1
            ep_steps += 1
            n_group = len(group)
            avg = {k: v / max(n_group, 1) for k, v in step_acc.items()}
            peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
            peak_res = torch.cuda.max_memory_reserved() / 1024**3
            if peak_res >= 11.0:
                raise RuntimeError(f"VRAM redline exceeded: peak_reserved={peak_res:.2f} GiB")
            elapsed = time.perf_counter() - t_start
            with open(train_log, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    epoch, global_step, epoch_unit, f"{avg['loss']:.6f}", f"{avg['loss_a']:.6f}",
                    f"{avg['loss_b']:.6f}", f"{avg['causal_bce']:.6f}", f"{avg['dynamics']:.6f}",
                    f"{avg['zero']:.6f}", f"{avg['monitor']:.6f}", f"{avg['cc']:.6f}",
                    f"{avg['cc_c']:.6f}", f"{avg['cc_bg']:.6f}", f"{lr_now:.8f}",
                    f"{monitor_lr_now:.8f}", f"{float(grad_norm):.4f}",
                    f"{peak_alloc:.4f}", f"{peak_res:.4f}", f"{elapsed:.2f}",
                ])
            if global_step == 1 or global_step % args.log_every == 0:
                print(
                    f"[epoch {epoch}/{args.epochs}] step {global_step}/{total_steps} units={n_group} "
                    f"loss={avg['loss']:.4f} bce={avg['causal_bce']:.4f} dyn={avg['dynamics']:.4f} "
                    f"zero={avg['zero']:.4f} mon={avg['monitor']:.4f} cc={avg['cc']:.5f} "
                    f"lr={lr_now:.2e} grad={float(grad_norm):.3f} peak_res={peak_res:.2f}GiB",
                    flush=True,
                )
            del step_acc

        set_gc(model, False)
        t_val = time.perf_counter()
        v = validate_v3(model, sources, val_units, device, args, pos_weight)
        val_seconds = time.perf_counter() - t_val
        peak_res = torch.cuda.max_memory_reserved() / 1024**3
        elapsed = time.perf_counter() - t_start
        with open(val_log, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, global_step, f"{v['val_loss']:.6f}", f"{v['val_loss_a']:.6f}",
                f"{v['val_loss_b']:.6f}", f"{v['val_causal_bce']:.6f}",
                f"{v['val_dynamics']:.6f}", f"{v['val_zero_drift']:.6f}",
                f"{v['val_monitor']:.6f}", f"{v['val_consistency']:.6f}",
                f"{v['val_consistency_causal']:.6f}", f"{v['val_consistency_bg']:.6f}",
                v["val_n"], f"{elapsed:.2f}", f"{peak_res:.4f}",
            ])
        improved = v["val_loss"] < best_val
        if improved:
            best_val = v["val_loss"]
            best_epoch = epoch
        meta = {
            "epoch": epoch,
            "global_step": global_step,
            "val": v,
            "best_val": best_val,
            "best_epoch": best_epoch,
            "is_best": bool(improved),
            "optimizer": optimizer_name,
            "train_lengths": args.train_lengths,
            "consistency_weight": args.consistency_weight,
            "monitor_loss_weight": args.monitor_loss_weight,
            "zero_drift_weight": args.zero_drift_weight,
        }
        if not args.no_save:
            model.save_checkpoint_v3(CHECKPOINT_V3_DIR / "checkpoint-last_v3", metadata={**meta, "kind": "last"})
            if improved:
                model.save_checkpoint_v3(CHECKPOINT_V3_DIR / "checkpoint-best_v3", metadata={**meta, "kind": "best"})
        peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
        ep_units = max(epoch_unit, 1)
        rec = {
            "epoch": epoch,
            "train_loss": ep["loss"] / ep_units,
            "train_loss_a": ep["loss_a"] / ep_units,
            "train_loss_b": ep["loss_b"] / ep_units,
            "train_causal_bce": ep["causal_bce"] / ep_units,
            "train_dynamics": ep["dynamics"] / ep_units,
            "train_zero_drift": ep["zero"] / ep_units,
            "train_monitor": ep["monitor"] / ep_units,
            "train_consistency": ep["cc"] / ep_units,
            "train_consistency_causal": ep["cc_c"] / ep_units,
            "train_consistency_bg": ep["cc_bg"] / ep_units,
            "val": v,
            "is_best": bool(improved),
            "epoch_seconds": time.perf_counter() - epoch_t0 - val_seconds,
            "validation_seconds": val_seconds,
            "peak_allocated_gb": peak_alloc,
            "peak_reserved_gb": peak_res,
            "global_step": global_step,
        }
        epoch_history.append(rec)
        print(
            f"[epoch {epoch}] train_loss={rec['train_loss']:.4f} cc={rec['train_consistency']:.5f} "
            f"val_loss={v['val_loss']:.4f} best={best_val:.4f}@{best_epoch} "
            f"peak_alloc={peak_alloc:.2f} peak_res={peak_res:.2f}GiB",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    ckpts = sorted([p.name for p in CHECKPOINT_V3_DIR.iterdir() if p.is_dir()])
    if not args.no_save and (len(ckpts) > 2 or any(n not in KEEP_V3 for n in ckpts)):
        raise RuntimeError(f"Unexpected V3 checkpoint directories: {ckpts}")
    final_peak = cuda_memory_report()
    summary = {
        "status": "ok",
        "version": "v3.0-phase1",
        "v2_checkpoint_read_only": str(v2_ckpt),
        "checkpoint_v3_dir": str(CHECKPOINT_V3_DIR),
        "checkpoint_dirs": ckpts,
        "train_lengths": args.train_lengths,
        "train_units": len(train_units),
        "val_units": len(val_units),
        "epochs": args.epochs,
        "epochs_completed": len(epoch_history),
        "grad_accum": args.grad_accum,
        "batch_size": 1,
        "optimizer": optimizer_name,
        "lr": args.lr,
        "monitor_lr": args.monitor_lr,
        "zero_drift_weight": args.zero_drift_weight,
        "monitor_loss_weight": args.monitor_loss_weight,
        "consistency_weight": args.consistency_weight,
        "consistency_bg_weight": args.consistency_bg_weight,
        "pos_weight_router": pos_weight,
        "global_step": global_step,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "total_seconds": time.perf_counter() - t_start,
        "epoch_history": epoch_history,
        "peak_memory": final_peak,
        "config": config.to_dict(),
        "v3_settings": model.v3_settings,
        "parameter_summary": model.parameter_summary(),
        "training_log": str(train_log),
        "validation_log": str(val_log),
        "disk": project_disk_report(),
        "environment": env,
    }
    summary_path = RESULTS_DIR / f"stage3_training{suffix}.json"
    write_json(summary_path, summary)
    print("\n" + "=" * 80)
    print("STAGE 3 V3 PHASE-1 COMPLETE")
    print(f"Peak CUDA reserved={final_peak['peak_reserved_gb']:.3f} GiB (<11 GiB) allocated={final_peak['peak_allocated_gb']:.3f} GiB")
    print(f"Checkpoints: {ckpts}")
    print(f"Summary: {summary_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
