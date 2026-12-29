"""Phase-2 dual-gate selector calibration on the isolated development split.

This script never reads the locked Seq=1024/2048 test set.  It uses only the
Phase-2 development seeds generated from the V2 training pool.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import CHECKPOINT_DIR, QWEN_DIR, RESULTS_DIR, configure_environment, write_json  # noqa: E402

configure_environment()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cascading_data_v3_p2 import build_step_tensors, load_cascade_meta, load_cascade_payload  # noqa: E402
from model_cascading_v3_p2 import CascadingJEPAV3P2  # noqa: E402
from model_inc_jepa import IncJEPAConfig, cuda_memory_report, set_cuda_memory_limit  # noqa: E402


def collect_dev(version: str, lengths):
    set_cuda_memory_limit(10.9)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    config = IncJEPAConfig.load(CHECKPOINT_DIR / "checkpoint-best" / "config.json")
    config.llm_path = str(QWEN_DIR)
    config.gradient_checkpointing = False
    model = CascadingJEPAV3P2(config)
    model.load_checkpoint(CHECKPOINT_DIR / "checkpoint-best")
    if version == "phase1":
        model.load_checkpoint_v3(PROJECT_ROOT / "checkpoints_v3" / "checkpoint-best_v3")
    elif version == "phase2":
        model.load_checkpoint_v3_p2(PROJECT_ROOT / "checkpoints_v3_p2" / "checkpoint-best_v3_p2")
    model.eval()
    rows = []
    with torch.inference_mode():
        for T in lengths:
            payload = load_cascade_payload("dev", T)
            meta = load_cascade_meta("dev", T)
            n = int(payload["n_base"])
            for b in range(n):
                for s in range(8):
                    sample = build_step_tensors(payload, meta, b, s)
                    bd = {
                        k: sample[k].to(device)
                        for k in ("orig", "edit_mask", "time_ids", "role_ids", "object_ids", "instruction_ids")
                    }
                    out = model(
                        bd["orig"], bd["edit_mask"], bd["time_ids"], bd["role_ids"],
                        bd["object_ids"], bd["instruction_ids"],
                    )
                    features, gate, rms, energy = model.drift_features(
                        out["causal_logits"].reshape(-1), out["delta_latents"][0]
                    )
                    is_q = sample["edit_mask"].reshape(-1).bool()
                    causal = sample["causal_target"].reshape(-1).bool() & (~is_q)
                    rows.append(
                        {
                            "T": T,
                            "N": int(payload["seq_len"]),
                            "gate": gate.cpu().numpy().astype(np.float32),
                            "rms": rms.cpu().numpy().astype(np.float32),
                            "causal": causal.numpy().astype(bool),
                        }
                    )
    return rows


def evaluate(rows, gate_th, rms_th, frac, rank):
    stats = {"selected": 0, "tp": 0, "causal": 0, "zero_steps": 0, "steps": 0}
    by_t = {}
    for r in rows:
        T = int(r["T"])
        d = by_t.setdefault(T, {"selected": 0, "tp": 0, "causal": 0, "zero_steps": 0, "steps": 0})
        eligible = (r["gate"] > gate_th) & (r["rms"] > rms_th)
        cand = np.flatnonzero(eligible)
        budget = int(r["N"] * frac)
        if cand.size > 0 and budget > 0:
            g = r["gate"][cand]
            h = r["rms"][cand]
            if rank == "residual_rms":
                score = h
            elif rank == "gate_times_rms":
                score = g * h
            elif rank == "gate_squared_times_rms":
                score = g * g * h
            elif rank == "gate_over_rms":
                score = g / (h + 1e-6)
            elif rank == "gate_squared_over_rms":
                score = (g * g) / (h + 1e-6)
            else:
                score = g
            order = np.argsort(-score, kind="stable")[:budget]
            sel = cand[order]
        else:
            sel = np.empty(0, dtype=np.int64)
        tp = int(r["causal"][sel].sum())
        total_c = int(r["causal"].sum())
        for ow in (stats, d):
            ow["selected"] += int(sel.size)
            ow["tp"] += tp
            ow["causal"] += total_c
            ow["steps"] += 1
            if sel.size == 0:
                ow["zero_steps"] += 1
    def finish(ow):
        return {
            "selected_tokens": ow["selected"],
            "true_causal_tokens": ow["causal"],
            "selected_mean_per_step": ow["selected"] / max(ow["steps"], 1),
            "precision": ow["tp"] / max(ow["selected"], 1),
            "recall": ow["tp"] / max(ow["causal"], 1),
            "zero_selection_step_fraction": ow["zero_steps"] / max(ow["steps"], 1),
        }
    out = finish(stats)
    out["by_T"] = {str(T): finish(v) for T, v in by_t.items()}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=["v2", "phase1", "phase2"], default="phase1")
    p.add_argument("--lengths", nargs="+", type=int, default=[32, 64])
    p.add_argument("--output", type=str, default="refresh_scan_v3_p2.json")
    p.add_argument("--gate-threshold", type=float, default=0.65)
    p.add_argument("--delta-threshold", type=float, default=0.008)
    args = p.parse_args()
    rows = collect_dev(args.version, args.lengths)
    gate_grid = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    rms_grid = [0.006, 0.008, 0.010, 0.012, 0.016, 0.020]
    frac_grid = [0.03125]
    ranks = [
        "gate_probability",
        "residual_rms",
        "gate_times_rms",
        "gate_squared_times_rms",
        "gate_over_rms",
        "gate_squared_over_rms",
    ]
    grid = []
    best = None
    best_strict_floor = None
    for gt in gate_grid:
        for rt in rms_grid:
            for frac in frac_grid:
                for rank in ranks:
                    m = evaluate(rows, gt, rt, frac, rank)
                    rec = {
                        "gate_threshold": gt,
                        "delta_rms_threshold": rt,
                        "refresh_budget_fraction": frac,
                        "rank": rank,
                        **m,
                    }
                    grid.append(rec)
                    if rec["precision"] > 0.80 and (best is None or rec["recall"] > best["recall"]):
                        best = rec
                    if (
                        rec["precision"] > 0.80
                        and rec["gate_threshold"] >= 0.65
                        and rec["delta_rms_threshold"] >= 0.008
                        and (best_strict_floor is None or rec["recall"] > best_strict_floor["recall"])
                    ):
                        best_strict_floor = rec
    fixed = {}
    for rank in ranks:
        fixed[rank] = evaluate(rows, args.gate_threshold, args.delta_threshold, 0.03125, rank)
    result = {
        "status": "ok",
        "version": "v3.0-phase2",
        "weights_evaluated": args.version,
        "data": "Phase-2 development split only (V2 training seeds); locked test never read",
        "lengths": args.lengths,
        "n_dev_steps": len(rows),
        "fixed_rule": {
            "gate_threshold": args.gate_threshold,
            "delta_rms_threshold": args.delta_threshold,
            "refresh_budget_fraction": 0.03125,
            "by_rank": fixed,
        },
        "grid": grid,
        "best_precision_over_0.80": best,
        "best_precision_over_0.80_with_floor_g0.65_r0.008": best_strict_floor,
        "peak_memory": cuda_memory_report(),
    }
    out = RESULTS_DIR / args.output
    write_json(out, result)
    print(f"[scan] dev_steps={len(rows)} weights={args.version}")
    for rank, m in fixed.items():
        print(
            f"  fixed rule rank={rank}: precision={m['precision']:.4f} recall={m['recall']:.4f} "
            f"selected/step={m['selected_mean_per_step']:.2f} zero_frac={m['zero_selection_step_fraction']:.3f}"
        )
        for T, mt in m["by_T"].items():
            print(
                f"    T={T}: precision={mt['precision']:.4f} recall={mt['recall']:.4f} "
                f"selected/step={mt['selected_mean_per_step']:.2f} zero_frac={mt['zero_selection_step_fraction']:.3f}"
            )
    print(f"best precision>0.80: {best}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
