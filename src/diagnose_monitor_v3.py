"""Diagnostics for the V3 causal-drift monitor on held-out cascade steps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import CHECKPOINT_DIR, QWEN_DIR, RESULTS_DIR, configure_environment, write_json  # noqa: E402

configure_environment()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cascading_data_v3 import build_step_tensors, load_cascade_meta, load_cascade_payload  # noqa: E402
from model_cascading_v3 import CascadingJEPAV3  # noqa: E402
from model_inc_jepa import IncJEPAConfig, cuda_memory_report, set_cuda_memory_limit  # noqa: E402


CHECKPOINT_V3_DIR = PROJECT_ROOT / "checkpoints_v3"


def qs(x):
    if not x:
        return {"n": 0}
    a = np.asarray(x, dtype=np.float64)
    return {
        "n": len(x),
        "mean": float(a.mean()),
        "p10": float(np.percentile(a, 10)),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "max": float(a.max()),
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=["v2", "v3"], default="v3")
    p.add_argument("--length", type=int, default=32)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--steps", nargs="+", type=int, default=[0, 3, 7])
    p.add_argument("--refresh-budget-fraction", type=float, default=0.125)
    args = p.parse_args()
    set_cuda_memory_limit(10.9)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    config = IncJEPAConfig.load(CHECKPOINT_DIR / "checkpoint-best" / "config.json")
    config.llm_path = str(QWEN_DIR)
    config.gradient_checkpointing = False
    model = CascadingJEPAV3(config)
    model.load_checkpoint(CHECKPOINT_DIR / "checkpoint-best")
    if args.version == "v3":
        model.load_checkpoint_v3(CHECKPOINT_V3_DIR / "checkpoint-best_v3")
    model.eval()
    payload = load_cascade_payload("eval", args.length)
    meta = load_cascade_meta("eval", args.length)
    n_base = min(args.samples, int(payload["n_base"]))
    N = int(payload["seq_len"])
    budget = int(N * args.refresh_budget_fraction)
    per_kind = {}
    pooled_gate_c, pooled_gate_b, pooled_rms_c, pooled_rms_b = [], [], [], []
    pooled_prob_c, pooled_prob_b = [], []
    for b in range(n_base):
        for s in args.steps:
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
            prob = torch.sigmoid(model.drift_monitor(features))
            causal = sample["causal_target"].reshape(-1).to(device)
            is_q = sample["edit_mask"].reshape(-1).to(device)
            future_causal = causal & (~is_q)
            eligible = (~is_q) & (gate >= 0.05) & (rms >= 0.002)
            mask_c = future_causal & eligible
            mask_b = (~causal) & eligible
            pooled_gate_c.extend(gate[mask_c].cpu().tolist())
            pooled_gate_b.extend(gate[mask_b].cpu().tolist())
            pooled_rms_c.extend(rms[mask_c].cpu().tolist())
            pooled_rms_b.extend(rms[mask_b].cpu().tolist())
            pooled_prob_c.extend(prob[mask_c].cpu().tolist())
            pooled_prob_b.extend(prob[mask_b].cpu().tolist())
            cand = (~is_q).nonzero(as_tuple=False).squeeze(-1)
            for th in (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
                valid = cand[eligible[cand] & (prob[cand] >= th)]
                if budget > 0 and valid.numel() > budget:
                    top = torch.argsort(prob[valid], descending=True)[:budget]
                    valid = valid[top]
                n_sel = int(valid.numel())
                tp = int(future_causal[valid].sum().item())
                total_c = int(future_causal.sum().item())
                key = f"threshold_{th:.2f}"
                d = per_kind.setdefault(
                    key,
                    {"n_selected": [], "precision": [], "recall": [], "true_causal": []},
                )
                d["n_selected"].append(n_sel)
                d["precision"].append(tp / max(n_sel, 1))
                d["recall"].append(tp / max(total_c, 1))
                d["true_causal"].append(total_c)
            del out, features, gate, rms, prob
    summary = {
        "status": "ok",
        "version": "v3.0",
        "checkpoint_version": args.version,
        "T": args.length,
        "seq_len": N,
        "samples": n_base,
        "steps": args.steps,
        "budget_tokens": budget,
        "eligible_causal_gate": qs(pooled_gate_c),
        "eligible_background_gate": qs(pooled_gate_b),
        "eligible_causal_residual_rms": qs(pooled_rms_c),
        "eligible_background_residual_rms": qs(pooled_rms_b),
        "eligible_causal_monitor_prob": qs(pooled_prob_c),
        "eligible_background_monitor_prob": qs(pooled_prob_b),
        "selection_by_threshold": {
            k: {
                "n_selected_mean": float(np.mean(v["n_selected"])),
                "precision_mean": float(np.mean(v["precision"])),
                "recall_mean": float(np.mean(v["recall"])),
                "true_causal_mean": float(np.mean(v["true_causal"])),
            }
            for k, v in per_kind.items()
        },
        "peak_memory": cuda_memory_report(),
    }
    out_path = RESULTS_DIR / "monitor_diagnostic_v3.json"
    write_json(out_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
