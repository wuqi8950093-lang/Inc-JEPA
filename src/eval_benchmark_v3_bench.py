"""Locked-test benchmark for external Residual Reuse and Toonflow local lock.

Runs on the exact Phase-1 locked test set (Seq=1024 32 states, Seq=2048 16
states).  Adds objective physical-region metrics based only on true latent
squared-L2 offsets and evaluates six methods:
oracle, naive V2 cache reuse, external Residual Reuse, V3 Phase-1,
V3 Phase-2 event-triggered sparse refresh, and Toonflow user-guided lock.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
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

from baseline_residual_reuse_v3_bench import (  # noqa: E402
    action_prediction_natural,
    rollout_residual_reuse,
)
from cascading_data_v3 import load_cascade_meta, load_cascade_payload  # noqa: E402
from eval_cascading_v3 import (  # noqa: E402
    cuda_timed,
    make_step_context,
    metric_one,
    oracle_step,
    wall_timed,
)
from model_cascading_v3_p2 import CascadingJEPAV3P2  # noqa: E402
from model_inc_jepa import IncJEPAConfig, cuda_memory_report, set_cuda_memory_limit  # noqa: E402
from objective_physical_causal_v3_bench import (  # noqa: E402
    build_objective_thresholds,
    growth_slopes,
    objective_metrics_one,
)
from toonflow_interactive_lock_v3_bench import rollout_toonflow_lock  # noqa: E402


P1_CKPT = PROJECT_ROOT / "checkpoints_v3" / "checkpoint-best_v3"
P2_CKPT = PROJECT_ROOT / "checkpoints_v3_p2" / "checkpoint-best_v3_p2"
ALL_METHODS = [
    "oracle",
    "naive",
    "residual_reuse",
    "v3_phase1",
    "v3_phase2",
    "toonflow_lock",
]
DEFAULT_METHODS = list(ALL_METHODS)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", nargs="+", type=int, default=[32, 64])
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--result-prefix", type=str, default="stage_eval_benchmark_v3_bench")
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    return p.parse_args()


def append_record(
    records: List[Dict[str, Any]],
    method: str,
    payload: Dict[str, Any],
    meta: Dict[str, Any],
    base_index: int,
    K: int,
    z_state: torch.Tensor,
    contexts: List[Dict[str, Any]],
    instruction: int,
    thresholds_seq: Dict[str, Any],
    flat: Dict[str, Any],
    device: torch.device,
    locked_mask: torch.Tensor | None = None,
):
    sc = contexts[K - 1]
    std = metric_one(z_state, payload, meta, base_index, K)
    obj = objective_metrics_one(z_state, payload, base_index, K, thresholds_seq)
    mode = "collision" if int(instruction) == 1 else "isolated"
    rec = {
        "seq_len": int(payload["T"]) * 32,
        "T": int(payload["T"]),
        "K": int(K),
        "method": method,
        "base_index": int(base_index),
        "mode": mode,
        "instruction": int(instruction),
        **std,
        **obj,
        **flat,
        "query_tokens": int(sc["qnat"].numel()),
    }
    if method == "toonflow_lock" and locked_mask is not None:
        z0 = F.normalize(payload["latent"][base_index, 0].float().to(device), dim=-1, eps=1e-6)
        T = int(payload["T"])
        time_nat = torch.arange(T, device=device).repeat_interleave(32)
        fut = time_nat > int(payload["schedule_frames"][0].item())
        mask = locked_mask.bool() & fut
        cnt = int(mask.sum().item())
        rec["toonflow_locked_tokens"] = cnt
        if cnt > 0:
            p = z_state[0].float()[mask]
            t = z0[mask]
            rec["toonflow_locked_MSE"] = float(((p - t) ** 2).mean().item())
            rec["toonflow_locked_cosine"] = float(F.cosine_similarity(p, t, dim=-1).mean().item())
        else:
            rec["toonflow_locked_MSE"] = float("nan")
            rec["toonflow_locked_cosine"] = float("nan")
    else:
        rec["toonflow_locked_tokens"] = 0
        rec["toonflow_locked_MSE"] = None
        rec["toonflow_locked_cosine"] = None
    records.append(rec)


@torch.inference_mode()
def rollout_cached(
    model,
    payload,
    meta,
    base_index,
    contexts,
    device,
    selector_kind: str,
):
    N = int(payload["seq_len"])
    z_init = payload["latent"][base_index, 0].float().to(device).unsqueeze(0)
    sc0 = contexts[0]
    init_ms, bank = cuda_timed(
        lambda: model.build_initial_bank(
            z_init, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"], sc0["inst_nat"], sc0["qnat"]
        )
    )
    z_cur = z_init
    refresh_next = None
    step_times, select_times, refresh_counts, active_counts = [], [], [], []
    for s in range(8):
        sc = contexts[s]
        holder = {}

        def fn():
            out = model.forward_step_bank(
                z_cur, bank, sc["time_nat"], sc["role_nat"], sc["obj_nat"],
                sc["inst_nat"], sc["qnat"], refresh_idx=refresh_next,
            )
            holder["out"] = out
            return out

        ms, _ = cuda_timed(fn)
        out = holder["out"]
        z_cur = out["pred_latents_natural"]
        step_times.append(float(ms))
        refresh_counts.append(int(out["num_refreshed"]))
        active_counts.append(int(out["num_active"]))
        if selector_kind != "naive" and s < 7:
            if selector_kind == "p1":
                frac = float(model.v3_settings["refresh_budget_fraction"])
                budget = int(N * frac)
                if int(model.v3_settings.get("refresh_max_tokens", 0)) > 0:
                    budget = min(budget, int(model.v3_settings["refresh_max_tokens"]))
                sel_ms, sel = wall_timed(
                    lambda: model.select_refresh_tokens(
                        bank.cached_logits, bank.cached_delta, bank.present, sc["q_mask"],
                        budget_tokens=budget,
                        threshold=float(model.v3_settings["refresh_threshold"]),
                        min_gate=float(model.v3_settings["refresh_min_gate"]),
                        min_delta_rms=float(model.v3_settings["refresh_min_delta_rms"]),
                    )
                )
            else:
                frac = float(model.v3_p2_settings["refresh_budget_fraction"])
                budget = int(N * frac)
                if int(model.v3_p2_settings.get("refresh_max_tokens", 0)) > 0:
                    budget = min(budget, int(model.v3_p2_settings["refresh_max_tokens"]))
                sel_ms, sel = wall_timed(
                    lambda: model.select_refresh_tokens_p2(
                        bank.cached_logits, bank.cached_delta, bank.present, sc["q_mask"],
                        budget_tokens=budget,
                        gate_threshold=float(model.v3_p2_settings["gate_threshold"]),
                        delta_rms_threshold=float(model.v3_p2_settings["delta_rms_threshold"]),
                    )
                )
            select_times.append(float(sel_ms))
            refresh_next = sel
        else:
            select_times.append(0.0)
            refresh_next = None
        K = s + 1
        warm = sum(step_times) + sum(select_times[:s])
        flat = {
            "init_ms": float(init_ms),
            "warm_ms": float(warm),
            "cold_ms": float(init_ms + warm),
            "step_ms": float(ms),
            "refresh_tokens": int(sum(refresh_counts)),
            "refresh_tokens_per_step": float(sum(refresh_counts) / K),
            "active_tokens_per_step": float(sum(active_counts) / K),
        }
        yield {
            "K": K,
            "z_state": z_cur,
            "instruction": int(sc["instruction"]),
            "flat": flat,
            "bank": bank,
            "context": sc,
        }


def aggregate_bench(records, seq_len, method, mode):
    out = []
    metric_prefixes = [
        "query", "future_causal", "future_background",
        "obj_changed", "obj_static", "obj_all",
    ]
    for K in range(1, 9):
        rs = [
            r for r in records
            if int(r["seq_len"]) == seq_len and r["method"] == method
            and int(r["K"]) == K and (mode == "all" or r["mode"] == mode)
        ]
        if not rs:
            continue
        agg: Dict[str, Any] = {
            "seq_len": seq_len, "K": K, "method": method, "mode": mode, "samples": len(rs),
        }
        for prefix in metric_prefixes:
            tk = f"{prefix}_tokens"
            nz = [r for r in rs if int(r.get(tk, 0) or 0) > 0]
            n = sum(int(r[tk]) for r in nz)
            agg[f"{prefix}_tokens_mean"] = float(np.mean([r[tk] for r in rs]))
            if n > 0:
                agg[f"{prefix}_cosine"] = sum(
                    float(r[f"{prefix}_cosine"]) * int(r[tk]) for r in nz
                ) / n
                agg[f"{prefix}_MSE"] = sum(
                    float(r[f"{prefix}_MSE"]) * int(r[tk]) for r in nz
                ) / n
            else:
                agg[f"{prefix}_cosine"] = float("nan")
                agg[f"{prefix}_MSE"] = float("nan")
        # explicit Toonflow locked-background drift
        locked_rows = [r for r in rs if int(r.get("toonflow_locked_tokens", 0) or 0) > 0]
        if locked_rows:
            n = sum(int(r["toonflow_locked_tokens"]) for r in locked_rows)
            agg["toonflow_locked_tokens_mean"] = float(
                np.mean([r["toonflow_locked_tokens"] for r in rs])
            )
            agg["toonflow_locked_MSE"] = sum(
                float(r["toonflow_locked_MSE"]) * int(r["toonflow_locked_tokens"])
                for r in locked_rows
            ) / n
            agg["toonflow_locked_cosine"] = sum(
                float(r["toonflow_locked_cosine"]) * int(r["toonflow_locked_tokens"])
                for r in locked_rows
            ) / n
        else:
            agg["toonflow_locked_tokens_mean"] = 0.0
            agg["toonflow_locked_MSE"] = None
            agg["toonflow_locked_cosine"] = None
        agg["latency_init_ms"] = float(np.mean([r["init_ms"] for r in rs]))
        agg["latency_warm_ms"] = float(np.mean([r["warm_ms"] for r in rs]))
        agg["latency_cold_ms"] = float(np.mean([r["cold_ms"] for r in rs]))
        agg["latency_warm_median_ms"] = float(np.median([r["warm_ms"] for r in rs]))
        agg["latency_warm_p95_ms"] = float(np.percentile([r["warm_ms"] for r in rs], 95))
        agg["latency_cold_median_ms"] = float(np.median([r["cold_ms"] for r in rs]))
        agg["latency_cold_p95_ms"] = float(np.percentile([r["cold_ms"] for r in rs], 95))
        agg["refresh_tokens_mean"] = float(np.mean([r["refresh_tokens"] for r in rs]))
        agg["refresh_tokens_per_step"] = float(np.mean([r["refresh_tokens_per_step"] for r in rs]))
        agg["active_tokens_per_step"] = float(np.mean([r["active_tokens_per_step"] for r in rs]))
        agg["query_tokens_per_step"] = float(np.mean([r["query_tokens"] for r in rs]))
        out.append(agg)
    # Speedups vs the same-mode oracle at the same Seq/K
    for agg in out:
        K = agg["K"]
        orows = [
            r for r in records
            if int(r["seq_len"]) == seq_len and int(r["K"]) == K and r["method"] == "oracle"
            and (mode == "all" or r["mode"] == mode)
        ]
        if orows:
            oc = float(np.mean([r["cold_ms"] for r in orows]))
            agg["speedup_cold_vs_oracle"] = oc / max(agg["latency_cold_ms"], 1e-9)
            agg["speedup_warm_vs_oracle"] = oc / max(agg["latency_warm_ms"], 1e-9)
        else:
            agg["speedup_cold_vs_oracle"] = float("nan")
            agg["speedup_warm_vs_oracle"] = float("nan")
    return out


def make_records_for_cached(model, method, payload, meta, b, n, device, thresholds, selector_kind):
    contexts = [make_step_context(payload, meta, b, s, device) for s in range(8)]
    records = []
    for row in rollout_cached(model, payload, meta, b, contexts, device, selector_kind):
        K = row["K"]
        flat = dict(row["flat"])
        append_record(
            records, method, payload, meta, b, K, row["z_state"], contexts,
            row["instruction"], thresholds, flat, device,
        )
    return records


@torch.inference_mode()
def make_records_for_oracle(model, payload, meta, b, contexts, device, thresholds):
    records = []
    z_cur = payload["latent"][b, 0].float().to(device).unsqueeze(0)
    times = []
    for s in range(8):
        ms, z_next = cuda_timed(lambda: oracle_step(model, z_cur, contexts[s]))
        times.append(ms)
        z_cur = z_next
        K = s + 1
        flat = {
            "init_ms": 0.0, "warm_ms": float(sum(times)), "cold_ms": float(sum(times)),
            "step_ms": float(ms), "refresh_tokens": 0, "refresh_tokens_per_step": 0.0,
            "active_tokens_per_step": 0.0,
        }
        append_record(
            records, "oracle", payload, meta, b, K, z_cur, contexts,
            int(contexts[s]["instruction"]), thresholds, flat, device,
        )
    return records


@torch.inference_mode()
def make_records_for_residual_reuse(model, payload, meta, b, contexts, device, thresholds):
    records = []
    rows = rollout_residual_reuse(model, payload, b, contexts, device)
    for row in rows:
        flat = {
            "init_ms": 0.0,
            "warm_ms": float(row["cumulative_ms"]),
            "cold_ms": float(row["cumulative_ms"]),
            "step_ms": float(row["step_ms"]),
            "refresh_tokens": 0,
            "refresh_tokens_per_step": 0.0,
            "active_tokens_per_step": 0.0,
            "residual_rms": row.get("residual_rms"),
        }
        append_record(
            records, "residual_reuse", payload, meta, b, row["K"], row["z_state"],
            contexts, row["instruction"], thresholds, flat, device,
        )
    return records


@torch.inference_mode()
def make_records_for_toonflow(model, payload, meta, b, contexts, device, thresholds):
    records = []
    res = rollout_toonflow_lock(model, payload, b, contexts, device)
    for row in res["rows"]:
        flat = {
            "init_ms": row["init_ms"], "warm_ms": row["warm_ms"], "cold_ms": row["cold_ms"],
            "step_ms": row["step_ms"], "refresh_tokens": row["refresh_tokens"],
            "refresh_tokens_per_step": row["refresh_tokens_per_step"],
            "active_tokens_per_step": row["active_tokens_per_step"],
        }
        append_record(
            records, "toonflow_lock", payload, meta, b, row["K"], row["z_state"], contexts,
            row["instruction"], thresholds, flat, device, locked_mask=row["locked_mask"],
        )
    return records


def main():
    args = parse_args()
    print("=" * 80)
    print("Inc-JEPA V3.0 benchmark: Residual Reuse + objective physical domain + Toonflow lock")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    check_available_disk(min_free_gb=25.0)
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("Benchmark evaluation requires CUDA torch.")
    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    torch.manual_seed(20261231)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    datasets = {}
    for T in args.lengths:
        payload = load_cascade_payload("eval", T)
        meta = load_cascade_meta("eval", T)
        n = int(payload["n_base"])
        if args.max_samples > 0:
            n = min(n, args.max_samples)
        datasets[T] = (payload, meta, n)
        print(f"[data] T={T} Seq={T*32} locked states={n}")
    thresholds = build_objective_thresholds(datasets)
    thresholds_path = RESULTS_DIR / f"{args.result_prefix}_objective_thresholds_v3_bench.json"
    write_json(thresholds_path, thresholds)
    print(f"[objective] thresholds: {thresholds_path}")
    for seq, info in thresholds["lengths"].items():
        for K in ("1", "8"):
            d = info["K"][K]
            print(
                f"  Seq={seq} K={K}: low={d['energy_lo']:.4f} high={d['energy_hi']:.4f} "
                f"mean={d['mean_energy']:.4f}"
            )
    methods = list(args.methods)
    config = IncJEPAConfig.load(CHECKPOINT_DIR / "checkpoint-best" / "config.json")
    config.llm_path = str(QWEN_DIR)
    config.max_vram_gb = args.max_vram_gb
    config.gradient_checkpointing = False
    model = CascadingJEPAV3P2(config)
    model.load_checkpoint(CHECKPOINT_DIR / "checkpoint-best")
    model.eval()
    records: List[Dict[str, Any]] = []
    t_eval = time.perf_counter()

    v2_methods = [m for m in methods if m in ("oracle", "naive", "residual_reuse")]
    if v2_methods:
        print(f"[stage] V2 read-only methods={v2_methods}")
        # Light warmup for every V2 method.
        if datasets:
            T0 = args.lengths[0]
            payload0, meta0, n0 = datasets[T0]
            ctx0 = make_step_context(payload0, meta0, 0, 0, device)
            z0 = payload0["latent"][0, 0].float().to(device).unsqueeze(0)
            if "oracle" in v2_methods:
                _ = oracle_step(model, z0, ctx0)
            if "naive" in v2_methods:
                b0 = model.build_initial_bank(
                    z0, ctx0["time_nat"], ctx0["role_nat"], ctx0["obj_nat"], ctx0["inst_nat"], ctx0["qnat"]
                )
                _ = model.forward_step_bank(
                    z0, b0, ctx0["time_nat"], ctx0["role_nat"], ctx0["obj_nat"],
                    ctx0["inst_nat"], ctx0["qnat"], refresh_idx=None,
                )
                del b0
            if "residual_reuse" in v2_methods:
                _ = action_prediction_natural(model, z0, ctx0)
            del z0, ctx0
            gc.collect()
            torch.cuda.empty_cache()
        for method in v2_methods:
            for T, (payload, meta, n) in datasets.items():
                seq = T * 32
                th = thresholds["lengths"][str(seq)]["K"]
                for b in range(n):
                    contexts = [make_step_context(payload, meta, b, s, device) for s in range(8)]
                    if method == "oracle":
                        recs = make_records_for_oracle(model, payload, meta, b, contexts, device, th)
                    elif method == "naive":
                        recs = make_records_for_cached(
                            model, method, payload, meta, b, n, device, th, "naive"
                        )
                    else:
                        recs = make_records_for_residual_reuse(model, payload, meta, b, contexts, device, th)
                    records.extend(recs)
                    if b == 0 or (b + 1) % 8 == 0 or b + 1 == n:
                        print(f"[eval] T={T} {method} {b+1}/{n}", flush=True)
                    del contexts, recs
                    gc.collect()
                    torch.cuda.empty_cache()
    if "v3_phase1" in methods:
        model.load_checkpoint_v3(P1_CKPT)
        model.eval()
        print(f"[stage] Phase-1 read-only checkpoint={P1_CKPT}")
        for T, (payload, meta, n) in datasets.items():
            seq = T * 32
            th = thresholds["lengths"][str(seq)]["K"]
            for b in range(n):
                recs = make_records_for_cached(
                    model, "v3_phase1", payload, meta, b, n, device, th, "p1"
                )
                records.extend(recs)
                if b == 0 or (b + 1) % 8 == 0 or b + 1 == n:
                    print(f"[eval] T={T} v3_phase1 {b+1}/{n}", flush=True)
                del recs
                gc.collect()
                torch.cuda.empty_cache()
    if "v3_phase2" in methods or "toonflow_lock" in methods:
        model.load_checkpoint_v3_p2(P2_CKPT)
        model.eval()
        # This benchmark explicitly follows the task-specified Phase-2
        # automatic trigger g>0.65 and r>0.008 with 3.125% budget.
        model.v3_p2_settings.update(
            {"refresh_budget_fraction": 0.03125, "gate_threshold": 0.65,
             "delta_rms_threshold": 0.008, "refresh_max_tokens": 0, "rank": "gate_probability"}
        )
        print(
            f"[stage] Phase-2 checkpoint={P2_CKPT} benchmark settings="
            f"{json.dumps(model.v3_p2_settings, ensure_ascii=False)}"
        )
        if "v3_phase2" in methods:
            for T, (payload, meta, n) in datasets.items():
                seq = T * 32
                th = thresholds["lengths"][str(seq)]["K"]
                for b in range(n):
                    recs = make_records_for_cached(
                        model, "v3_phase2", payload, meta, b, n, device, th, "p2"
                    )
                    records.extend(recs)
                    if b == 0 or (b + 1) % 8 == 0 or b + 1 == n:
                        print(f"[eval] T={T} v3_phase2 {b+1}/{n}", flush=True)
                    del recs
                    gc.collect()
                    torch.cuda.empty_cache()
        if "toonflow_lock" in methods:
            for T, (payload, meta, n) in datasets.items():
                seq = T * 32
                th = thresholds["lengths"][str(seq)]["K"]
                for b in range(n):
                    contexts = [make_step_context(payload, meta, b, s, device) for s in range(8)]
                    recs = make_records_for_toonflow(model, payload, meta, b, contexts, device, th)
                    records.extend(recs)
                    if b == 0 or (b + 1) % 8 == 0 or b + 1 == n:
                        print(f"[eval] T={T} toonflow_lock {b+1}/{n}", flush=True)
                    del contexts, recs
                    gc.collect()
                    torch.cuda.empty_cache()

    # Aggregate overall and per-mode curves.
    aggregate_rows: List[Dict[str, Any]] = []
    for T in args.lengths:
        seq = T * 32
        for method in methods:
            for mode in ("all", "isolated", "collision"):
                aggregate_rows.extend(aggregate_bench(records, seq, method, mode))
    growth = {}
    for T in args.lengths:
        seq = T * 32
        for method in methods:
            for mode in ("all", "isolated", "collision"):
                key = f"{seq}|{method}|{mode}"
                growth[key] = {
                    "obj_changed": growth_slopes(aggregate_rows, seq, method, "obj_changed_MSE", mode),
                    "obj_static": growth_slopes(aggregate_rows, seq, method, "obj_static_MSE", mode),
                    "obj_all": growth_slopes(aggregate_rows, seq, method, "obj_all_MSE", mode),
                }
    # Write metrics CSV (drop nested/non-scalar fields not needed).
    out_json = RESULTS_DIR / f"{args.result_prefix}.json"
    out_metrics = RESULTS_DIR / f"{args.result_prefix}_metrics.csv"
    out_samples = RESULTS_DIR / f"{args.result_prefix}_samples.csv"
    fieldnames = [
        "seq_len", "K", "method", "mode", "samples",
        "query_cosine", "query_MSE", "future_causal_cosine", "future_causal_MSE",
        "future_background_cosine", "future_background_MSE",
        "obj_changed_tokens_mean", "obj_changed_cosine", "obj_changed_MSE",
        "obj_static_tokens_mean", "obj_static_cosine", "obj_static_MSE",
        "obj_all_tokens_mean", "obj_all_cosine", "obj_all_MSE",
        "toonflow_locked_tokens_mean", "toonflow_locked_cosine", "toonflow_locked_MSE",
        "latency_init_ms", "latency_warm_ms", "latency_warm_p95_ms",
        "latency_cold_ms", "latency_cold_p95_ms",
        "speedup_warm_vs_oracle", "speedup_cold_vs_oracle",
        "refresh_tokens_per_step", "query_tokens_per_step", "active_tokens_per_step",
    ]
    with open(out_metrics, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(aggregate_rows)
    sample_keys = [
        "seq_len", "K", "method", "base_index", "mode", "instruction",
        "query_cosine", "future_causal_cosine", "future_background_MSE",
        "obj_changed_cosine", "obj_changed_MSE", "obj_static_cosine", "obj_static_MSE",
        "obj_all_cosine", "obj_all_MSE", "toonflow_locked_MSE", "toonflow_locked_cosine",
        "latency_warm_ms", "latency_cold_ms", "refresh_tokens_per_step",
    ]
    with open(out_samples, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sample_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows([{k: r.get(k) for k in sample_keys} for r in records])
    peak = cuda_memory_report()
    result = {
        "status": "ok",
        "version": "v3.0-benchmark",
        "methods": methods,
        "lengths_T": args.lengths,
        "max_samples": args.max_samples,
        "objective_thresholds": thresholds,
        "objective_thresholds_file": str(thresholds_path),
        "p2_benchmark_selector": {
            "refresh_budget_fraction": 0.03125,
            "gate_threshold": 0.65,
            "delta_rms_threshold": 0.008,
            "rank": "gate_probability",
            "note": "task-specified automatic mode; override of P2 checkpoint inference setting in memory only",
        },
        "aggregate_rows": aggregate_rows,
        "growth_slopes": growth,
        "peak_memory": peak,
        "evaluation_seconds": time.perf_counter() - t_eval,
        "environment": env,
        "disk": project_disk_report(),
        "outputs": {"json": str(out_json), "metrics_csv": str(out_metrics), "samples_csv": str(out_samples)},
    }
    write_json(out_json, result)
    print("\n" + "=" * 80)
    for T in args.lengths:
        seq = T * 32
        for method in methods:
            for K in (1, 2, 4, 8):
                r = next(
                    (x for x in aggregate_rows if x["seq_len"] == seq and x["K"] == K
                     and x["method"] == method and x["mode"] == "all"), None,
                )
                if r:
                    print(
                        f"Seq={seq} K={K} {method:<14} Q={r['query_cosine']:.4f} "
                        f"FC={r['future_causal_cosine']:.4f} BG={r['future_background_MSE']:.5f} "
                        f"OBJchg={r['obj_changed_MSE']:.5f} OBJstat={r['obj_static_MSE']:.5f} "
                        f"warm={r['latency_warm_ms']:.1f}ms"
                    )
    print(f"Peak CUDA reserved={peak['peak_reserved_gb']:.3f} GiB")
    print(f"Metrics: {out_metrics}")
    print(f"JSON: {out_json}")
    print("=" * 80)


if __name__ == "__main__":
    main()
