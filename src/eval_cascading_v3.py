"""V3.0 phase-1 cascading counterfactual evaluation.

For Seq=1024 (T=32) and Seq=2048 (T=64), run a single 8-step closed-loop
rollout per sample and record metrics at every K=1..8:

* Global Recompute Oracle: V2 weights, full forward_global at every step;
* Naive Multi-Step KV Reuse: V2 weights, initial KV bank, query-only updates;
* V3.0 Drift-Bounded Selective KV Refresh: V3 weights + causal drift monitor;
* optional V3.0 no-refresh ablation: V3 weights with refresh disabled.

Metrics at each K compare the methods' own closed-loop state with the true
cumulative simulator branch K.  The benchmark never writes to V2 checkpoints.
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

from cascading_data_v3 import (  # noqa: E402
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
DEFAULT_METHODS = ["oracle", "naive", "v3_refresh", "v3_no_refresh"]
ALL_K = list(range(1, 9))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", nargs="+", type=int, default=[32, 64])
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--v2-checkpoint", type=str, default="checkpoint-best")
    p.add_argument("--v3-checkpoint", type=str, default="checkpoint-best_v3")
    p.add_argument("--result-prefix", type=str, default="stage_eval_cascading")
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    p.add_argument("--refresh-budget-fraction", type=float, default=0.0)
    p.add_argument("--refresh-threshold", type=float, default=0.0)
    p.add_argument("--refresh-min-gate", type=float, default=0.0)
    p.add_argument("--refresh-min-delta", type=float, default=0.0)
    return p.parse_args()


def cuda_timed(fn):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    out = fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)), out


def wall_timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0, out


def make_step_context(payload, meta, base_index: int, step_index: int, device: torch.device):
    """Precompute natural/reordered semantics for one scheduled intervention."""
    T = int(payload["T"])
    N = int(payload["seq_len"])
    step = meta["steps"][base_index][step_index]
    edit_frame = int(step["edit_frame"])
    instruction = int(step["instruction"])
    qnat = torch.tensor(step["query_natural"], dtype=torch.long, device=device).sort().values
    q_mask = torch.zeros(N, dtype=torch.bool, device=device)
    q_mask[qnat] = True
    a_idx = (~q_mask).nonzero(as_tuple=False).squeeze(-1)
    order = torch.cat([a_idx, qnat])
    time_nat = torch.arange(T, dtype=torch.int16, device=device).repeat_interleave(32)
    role_nat = torch.where(
        time_nat < edit_frame,
        torch.zeros_like(time_nat),
        torch.where(time_nat == edit_frame, torch.ones_like(time_nat), torch.full_like(time_nat, 2)),
    ).to(torch.int8)
    obj_nat = payload["objects"][base_index, step_index].to(device=device, dtype=torch.uint8)
    inst_nat = torch.full((N,), instruction, dtype=torch.uint8, device=device)
    edit_mask = torch.zeros((1, N), dtype=torch.bool, device=device)
    edit_mask[0, -qnat.numel() :] = True
    return {
        "edit_frame": edit_frame,
        "instruction": instruction,
        "qnat": qnat,
        "order": order,
        "q_mask": q_mask,
        "edit_mask": edit_mask,
        "time_nat": time_nat.unsqueeze(0),
        "role_nat": role_nat.unsqueeze(0),
        "obj_nat": obj_nat.unsqueeze(0),
        "inst_nat": inst_nat.unsqueeze(0),
        "time_reord": time_nat[order].unsqueeze(0),
        "role_reord": role_nat[order].unsqueeze(0),
        "obj_reord": obj_nat[order].unsqueeze(0),
        "inst_reord": inst_nat[order].unsqueeze(0),
    }


@torch.inference_mode()
def oracle_step(model, z_nat, sc):
    z_reord = z_nat[:, sc["order"]]
    out = model.forward_global(
        z_reord,
        sc["edit_mask"],
        sc["time_reord"],
        sc["role_reord"],
        sc["obj_reord"],
        sc["inst_reord"],
    )
    return reordered_to_natural(out["pred_latents"], sc["order"], z_nat.shape[1])


def metric_one(pred_nat, payload, meta, base_index: int, K: int):
    """Metric dict at the K-th intervention, compared with true state K."""
    target = F.normalize(
        payload["latent"][base_index, K].float().to(pred_nat.device), dim=-1, eps=1e-6
    ).unsqueeze(0)
    T = int(payload["T"])
    step = meta["steps"][base_index][K - 1]
    edit_frame = int(step["edit_frame"])
    N = int(payload["seq_len"])
    qnat = torch.tensor(step["query_natural"], dtype=torch.long, device=pred_nat.device)
    query = torch.zeros(N, dtype=torch.bool, device=pred_nat.device)
    query[qnat] = True
    causal = payload["causal_targets"][base_index, K - 1].to(pred_nat.device).bool()
    time_nat = torch.arange(T, device=pred_nat.device).repeat_interleave(32)
    future = time_nat > edit_frame
    masks = {
        "query": query,
        "future_causal": causal & future,
        "future_background": (~causal) & future,
    }
    p = pred_nat[0].float()
    t = target[0].float()
    out = {}
    for name, m in masks.items():
        count = int(m.sum().item())
        out[f"{name}_tokens"] = count
        if count > 0:
            diff = p[m] - t[m]
            out[f"{name}_cosine"] = float(F.cosine_similarity(p[m], t[m], dim=-1).mean().item())
            out[f"{name}_MSE"] = float((diff * diff).mean().item())
        else:
            out[f"{name}_cosine"] = float("nan")
            out[f"{name}_MSE"] = float("nan")
    return out


def quantile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else float("nan")


def mean(values):
    return float(np.mean(values)) if values else float("nan")


def aggregate_stats(records, seq_len: int, method: str):
    """Weighted token metrics and latency summaries for one (Seq, K, method)."""
    by_k = {}
    for K in ALL_K:
        rows = [r for r in records if r["seq_len"] == seq_len and r["method"] == method and r["K"] == K]
        if not rows:
            continue
        agg = {"seq_len": seq_len, "K": K, "method": method, "samples": len(rows)}
        for prefix in ("query", "future_causal", "future_background"):
            n = sum(int(r[f"{prefix}_tokens"]) for r in rows)
            agg[f"{prefix}_tokens_mean"] = float(np.mean([r[f"{prefix}_tokens"] for r in rows]))
            if n > 0:
                nonzero = [r for r in rows if int(r[f"{prefix}_tokens"]) > 0]
                cos_sum = sum(
                    float(r[f"{prefix}_cosine"]) * int(r[f"{prefix}_tokens"]) for r in nonzero
                )
                mse_sum = sum(
                    float(r[f"{prefix}_MSE"]) * int(r[f"{prefix}_tokens"]) for r in nonzero
                )
                agg[f"{prefix}_cosine"] = cos_sum / n
                agg[f"{prefix}_MSE"] = mse_sum / n
            else:
                agg[f"{prefix}_cosine"] = float("nan")
                agg[f"{prefix}_MSE"] = float("nan")
        agg["latency_init_ms"] = mean([r["init_ms"] for r in rows])
        agg["latency_warm_ms"] = mean([r["warm_ms"] for r in rows])
        agg["latency_cold_ms"] = mean([r["cold_ms"] for r in rows])
        agg["latency_warm_median_ms"] = float(np.median([r["warm_ms"] for r in rows]))
        agg["latency_warm_p95_ms"] = quantile([r["warm_ms"] for r in rows], 95)
        agg["latency_cold_median_ms"] = float(np.median([r["cold_ms"] for r in rows]))
        agg["latency_cold_p95_ms"] = quantile([r["cold_ms"] for r in rows], 95)
        agg["refresh_tokens_mean"] = mean([r["refresh_tokens"] for r in rows])
        agg["refresh_tokens_per_step"] = mean([r["refresh_tokens_per_step"] for r in rows])
        agg["query_tokens_per_step"] = mean([r["query_tokens"] for r in rows])
        agg["active_tokens_per_step"] = mean([r["active_tokens_per_step"] for r in rows])
        by_k[K] = agg
    # Speedups use the mean cumulative Oracle latency at the same Seq/K.
    for K in ALL_K:
        if K not in by_k:
            continue
        oracle_rows = [r for r in records if r["seq_len"] == seq_len and r["method"] == "oracle" and r["K"] == K]
        if oracle_rows:
            oracle_cold = mean([r["cold_ms"] for r in oracle_rows])
            by_k[K]["speedup_cold_vs_oracle"] = oracle_cold / max(by_k[K]["latency_cold_ms"], 1e-9)
            by_k[K]["speedup_warm_vs_oracle"] = oracle_cold / max(by_k[K]["latency_warm_ms"], 1e-9)
        else:
            by_k[K]["speedup_cold_vs_oracle"] = float("nan")
            by_k[K]["speedup_warm_vs_oracle"] = float("nan")
    return list(by_k.values())


@torch.inference_mode()
def run_method(
    model,
    payload,
    meta,
    base_index: int,
    method: str,
    n_base: int,
    device: torch.device,
    args,
    metric_records: List[Dict[str, Any]],
    sample_records: List[Dict[str, Any]],
):
    """Run one 8-step closed-loop rollout and snapshot at every K=1..8."""
    N = int(payload["seq_len"])
    T = int(payload["T"])
    seq_len = T * 32
    z_cur = payload["latent"][base_index, 0].float().to(device).unsqueeze(0)
    contexts = [make_step_context(payload, meta, base_index, s, device) for s in range(8)]
    is_v3 = method in ("v3_refresh", "v3_no_refresh")
    refresh_enabled = method == "v3_refresh"
    if method == "v3_refresh":
        max_tokens = int(N * float(model.v3_settings["refresh_budget_fraction"]))
        if int(model.v3_settings.get("refresh_max_tokens", 0)) > 0:
            max_tokens = min(max_tokens, int(model.v3_settings["refresh_max_tokens"]))
        threshold = float(model.v3_settings["refresh_threshold"])
        min_gate = float(model.v3_settings["refresh_min_gate"])
        min_delta = float(model.v3_settings["refresh_min_delta_rms"])
    else:
        max_tokens, threshold, min_gate, min_delta = 0, 1.0, 1.0, 1.0

    init_ms = 0.0
    bank = None
    refresh_next = None
    if method != "oracle":
        sc0 = contexts[0]
        ms, bank = cuda_timed(
            lambda: model.build_initial_bank(
                z_cur, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"], sc0["inst_nat"], sc0["qnat"]
            )
        )
        init_ms = float(ms)

    step_times: List[float] = []
    select_times: List[float] = []
    refresh_counts: List[int] = []
    active_counts: List[int] = []
    for s in range(8):
        sc = contexts[s]
        if method == "oracle":
            ms, z_next = cuda_timed(lambda: oracle_step(model, z_cur, sc))
            step_times.append(float(ms))
            select_times.append(0.0)
            active_counts.append(0)
            refresh_counts.append(0)
            z_cur = z_next
        else:
            out_holder = {}

            def bank_fn():
                out = model.forward_step_bank(
                    z_cur,
                    bank,
                    sc["time_nat"],
                    sc["role_nat"],
                    sc["obj_nat"],
                    sc["inst_nat"],
                    sc["qnat"],
                    refresh_idx=refresh_next if refresh_enabled else None,
                )
                out_holder["out"] = out
                return out

            ms, _ = cuda_timed(bank_fn)
            out = out_holder["out"]
            step_times.append(float(ms))
            active_counts.append(int(out["num_active"]))
            refresh_counts.append(int(out["num_refreshed"]))
            z_cur = out["pred_latents_natural"]
            # Selection is only needed before a subsequent step.  Its time is
            # accounted into K>s+1 latency but not into the snapshot at K=s+1.
            if refresh_enabled and s < 7:
                sel_ms, sel = wall_timed(
                    lambda: model.select_refresh_tokens(
                        bank.cached_logits,
                        bank.cached_delta,
                        bank.present,
                        sc["q_mask"],
                        budget_tokens=max_tokens,
                        threshold=threshold,
                        min_gate=min_gate,
                        min_delta_rms=min_delta,
                    )
                )
                select_times.append(float(sel_ms))
                refresh_next = sel
            else:
                select_times.append(0.0)
                refresh_next = None
        K = s + 1
        cold = init_ms + sum(step_times) + sum(select_times[: s])
        warm = sum(step_times) + sum(select_times[: s])
        m = metric_one(z_cur, payload, meta, base_index, K)
        rec = {
            "seq_len": seq_len,
            "T": T,
            "K": K,
            "method": method,
            "base_index": base_index,
            **m,
            "init_ms": init_ms,
            "warm_ms": warm,
            "cold_ms": cold,
            "step_ms": step_times[-1],
            "select_ms": select_times[-1] if s < 7 else 0.0,
            "refresh_tokens": sum(refresh_counts),
            "refresh_tokens_per_step": sum(refresh_counts) / K,
            "query_tokens": len(sc["qnat"]),
            "active_tokens_per_step": sum(active_counts) / K,
        }
        metric_records.append(rec)
        sample_records.append({k: rec[k] for k in (
            "seq_len", "T", "K", "method", "base_index", "warm_ms", "cold_ms", "init_ms",
            "step_ms", "select_ms", "refresh_tokens", "refresh_tokens_per_step",
            "query_tokens", "active_tokens_per_step",
        )})
    # release bank KV for this sample promptly
    del bank, contexts, z_cur


def main():
    args = parse_args()
    prefix = args.result_prefix
    if args.refresh_budget_fraction > 0:
        refresh_fraction_override = float(args.refresh_budget_fraction)
    else:
        refresh_fraction_override = None
    print("=" * 80)
    print("Inc-JEPA V3.0 cascading evaluation (K=1..8, Seq=1024/2048)")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    check_available_disk(min_free_gb=25.0)
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("V3 evaluation requires CUDA torch.")
    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    torch.manual_seed(20261228)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    v2_ckpt = CHECKPOINT_DIR / args.v2_checkpoint
    if not v2_ckpt.exists():
        raise FileNotFoundError(v2_ckpt)
    config = IncJEPAConfig.load(v2_ckpt / "config.json")
    config.llm_path = str(QWEN_DIR)
    config.max_vram_gb = args.max_vram_gb
    config.gradient_checkpointing = False
    model = CascadingJEPAV3(config)
    model.load_checkpoint(v2_ckpt)  # read-only inference load of V2 best
    model.eval()
    print(f"[model] V2 read-only checkpoint: {v2_ckpt}")
    print(f"[model] {model.parameter_summary()}")

    methods = list(args.methods)
    need_v3 = any(m in ("v3_refresh", "v3_no_refresh") for m in methods)
    v3_ckpt = CHECKPOINT_V3_DIR / args.v3_checkpoint
    if need_v3 and not v3_ckpt.exists():
        raise FileNotFoundError(
            f"V3 checkpoint not found: {v3_ckpt}. Train with train_v3.py or run --methods oracle naive."
        )

    datasets = {}
    for T in args.lengths:
        payload = load_cascade_payload("eval", T)
        meta = load_cascade_meta("eval", T)
        n_base = int(payload["n_base"])
        if args.max_samples > 0:
            n_base = min(n_base, args.max_samples)
        datasets[T] = (payload, meta, n_base)
        print(
            f"[data] eval T={T} Seq={T*32} base_states={n_base} "
            f"schedule={payload['schedule_frames'].tolist()}"
        )

    all_records: List[Dict[str, Any]] = []
    sample_records: List[Dict[str, Any]] = []
    t_eval = time.perf_counter()
    baseline_methods = [m for m in methods if m in ("oracle", "naive")]
    if baseline_methods:
        # Warm up CUDA kernels on one tiny one-step rollout without logging it.
        for T, (payload, meta, n_base) in datasets.items():
            ctx0z = payload["latent"][0, 0].float().to(device).unsqueeze(0)
            sc0 = make_step_context(payload, meta, 0, 0, device)
            if "oracle" in baseline_methods:
                _ = oracle_step(model, ctx0z, sc0)
            if "naive" in baseline_methods:
                bank0 = model.build_initial_bank(
                    ctx0z, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"], sc0["inst_nat"], sc0["qnat"]
                )
                _ = model.forward_step_bank(
                    ctx0z, bank0, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"],
                    sc0["inst_nat"], sc0["qnat"], refresh_idx=None,
                )
                del bank0
            del ctx0z, sc0
            gc.collect()
            torch.cuda.empty_cache()
        for T, (payload, meta, n_base) in datasets.items():
            for method in baseline_methods:
                for b in range(n_base):
                    run_method(
                        model, payload, meta, b, method, n_base, device, args,
                        all_records, sample_records,
                    )
                    if b == 0 or (b + 1) % 8 == 0 or b + 1 == n_base:
                        print(f"[eval baseline] T={T} {method} {b+1}/{n_base}", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()

    if need_v3:
        model.load_checkpoint_v3(v3_ckpt)
        if refresh_fraction_override is not None:
            model.v3_settings["refresh_budget_fraction"] = float(refresh_fraction_override)
        if args.refresh_threshold > 0:
            model.v3_settings["refresh_threshold"] = float(args.refresh_threshold)
        if args.refresh_min_gate > 0:
            model.v3_settings["refresh_min_gate"] = float(args.refresh_min_gate)
        if args.refresh_min_delta > 0:
            model.v3_settings["refresh_min_delta_rms"] = float(args.refresh_min_delta)
        model.eval()
        print(f"[model] V3 checkpoint: {v3_ckpt}")
        print(f"[model] v3_settings: {json.dumps(model.v3_settings, ensure_ascii=False)}")
        # Warm the V3 path once.
        for T, (payload, meta, n_base) in datasets.items():
            sc0 = make_step_context(payload, meta, 0, 0, device)
            z0 = payload["latent"][0, 0].float().to(device).unsqueeze(0)
            bank0 = model.build_initial_bank(
                z0, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"], sc0["inst_nat"], sc0["qnat"]
            )
            out0 = model.forward_step_bank(
                z0, bank0, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"],
                sc0["inst_nat"], sc0["qnat"], refresh_idx=None,
            )
            _ = model.select_refresh_tokens(
                bank0.cached_logits, bank0.cached_delta, bank0.present, sc0["q_mask"], budget_tokens=1
            )
            del bank0, z0, sc0, out0
            gc.collect()
            torch.cuda.empty_cache()
        v3_methods = [m for m in methods if m in ("v3_refresh", "v3_no_refresh")]
        for T, (payload, meta, n_base) in datasets.items():
            for method in v3_methods:
                for b in range(n_base):
                    run_method(
                        model, payload, meta, b, method, n_base, device, args,
                        all_records, sample_records,
                    )
                    if b == 0 or (b + 1) % 8 == 0 or b + 1 == n_base:
                        print(f"[eval v3] T={T} {method} {b+1}/{n_base}", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()

    # ---------------- aggregate and write
    rows: List[Dict[str, Any]] = []
    for T in args.lengths:
        seq_len = T * 32
        for method in methods:
            rows.extend(aggregate_stats(all_records, seq_len, method))
    if not rows:
        raise RuntimeError("No evaluation rows produced.")
    for r in rows:
        r["v3_refresh_settings"] = {
            "budget_fraction": model.v3_settings.get("refresh_budget_fraction"),
            "threshold": model.v3_settings.get("refresh_threshold"),
            "min_gate": model.v3_settings.get("refresh_min_gate"),
            "min_delta_rms": model.v3_settings.get("refresh_min_delta_rms"),
        } if r["method"] == "v3_refresh" else None

    out_json = RESULTS_DIR / f"{prefix}_v3.json"
    out_metrics = RESULTS_DIR / f"{prefix}_metrics_v3.csv"
    out_samples = RESULTS_DIR / f"{prefix}_samples_v3.csv"
    fieldnames = [
        "seq_len", "K", "method", "samples",
        "query_cosine", "query_MSE", "query_tokens_mean",
        "future_causal_cosine", "future_causal_MSE", "future_causal_tokens_mean",
        "future_background_cosine", "future_background_MSE", "future_background_tokens_mean",
        "latency_init_ms", "latency_warm_ms", "latency_warm_median_ms", "latency_warm_p95_ms",
        "latency_cold_ms", "latency_cold_median_ms", "latency_cold_p95_ms",
        "speedup_cold_vs_oracle", "speedup_warm_vs_oracle",
        "refresh_tokens_mean", "refresh_tokens_per_step", "query_tokens_per_step",
        "active_tokens_per_step",
    ]
    with open(out_metrics, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(out_samples, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sample_records[0].keys()), extrasaction="ignore")
        w.writeheader()
        w.writerows(sample_records)
    peak = cuda_memory_report()
    result = {
        "status": "ok",
        "version": "v3.0-phase1",
        "methods": methods,
        "lengths_T": args.lengths,
        "max_samples": args.max_samples,
        "v2_checkpoint_read_only": str(v2_ckpt),
        "v3_checkpoint": str(v3_ckpt) if need_v3 else None,
        "v3_settings": model.v3_settings if need_v3 else None,
        "aggregate_rows": rows,
        "sample_count": len(sample_records),
        "peak_memory": peak,
        "evaluation_seconds": time.perf_counter() - t_eval,
        "environment": env,
        "disk": project_disk_report(),
        "outputs": {
            "json": str(out_json),
            "metrics_csv": str(out_metrics),
            "samples_csv": str(out_samples),
        },
    }
    write_json(out_json, result)
    print("\n" + "=" * 80)
    for T in args.lengths:
        seq_len = T * 32
        for method in methods:
            for K in (1, 2, 4, 8):
                r = next((x for x in rows if x["seq_len"] == seq_len and x["K"] == K and x["method"] == method), None)
                if r:
                    print(
                        f"Seq={seq_len} K={K} {method:<14} "
                        f"Qcos={r['query_cosine']:.4f} FCcos={r['future_causal_cosine']:.4f} "
                        f"BGmse={r['future_background_MSE']:.5f} warm={r['latency_warm_ms']:.1f}ms "
                        f"cold={r['latency_cold_ms']:.1f}ms speedupC={r['speedup_cold_vs_oracle']:.2f}x "
                        f"speedupW={r['speedup_warm_vs_oracle']:.2f}x"
                    )
    print(f"Peak CUDA reserved={peak['peak_reserved_gb']:.3f} GiB")
    print(f"Metrics: {out_metrics}")
    print(f"JSON: {out_json}")
    print("=" * 80)


if __name__ == "__main__":
    main()
