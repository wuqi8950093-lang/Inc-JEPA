"""Phase-2 evaluation on the locked Phase-1 test set (zero leakage).

Compares Global Recompute Oracle, Naive V2 KV reuse, V3.0 Phase-1, and V3.0
Phase-2 event-triggered sparse refresh.  Test latents are the original
Phase-1 evaluation latents (V2 validation seeds) and are never used for
Phase-2 training or hyperparameter selection.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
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

from cascading_data_v3 import load_cascade_meta, load_cascade_payload  # noqa: E402
from eval_cascading_v3 import (  # noqa: E402
    ALL_K,
    aggregate_stats,
    cuda_timed,
    make_step_context,
    metric_one,
    oracle_step,
    wall_timed,
)
from model_cascading_v3_p2 import CascadingJEPAV3P2  # noqa: E402
from model_inc_jepa import IncJEPAConfig, cuda_memory_report, set_cuda_memory_limit  # noqa: E402


P1_CKPT = PROJECT_ROOT / "checkpoints_v3" / "checkpoint-best_v3"
P2_CKPT_DIR = PROJECT_ROOT / "checkpoints_v3_p2"
DEFAULT_METHODS = ["oracle", "naive", "v3_phase1", "v3_phase2"]
LOCKED_TEST_FILES = ("latent_data_v3/cascade_eval_t32_v3.pt", "latent_data_v3/cascade_eval_t64_v3.pt")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", nargs="+", type=int, default=[32, 64])
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--v2-checkpoint", type=str, default="checkpoint-best")
    p.add_argument("--v3-p1-checkpoint", type=str, default=str(P1_CKPT))
    p.add_argument("--v3-p2-checkpoint", type=str, default=str(P2_CKPT_DIR / "checkpoint-best_v3_p2"))
    p.add_argument("--result-prefix", type=str, default="stage_eval_cascading_v3_p2")
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    return p.parse_args()


@torch.inference_mode()
def run_method(
    model,
    payload,
    meta,
    base_index: int,
    method: str,
    device: torch.device,
    all_records: List[Dict[str, Any]],
):
    N = int(payload["seq_len"])
    T = int(payload["T"])
    seq_len = T * 32
    z_cur = payload["latent"][base_index, 0].float().to(device).unsqueeze(0)
    contexts = [make_step_context(payload, meta, base_index, s, device) for s in range(8)]
    is_p1 = method == "v3_phase1"
    is_p2 = method == "v3_phase2"
    refresh_enabled = is_p1 or is_p2
    if is_p1:
        budget = int(N * float(model.v3_settings["refresh_budget_fraction"]))
        if int(model.v3_settings.get("refresh_max_tokens", 0)) > 0:
            budget = min(budget, int(model.v3_settings["refresh_max_tokens"]))
        p1_threshold = float(model.v3_settings["refresh_threshold"])
        p1_min_gate = float(model.v3_settings["refresh_min_gate"])
        p1_min_delta = float(model.v3_settings["refresh_min_delta_rms"])
    elif is_p2:
        budget = 0
        p1_threshold = p1_min_gate = p1_min_delta = 0.0
    else:
        budget, p1_threshold, p1_min_gate, p1_min_delta = 0, 1.0, 1.0, 1.0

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
            refresh_counts.append(0)
            active_counts.append(0)
            z_cur = z_next
        else:
            holder = {}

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
                holder["out"] = out
                return out

            ms, _ = cuda_timed(bank_fn)
            out = holder["out"]
            step_times.append(float(ms))
            active_counts.append(int(out["num_active"]))
            refresh_counts.append(int(out["num_refreshed"]))
            z_cur = out["pred_latents_natural"]
            if refresh_enabled and s < 7:
                if is_p1:
                    sel_ms, sel = wall_timed(
                        lambda: model.select_refresh_tokens(
                            bank.cached_logits, bank.cached_delta, bank.present, sc["q_mask"],
                            budget_tokens=budget, threshold=p1_threshold,
                            min_gate=p1_min_gate, min_delta_rms=p1_min_delta,
                        )
                    )
                else:
                    sel_ms, sel = wall_timed(
                        lambda: model.refresh_p2(
                            bank.cached_logits, bank.cached_delta, bank.present, sc["q_mask"], N
                        )
                    )
                select_times.append(float(sel_ms))
                refresh_next = sel
            else:
                select_times.append(0.0)
                refresh_next = None
        K = s + 1
        warm = sum(step_times) + sum(select_times[:s])
        cold = init_ms + warm
        m = metric_one(z_cur, payload, meta, base_index, K)
        all_records.append(
            {
                "seq_len": seq_len,
                "T": T,
                "K": K,
                "method": method,
                "base_index": base_index,
                **m,
                "init_ms": init_ms,
                "warm_ms": warm,
                "cold_ms": cold,
                "refresh_tokens": sum(refresh_counts),
                "refresh_tokens_per_step": sum(refresh_counts) / K,
                "query_tokens": len(sc["qnat"]),
                "active_tokens_per_step": sum(active_counts) / K,
            }
        )
    del bank, contexts, z_cur


def main():
    args = parse_args()
    prefix = args.result_prefix
    print("=" * 80)
    print("Inc-JEPA V3.0 Phase-2 evaluation on locked Phase-1 test seeds")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    check_available_disk(min_free_gb=25.0)
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("Phase-2 evaluation requires CUDA torch.")
    # Record the exact locked-test hashes for provenance.
    import hashlib

    locked_hashes = {}
    for rel in LOCKED_TEST_FILES:
        p = PROJECT_ROOT / rel
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        locked_hashes[rel] = h.hexdigest()
    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    torch.manual_seed(20261230)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    v2_ckpt = CHECKPOINT_DIR / args.v2_checkpoint
    p1_ckpt = Path(args.v3_p1_checkpoint)
    p2_ckpt = Path(args.v3_p2_checkpoint)
    if not v2_ckpt.exists() or not p1_ckpt.exists():
        raise FileNotFoundError(f"Missing evaluation checkpoint: v2={v2_ckpt} p1={p1_ckpt}")
    methods = list(args.methods)
    need_p2 = "v3_phase2" in methods
    if need_p2 and not p2_ckpt.exists():
        raise FileNotFoundError(f"Missing Phase-2 checkpoint: {p2_ckpt}")
    config = IncJEPAConfig.load(v2_ckpt / "config.json")
    config.llm_path = str(QWEN_DIR)
    config.max_vram_gb = args.max_vram_gb
    config.gradient_checkpointing = False
    model = CascadingJEPAV3P2(config)
    model.load_checkpoint(v2_ckpt)
    model.eval()
    print(f"[model] V2 read-only: {v2_ckpt}")
    datasets = {}
    for T in args.lengths:
        payload = load_cascade_payload("eval", T)
        meta = load_cascade_meta("eval", T)
        n = int(payload["n_base"])
        if args.max_samples > 0:
            n = min(n, args.max_samples)
        datasets[T] = (payload, meta, n)
        print(f"[data] locked test T={T} Seq={T*32} states={n}")
    all_records: List[Dict[str, Any]] = []
    t_eval = time.perf_counter()
    baseline = [m for m in methods if m in ("oracle", "naive")]
    if baseline:
        # Warm up kernels on one sample.
        for T, (payload, meta, n) in datasets.items():
            sc0 = make_step_context(payload, meta, 0, 0, device)
            z0 = payload["latent"][0, 0].float().to(device).unsqueeze(0)
            if "oracle" in baseline:
                _ = oracle_step(model, z0, sc0)
            if "naive" in baseline:
                b0 = model.build_initial_bank(
                    z0, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"], sc0["inst_nat"], sc0["qnat"]
                )
                _ = model.forward_step_bank(
                    z0, b0, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"],
                    sc0["inst_nat"], sc0["qnat"], refresh_idx=None,
                )
                del b0
            del sc0, z0
            gc.collect()
            torch.cuda.empty_cache()
        for T, (payload, meta, n) in datasets.items():
            for method in baseline:
                for b in range(n):
                    run_method(model, payload, meta, b, method, device, all_records)
                    if b == 0 or (b + 1) % 8 == 0 or b + 1 == n:
                        print(f"[eval baseline] T={T} {method} {b+1}/{n}", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
    if "v3_phase1" in methods:
        model.load_checkpoint_v3(p1_ckpt)
        model.eval()
        print(f"[model] V3 Phase-1: {p1_ckpt} settings={json.dumps(model.v3_settings, ensure_ascii=False)}")
        for T, (payload, meta, n) in datasets.items():
            sc0 = make_step_context(payload, meta, 0, 0, device)
            z0 = payload["latent"][0, 0].float().to(device).unsqueeze(0)
            b0 = model.build_initial_bank(
                z0, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"], sc0["inst_nat"], sc0["qnat"]
            )
            _ = model.forward_step_bank(
                z0, b0, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"],
                sc0["inst_nat"], sc0["qnat"], refresh_idx=None,
            )
            _ = model.select_refresh_tokens(
                b0.cached_logits, b0.cached_delta, b0.present, sc0["q_mask"],
                budget_tokens=int(payload["seq_len"] * float(model.v3_settings["refresh_budget_fraction"])),
                threshold=float(model.v3_settings["refresh_threshold"]),
                min_gate=float(model.v3_settings["refresh_min_gate"]),
                min_delta_rms=float(model.v3_settings["refresh_min_delta_rms"]),
            )
            del b0, z0, sc0
            gc.collect()
            torch.cuda.empty_cache()
        for T, (payload, meta, n) in datasets.items():
            for b in range(n):
                run_method(model, payload, meta, b, "v3_phase1", device, all_records)
                if b == 0 or (b + 1) % 8 == 0 or b + 1 == n:
                    print(f"[eval phase1] T={T} v3_phase1 {b+1}/{n}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if "v3_phase2" in methods:
        model.load_checkpoint_v3_p2(p2_ckpt)
        model.eval()
        print(f"[model] V3 Phase-2: {p2_ckpt} settings={json.dumps(model.v3_p2_settings, ensure_ascii=False)}")
        for T, (payload, meta, n) in datasets.items():
            sc0 = make_step_context(payload, meta, 0, 0, device)
            z0 = payload["latent"][0, 0].float().to(device).unsqueeze(0)
            b0 = model.build_initial_bank(
                z0, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"], sc0["inst_nat"], sc0["qnat"]
            )
            _ = model.forward_step_bank(
                z0, b0, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"],
                sc0["inst_nat"], sc0["qnat"], refresh_idx=None,
            )
            _ = model.refresh_p2(
                b0.cached_logits, b0.cached_delta, b0.present, sc0["q_mask"], payload["seq_len"]
            )
            del b0, z0, sc0
            gc.collect()
            torch.cuda.empty_cache()
        for T, (payload, meta, n) in datasets.items():
            for b in range(n):
                run_method(model, payload, meta, b, "v3_phase2", device, all_records)
                if b == 0 or (b + 1) % 8 == 0 or b + 1 == n:
                    print(f"[eval phase2] T={T} v3_phase2 {b+1}/{n}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()

    rows: List[Dict[str, Any]] = []
    for T in args.lengths:
        seq_len = T * 32
        for method in methods:
            rows.extend(aggregate_stats(all_records, seq_len, method))
    if not rows:
        raise RuntimeError("No Phase-2 evaluation rows produced.")
    for r in rows:
        if r["method"] == "v3_phase1":
            r["selector_settings"] = model.v3_settings
        elif r["method"] == "v3_phase2":
            r["selector_settings"] = model.v3_p2_settings
        else:
            r["selector_settings"] = None
    out_json = RESULTS_DIR / f"{prefix}.json"
    out_metrics = RESULTS_DIR / f"{prefix}_metrics.csv"
    out_samples = RESULTS_DIR / f"{prefix}_samples.csv"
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
    sample_keys = [
        "seq_len", "K", "method", "base_index", "init_ms", "warm_ms", "cold_ms",
        "refresh_tokens", "refresh_tokens_per_step", "query_tokens", "active_tokens_per_step",
    ]
    with open(out_samples, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sample_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows([{k: r.get(k) for k in sample_keys} for r in all_records])
    peak = cuda_memory_report()
    result = {
        "status": "ok",
        "version": "v3.0-phase2",
        "methods": methods,
        "lengths_T": args.lengths,
        "max_samples": args.max_samples,
        "v2_checkpoint_read_only": str(v2_ckpt),
        "v3_phase1_checkpoint_read_only": str(p1_ckpt),
        "v3_phase2_checkpoint": str(p2_ckpt) if need_p2 else None,
        "locked_test_files": LOCKED_TEST_FILES,
        "locked_test_sha256": locked_hashes,
        "test_seed_isolation": "V2 validation seeds; never used by Phase-2 data/training/calibration",
        "aggregate_rows": rows,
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
                    (x for x in rows if x["seq_len"] == seq and x["K"] == K and x["method"] == method),
                    None,
                )
                if r:
                    print(
                        f"Seq={seq} K={K} {method:<10} Q={r['query_cosine']:.4f} "
                        f"FC={r['future_causal_cosine']:.4f} BG={r['future_background_MSE']:.5f} "
                        f"warm={r['latency_warm_ms']:.1f}ms cold={r['latency_cold_ms']:.1f}ms "
                        f"spW={r['speedup_warm_vs_oracle']:.2f}x spC={r['speedup_cold_vs_oracle']:.2f}x"
                    )
    print(f"Peak CUDA reserved={peak['peak_reserved_gb']:.3f} GiB")
    print(f"Metrics: {out_metrics}")
    print(f"JSON: {out_json}")
    print("=" * 80)


if __name__ == "__main__":
    main()
