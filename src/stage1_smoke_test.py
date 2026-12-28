"""Stage 1: environment validation, Qwen download, and QLoRA smoke test.

Run from the project root:
    python src\\stage1_smoke_test.py

The script enforces Batch=1 / Seq=512 / BF16 / 4-bit QLoRA, runs one forward
and backward pass, checks gradients, and verifies that cached incremental
inference is numerically equivalent to the full forward pass.
"""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import (  # noqa: E402
    MODELS_CACHE,
    QWEN_DIR,
    QWEN_REPO,
    RESULTS_DIR,
    collect_environment,
    configure_environment,
    ensure_project_dirs,
    human_bytes,
    modelscope_download_repo,
    project_disk_report,
    write_json,
)

configure_environment()
ensure_project_dirs()

import torch  # noqa: E402

from model_inc_jepa import (  # noqa: E402
    IncJEPAConfig,
    IncrementalJEPAWorldModel,
    cuda_memory_report,
    set_cuda_memory_limit,
)


IGNORE_PATTERNS = [
    "*.bin",
    "*.pth",
    "*.msgpack",
    "*.h5",
    "*.ot",
    "*.onnx",
    "*.gguf",
    "original/*",
]


def qwen_is_complete() -> bool:
    if not (QWEN_DIR / "config.json").exists():
        return False
    if not (QWEN_DIR / "tokenizer.json").exists() and not (QWEN_DIR / "tokenizer_config.json").exists():
        return False
    index = QWEN_DIR / "model.safetensors.index.json"
    if index.exists():
        import json

        data = json.loads(index.read_text(encoding="utf-8"))
        shards = sorted(set(data["weight_map"].values()))
        return all((QWEN_DIR / s).exists() and (QWEN_DIR / s).stat().st_size > 1024 * 1024 for s in shards)
    single = QWEN_DIR / "model.safetensors"
    return single.exists() and single.stat().st_size > 1024 * 1024 * 100


def download_qwen(force: bool = False) -> str:
    """Download through the automatic high-speed mirror, then HF fallbacks."""
    from huggingface_hub import snapshot_download

    if qwen_is_complete() and not force:
        print(f"[download] Qwen already present at {QWEN_DIR} ({human_bytes(sum(p.stat().st_size for p in QWEN_DIR.rglob('*') if p.is_file()))})")
        return "existing"

    required = [
        "config.json",
        "generation_config.json",
        "merges.txt",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    ]
    errors = []
    # In this environment direct HF large-file transfers were slow/stalled.
    # ModelScope measured >40 MiB/s and is therefore the automatic fast path.
    print("[download] Trying high-speed ModelScope mirror for Qwen2.5-3B-Instruct ...", flush=True)
    t0 = time.perf_counter()
    try:
        report = modelscope_download_repo(QWEN_REPO, QWEN_DIR, required)
        if not qwen_is_complete():
            raise RuntimeError("ModelScope download finished but required files are missing.")
        dt = time.perf_counter() - t0
        report.update({"seconds": dt, "local_dir": str(QWEN_DIR)})
        write_json(RESULTS_DIR / "stage1_download.json", report)
        print(f"[download] Qwen ready via ModelScope in {dt:.1f}s", flush=True)
        return "modelscope"
    except Exception as exc:  # noqa: BLE001
        errors.append(f"modelscope: {exc}")
        print(f"[download] ModelScope failed: {exc}", flush=True)

    endpoints = [os.environ.get("HF_ENDPOINT") or "https://huggingface.co", "https://hf-mirror.com"]
    seen = set()
    for endpoint in endpoints:
        if endpoint in seen:
            continue
        seen.add(endpoint)
        print(f"[download] Trying {QWEN_REPO} via {endpoint} -> {QWEN_DIR}", flush=True)
        t0 = time.perf_counter()
        try:
            # Use a subprocess so huggingface_hub constants are initialised with
            # the selected endpoint (HF_ENDPOINT is read at import time).
            code = (
                "from huggingface_hub import snapshot_download;"
                f"snapshot_download(repo_id={QWEN_REPO!r}, local_dir={str(QWEN_DIR)!r}, "
                f"allow_patterns={required!r}, ignore_patterns={IGNORE_PATTERNS!r}, max_workers=4)"
            )
            env = os.environ.copy()
            env["HF_ENDPOINT"] = endpoint
            env["HF_HUB_DISABLE_TELEMETRY"] = "1"
            subprocess.run([sys.executable, "-c", code], env=env, check=True)
            if not qwen_is_complete():
                raise RuntimeError("Download finished but required safetensors/tokenizer files are missing.")
            dt = time.perf_counter() - t0
            print(f"[download] Qwen ready via {endpoint} in {dt:.1f}s", flush=True)
            write_json(
                RESULTS_DIR / "stage1_download.json",
                {"repo": QWEN_REPO, "local_dir": str(QWEN_DIR), "endpoint": endpoint, "seconds": dt},
            )
            return endpoint
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{endpoint}: {exc}")
            print(f"[download] Endpoint failed: {exc}", flush=True)
    raise RuntimeError("Could not download Qwen. Errors:\n" + "\n".join(errors))


def build_smoke_batch(seq_len: int = 512, tokens_per_frame: int = 32, n_queries: int = 16, latent_dim: int = 1024):
    """Construct a [anchors, queries] synthetic physical-like batch with Batch=1.

    Anchors contain prefix frames, gap-frame context, and suffix frames. The 16
    queries are local cells around a seed at two gap frames and are placed at
    the end, matching Stage 2's storage convention.
    """
    if seq_len != tokens_per_frame * 16:
        raise ValueError("Smoke sequence is 16 frames x 32 tokens = 512 tokens.")
    g = torch.Generator().manual_seed(20261227)
    tpf = tokens_per_frame
    T = seq_len // tpf
    natural_time = torch.arange(seq_len) // tpf
    natural_obj = (torch.arange(seq_len) % tpf) % 3
    # Seed cell (row 2, col 4) at frames t0=6 and t0+1=7 (16 nearest cells).
    seed_row, seed_col = 2, 4
    cell_ids = torch.arange(tpf)
    rows = cell_ids // 8
    cols = cell_ids % 8
    dist = (rows - seed_row).float().pow(2) + (cols - seed_col).float().pow(2)
    nearest = torch.argsort(dist)[:8].tolist()
    query_natural = [t * tpf + c for t in (6, 7) for c in nearest]
    query_natural = sorted(query_natural)
    assert len(query_natural) == n_queries
    q_set = set(query_natural)
    anchor_natural = [i for i in range(seq_len) if i not in q_set]
    order = torch.tensor(anchor_natural + query_natural, dtype=torch.long)

    time_ids = natural_time[order].unsqueeze(0)
    object_ids = natural_obj[order].unsqueeze(0)
    edit_mask = torch.zeros((1, seq_len), dtype=torch.bool)
    edit_mask[0, -n_queries:] = True
    role_ids = torch.zeros_like(time_ids)
    role_ids[time_ids < 6] = 0
    role_ids[(time_ids >= 6) & (time_ids < 8)] = 1
    role_ids[time_ids >= 8] = 2

    clean = torch.randn((1, seq_len, latent_dim), generator=g, dtype=torch.float32)
    causal_target = torch.zeros((1, seq_len), dtype=torch.float32)
    causal_target[0, -n_queries:] = 1.0
    # Proxy influence domain: future tokens of two affected object classes.
    affected = (time_ids >= 6) & ((object_ids == 1) | (object_ids == 2))
    causal_target[affected] = 1.0
    # Non-trivial negatives and a few positive anchor tokens.
    future_non_affected = (time_ids >= 8) & ~affected
    causal_target[future_non_affected] = 0.0
    return {
        "clean_latents": clean,
        "edit_mask": edit_mask,
        "time_ids": time_ids,
        "role_ids": role_ids,
        "object_ids": object_ids,
        "causal_target": causal_target,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--max-vram-gb", type=float, default=10.9)
    parser.add_argument("--no-cache-check", action="store_true")
    parser.add_argument("--result-prefix", type=str, default="stage1_smoke", help="output JSON basename without .json")
    args = parser.parse_args()

    print("=" * 80)
    print("Inc-JEPA Stage 1: Environment + QLoRA smoke test")
    print("=" * 80)
    env = collect_environment()
    print(f"Python: {env['python']} | {env['platform']}")
    print(f"HF_HOME: {env['hf_home']}")
    if env.get("gpu"):
        print(f"GPU: {env['gpu']['name']} | {env['gpu']['total_gb']:.2f} GiB | CUDA {env['gpu']['cuda']}")
    else:
        raise RuntimeError("CUDA is not available in this Python environment; cannot start 4-bit QLoRA smoke test.")
    print("Packages:", ", ".join(f"{k}={v}" for k, v in env["packages"].items()))

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False. Install a CUDA torch wheel.")
    # Fail early on CPU-only wheels (CUDA build string lacks '+cu').
    if "+cu" not in torch.__version__:
        raise RuntimeError(f"torch {torch.__version__} is not a CUDA wheel; refusing to run the smoke test.")

    endpoint = None
    if not args.skip_download:
        endpoint = download_qwen(force=args.force_download)
    else:
        if not qwen_is_complete():
            raise RuntimeError(f"--skip-download was set but {QWEN_DIR} is incomplete.")
        endpoint = "existing"
    if args.download_only:
        print("[download-only] done")
        return

    set_cuda_memory_limit(args.max_vram_gb)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    torch.manual_seed(20261227)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    batch = build_smoke_batch(512, 32, 16, 1024)
    device = torch.device("cuda:0")
    batch = {k: v.to(device) for k, v in batch.items()}

    config = IncJEPAConfig(
        llm_path=str(QWEN_DIR),
        latent_dim=1024,
        max_time_steps=64,
        tokens_per_frame=32,
        anchor_dim=256,
        anchor_layers=2,
        query_layers=2,
        lora_r=8,
        lora_alpha=16,
        load_in_4bit=True,
        gradient_checkpointing=True,
        causal_pos_weight=3.0,
        max_vram_gb=args.max_vram_gb,
    )
    print("\n[load] Building 4-bit QLoRA IncrementalJEPAWorldModel ...", flush=True)
    t_load = time.perf_counter()
    model = IncrementalJEPAWorldModel(config)
    model.train()
    load_s = time.perf_counter() - t_load
    print(f"[load] done in {load_s:.1f}s")
    print("[params]", model.parameter_summary())
    print("[memory after load]", cuda_memory_report())

    print("\n[smoke] Forward Batch=1 Seq=512 BF16 ...", flush=True)
    torch.cuda.synchronize()
    t_fwd = time.perf_counter()
    outputs = model(
        batch["clean_latents"],
        batch["edit_mask"],
        batch["time_ids"],
        batch["role_ids"],
        batch["object_ids"],
        return_hidden=False,
    )
    torch.cuda.synchronize()
    fwd_s = time.perf_counter() - t_fwd
    losses = model.compute_loss(outputs, batch["clean_latents"], batch["causal_target"], batch["edit_mask"])
    print(
        f"[smoke] forward={fwd_s*1000:.1f} ms | total={float(losses['loss']):.6f} "
        f"| causal_bce={float(losses['causal_bce']):.6f} | dynamics_smooth_l1={float(losses['dynamics_smooth_l1']):.6f}"
    )
    print("[memory after forward]", cuda_memory_report())

    print("\n[smoke] Backward ...", flush=True)
    torch.cuda.synchronize()
    t_bwd = time.perf_counter()
    losses["loss"].backward()
    torch.cuda.synchronize()
    bwd_s = time.perf_counter() - t_bwd
    print(f"[smoke] backward={bwd_s*1000:.1f} ms")
    print("[memory after backward]", cuda_memory_report())

    grad_report = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            grad_report[name] = None
            continue
        g = param.grad.detach().float()
        grad_report[name] = {
            "norm": float(g.norm().item()),
            "absmax": float(g.abs().max().item()),
            "finite": bool(torch.isfinite(g).all().item()),
        }
    lora_grads = [v for k, v in grad_report.items() if ("lora_A" in k or "lora_B" in k)]
    inc_grads = [v for k, v in grad_report.items() if k.startswith("inc.")]
    print(
        f"[grads] report entries={len(grad_report)} lora_entries={len(lora_grads)} inc_entries={len(inc_grads)} "
        f"lora_nonzero={sum(1 for v in lora_grads if v and v['norm'] > 0)} "
        f"inc_nonzero={sum(1 for v in inc_grads if v and v['norm'] > 0)}"
    )
    missing_lora = [k for k, v in grad_report.items() if ("lora_A" in k or "lora_B" in k) and (v is None or v["norm"] == 0.0)]
    missing_lora_b = [k for k in missing_lora if "lora_B" in k]
    very_first_step_zero_a = [k for k in missing_lora if "lora_A" in k]
    missing_inc = [k for k, v in grad_report.items() if k.startswith("inc.") and (v is None or v["norm"] == 0.0)]
    print(f"[grads] lora missing/zero (first 8): {missing_lora[:8]}")
    print(f"[grads] inc missing/zero (first 8): {missing_inc[:8]}")
    # Standard LoRA initialises lora_B to zero. Consequently lora_A receives
    # exactly zero gradient on the very first backward (dL/dA = B^T dL/dy = 0),
    # while lora_B is non-zero. After the first optimizer step B becomes
    # non-zero and A starts receiving gradients. Requiring B gradients verifies
    # that the low-rank path is connected; we log the expected first-step A
    # zeros rather than treating them as a failure.
    print(f"[grads] first-step zero lora_A tensors (expected due to B=0 init): {len(very_first_step_zero_a)}")
    if missing_lora_b:
        raise RuntimeError(f"Some LoRA-B adapters received no gradient: {missing_lora_b[:8]}")
    if missing_inc:
        raise RuntimeError(f"Some inc modules received no gradient: {missing_inc[:8]}")

    # Cache equivalence check (no gradients, eval mode, deterministic).
    cache_metrics = None
    if not args.no_cache_check:
        print("\n[cache] Checking cached-query forward vs full forward ...", flush=True)
        model.eval()
        with torch.no_grad():
            full = model(
                batch["clean_latents"],
                batch["edit_mask"],
                batch["time_ids"],
                batch["role_ids"],
                batch["object_ids"],
            )
            cache = model.prefill_anchors(
                batch["clean_latents"],
                batch["edit_mask"],
                batch["time_ids"],
                batch["role_ids"],
                batch["object_ids"],
            )
            cached = model.forward_queries_cached(
                batch["clean_latents"],
                cache,
                batch["edit_mask"],
                batch["time_ids"],
                batch["role_ids"],
                batch["object_ids"],
            )
            cached_repeat = model.forward_queries_cached(
                batch["clean_latents"],
                cache,
                batch["edit_mask"],
                batch["time_ids"],
                batch["role_ids"],
                batch["object_ids"],
            )
            diff_logits = (full["causal_logits"].float() - cached["causal_logits"].float()).abs()
            diff_pred = (full["pred_latents"].float() - cached["pred_latents"].float()).abs()
            repeat_logits = (cached["causal_logits"].float() - cached_repeat["causal_logits"].float()).abs()
            repeat_pred = (cached["pred_latents"].float() - cached_repeat["pred_latents"].float()).abs()
            cache_metrics = {
                "max_abs_logit_diff": float(diff_logits.max().item()),
                "mean_abs_logit_diff": float(diff_logits.mean().item()),
                "max_abs_latent_diff": float(diff_pred.max().item()),
                "mean_abs_latent_diff": float(diff_pred.mean().item()),
                "repeat_query_max_abs_logit_diff": float(repeat_logits.max().item()),
                "repeat_query_max_abs_latent_diff": float(repeat_pred.max().item()),
                "anchors": cache["num_anchors"],
                "queries": cache["num_queries"],
            }
        print(f"[cache] {cache_metrics}")
        # bf16 accumulated differences should be small; a broken cache yields O(1) errors.
        if cache_metrics["max_abs_logit_diff"] > 0.08 or cache_metrics["max_abs_latent_diff"] > 0.08:
            raise RuntimeError(f"Cached incremental outputs diverge from full forward: {cache_metrics}")
        if cache_metrics["repeat_query_max_abs_logit_diff"] > 1e-4 or cache_metrics["repeat_query_max_abs_latent_diff"] > 1e-4:
            raise RuntimeError(f"Repeated cached query calls are not stable: {cache_metrics}")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    # Measure one clean fwd+bwd step for peak (after no-grad check reset).
    torch.cuda.reset_peak_memory_stats()
    outputs2 = model(
        batch["clean_latents"],
        batch["edit_mask"],
        batch["time_ids"],
        batch["role_ids"],
        batch["object_ids"],
    )
    losses2 = model.compute_loss(outputs2, batch["clean_latents"], batch["causal_target"], batch["edit_mask"])
    losses2["loss"].backward()
    torch.cuda.synchronize()
    mem = cuda_memory_report()
    print("[peak fwd+bwd]", mem)
    peak_gb = max(mem["peak_allocated_gb"], mem["peak_reserved_gb"])
    if peak_gb >= 11.0:
        raise RuntimeError(f"VRAM peak {peak_gb:.2f} GiB violates the <11 GiB hardware redline.")
    # Process-resident memory from nvidia-smi isn't available on WDDM, but report it.
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        ).strip()
        smi_total_used_mb = float(smi.split(",")[0])
    except Exception:
        smi_total_used_mb = None

    report = {
        "status": "ok",
        "environment": env,
        "download_endpoint": endpoint,
        "model_load_seconds": load_s,
        "config": config.to_dict(),
        "parameter_summary": model.parameter_summary(),
        "smoke": {
            "batch_size": 1,
            "seq_len": 512,
            "dtype": "bfloat16",
            "quantization": "4-bit NF4 double quant (QLoRA)",
            "forward_ms": fwd_s * 1000,
            "backward_ms": bwd_s * 1000,
            "initial_total_loss": float(losses["loss"]),
            "initial_causal_bce": float(losses["causal_bce"]),
            "initial_dynamics_smooth_l1": float(losses["dynamics_smooth_l1"]),
            "gradient_report": {
                "trainable_tensors": len(grad_report),
                "lora_tensors": len(lora_grads),
                "inc_tensors": len(inc_grads),
                "lora_nonzero": sum(1 for v in lora_grads if v and v["norm"] > 0),
                "inc_nonzero": sum(1 for v in inc_grads if v and v["norm"] > 0),
                "lora_missing": missing_lora,
                "lora_A_zero_first_step_expected": len(very_first_step_zero_a),
                "lora_B_missing": missing_lora_b,
                "inc_missing": missing_inc,
            },
            "cache_equivalence": cache_metrics,
            "peak_memory": mem,
            "nvidia_smi_total_used_mb": smi_total_used_mb,
        },
        "disk": project_disk_report(),
    }
    result_path = RESULTS_DIR / f"{args.result_prefix}.json"
    write_json(result_path, report)
    print("\n" + "=" * 80)
    print("STAGE 1 PASSED")
    print(f"Initial loss: {float(losses['loss']):.6f} (BCE {float(losses['causal_bce']):.6f}, SmoothL1 {float(losses['dynamics_smooth_l1']):.6f})")
    print(f"Peak CUDA reserved: {mem['peak_reserved_gb']:.3f} GiB | peak allocated: {mem['peak_allocated_gb']:.3f} GiB (< 11 GiB)")
    print(f"Results: {result_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
