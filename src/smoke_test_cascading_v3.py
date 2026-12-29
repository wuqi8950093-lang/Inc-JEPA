"""Smoke test: V3 bank matches V2 at the first cascade step.

Run with the V2 checkpoint loaded read-only.  This verifies the local KV-bank
semantics before V3 training and never writes to V2 checkpoints.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import (  # noqa: E402
    CHECKPOINT_DIR,
    QWEN_DIR,
    RESULTS_DIR,
    configure_environment,
    write_json,
)

configure_environment()

import torch  # noqa: E402

from cascading_data_v3 import (  # noqa: E402
    build_step_tensors,
    load_cascade_meta,
    load_cascade_payload,
    reordered_to_natural,
)
from model_cascading_v3 import CascadingJEPAV3, DriftBankV3  # noqa: E402
from model_inc_jepa import IncJEPAConfig, cuda_memory_report, set_cuda_memory_limit  # noqa: E402
from eval_cascading_v3 import make_step_context  # noqa: E402


def main():
    set_cuda_memory_limit(10.9)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ckpt = CHECKPOINT_DIR / "checkpoint-best"
    config = IncJEPAConfig.load(ckpt / "config.json")
    config.llm_path = str(QWEN_DIR)
    config.gradient_checkpointing = False
    model = CascadingJEPAV3(config)
    model.load_checkpoint(ckpt)
    model.eval()
    payload = load_cascade_payload("eval", 32)
    meta = load_cascade_meta("eval", 32)
    samp = build_step_tensors(payload, meta, 0, 0)
    keys = ("orig", "edit_mask", "time_ids", "role_ids", "object_ids", "instruction_ids")
    b = {k: samp[k].to(device) for k in keys}
    with torch.inference_mode():
        out_full = model(
            b["orig"], b["edit_mask"], b["time_ids"], b["role_ids"], b["object_ids"], b["instruction_ids"]
        )
        cache = model.prefill_anchors(
            b["orig"], b["edit_mask"], b["time_ids"], b["role_ids"], b["object_ids"], b["instruction_ids"]
        )
        out_cache = model.forward_queries_cached(
            b["orig"], cache, b["edit_mask"], b["time_ids"], b["role_ids"], b["object_ids"], b["instruction_ids"]
        )
        nat = payload["latent"][0, 0].float().to(device).unsqueeze(0)
        sc = make_step_context(payload, meta, 0, 0, device)
        qnat = sc["qnat"]
        bank = model.build_initial_bank(
            nat, sc["time_nat"], sc["role_nat"], sc["obj_nat"], sc["inst_nat"], qnat,
        )
        out_bank = model.forward_step_bank(
            nat, bank, sc["time_nat"], sc["role_nat"], sc["obj_nat"], sc["inst_nat"], qnat, refresh_idx=None,
        )
    order = samp["order"].to(device)
    full_nat = reordered_to_natural(out_full["pred_latents"], order, samp["seq_len"])
    cache_nat = reordered_to_natural(out_cache["pred_latents"], order, samp["seq_len"])
    full_logits = reordered_to_natural(out_full["causal_logits"], order, samp["seq_len"])
    diff_full = float((full_nat.float() - out_bank["pred_latents_natural"].float()).abs().max().item())
    diff_cache = float((cache_nat.float() - out_bank["pred_latents_natural"].float()).abs().max().item())
    diff_logits = float((full_logits.float() - out_bank["causal_logits_natural"].float()).abs().max().item())
    qmask = torch.zeros(samp["seq_len"], dtype=torch.bool, device=device)
    qmask[qnat] = True
    p_full = full_nat[0].float()
    p_bank = out_bank["pred_latents_natural"][0].float()
    l_full = full_logits[0].float()
    l_bank = out_bank["causal_logits_natural"][0].float()
    kdiff = []
    for k1, (k2, v2) in zip(bank.keys, cache["past_layers"]):
        kdiff.append(float((k1[:, :, : k2.shape[2]].float() - k2.float()).abs().max().item()))
    result = {
        "status": "ok",
        "version": "v3.0",
        "v2_checkpoint_read_only": str(ckpt),
        "load_seconds": time.perf_counter() - t0,
        "max_abs_diff_bank_vs_v2_full_natural": diff_full,
        "max_abs_diff_bank_vs_v2_cached_reordered": diff_cache,
        "max_abs_diff_logits": diff_logits,
        "max_abs_diff_pred_query": float((p_full[qmask] - p_bank[qmask]).abs().max().item()),
        "max_abs_diff_pred_anchor": float((p_full[~qmask] - p_bank[~qmask]).abs().max().item()),
        "max_abs_diff_logits_query": float((l_full[qmask] - l_bank[qmask]).abs().max().item()),
        "max_abs_diff_logits_anchor": float((l_full[~qmask] - l_bank[~qmask]).abs().max().item()),
        "max_abs_diff_initial_bank_kv_vs_v2_prefill": max(kdiff),
        "bank_rows_after_step1": int(bank.idx.numel()),
        "peak_memory": cuda_memory_report(),
    }
    out_path = RESULTS_DIR / "smoke_cascading_v3.json"
    write_json(out_path, result)
    print(result)
    if diff_full > 0.01 or diff_logits > 0.1:
        raise RuntimeError(f"V3 bank equivalence failed: pred_diff={diff_full}, logit_diff={diff_logits}")
    print(f"SMOKE V3 OK -> {out_path}")


if __name__ == "__main__":
    main()
