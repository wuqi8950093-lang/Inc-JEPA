"""Toonflow-style interactive local editing with explicit User-Guided Spatial Lock.

At every cascade step the user selects the 12-cell local grid patch around the
interactive intervention.  The cumulative spatial union of all user-selected
cells across the K-step session is the only region allowed to change;
event-triggered sparse refresh candidates outside that user region are
discarded, and every never-selected token is forced to the simulator's
no-edit baseline at each horizon (zero drift by construction).
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from baseline_residual_reuse_v3_bench import cuda_timed


def wall_timed(fn):
    import time

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0, out


def q_cells(qnat: torch.Tensor) -> torch.Tensor:
    return torch.unique(qnat.long() % 32)


def token_mask_from_cells(cells: torch.Tensor, n_tokens: int, device: torch.device) -> torch.Tensor:
    token_cells = torch.arange(n_tokens, device=device) % 32
    return torch.isin(token_cells, cells)


@torch.inference_mode()
def rollout_toonflow_lock(
    model,
    payload: Dict[str, Any],
    base_index: int,
    contexts: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Run K=1..8 user-guided local edits and return states/timings/lock masks."""
    N = int(payload["seq_len"])
    z0 = F.normalize(payload["latent"][base_index, 0].float().to(device), dim=-1, eps=1e-6).unsqueeze(0)
    sc0 = contexts[0]
    init_ms, bank = cuda_timed(
        lambda: model.build_initial_bank(
            z0, sc0["time_nat"], sc0["role_nat"], sc0["obj_nat"], sc0["inst_nat"], sc0["qnat"]
        )
    )
    z_cur = z0
    rows: List[Dict[str, Any]] = []
    cells_union = torch.empty(0, dtype=torch.long, device=device)
    refresh_next = None
    step_times: List[float] = []
    select_times: List[float] = []
    refresh_counts: List[int] = []
    active_counts: List[int] = []
    for s in range(8):
        sc = contexts[s]
        cells_union = torch.unique(torch.cat([cells_union, q_cells(sc["qnat"])]))
        allowed = token_mask_from_cells(cells_union, N, device)
        locked = ~allowed
        if refresh_next is not None and refresh_next.numel() > 0:
            refresh_used = refresh_next[allowed[refresh_next]]
        else:
            refresh_used = refresh_next

        def step_fn():
            return model.forward_step_bank(
                z_cur,
                bank,
                sc["time_nat"],
                sc["role_nat"],
                sc["obj_nat"],
                sc["inst_nat"],
                sc["qnat"],
                refresh_idx=refresh_used,
            )

        ms, out = cuda_timed(step_fn)
        step_times.append(float(ms))
        z_next = out["pred_latents_natural"].float().clone()
        # Explicit user lock: never-selected tokens are exactly the no-edit baseline.
        z_next[:, locked] = z0[:, locked]
        z_cur = z_next
        refresh_counts.append(int(out["num_refreshed"]))
        active_counts.append(int(out["num_active"]))
        if s < 7:
            frac = float(model.v3_p2_settings["refresh_budget_fraction"])
            budget = int(N * frac)
            if int(model.v3_p2_settings.get("refresh_max_tokens", 0)) > 0:
                budget = min(budget, int(model.v3_p2_settings["refresh_max_tokens"]))
            sel_ms, sel = wall_timed(
                lambda: model.select_refresh_tokens_p2(
                    bank.cached_logits,
                    bank.cached_delta,
                    bank.present,
                    sc["q_mask"],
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
        cold = init_ms + warm
        rows.append(
            {
                "K": K,
                "z_state": z_cur.clone(),
                "allowed_mask": allowed,
                "locked_mask": locked,
                "init_ms": float(init_ms),
                "warm_ms": float(warm),
                "cold_ms": float(cold),
                "step_ms": float(ms),
                "refresh_tokens": int(sum(refresh_counts)),
                "refresh_tokens_per_step": float(sum(refresh_counts) / K),
                "active_tokens_per_step": float(sum(active_counts) / K),
                "instruction": int(sc["instruction"]),
            }
        )
    return {"rows": rows, "cells_union": cells_union.cpu().tolist(), "init_ms": float(init_ms)}


__all__ = ["q_cells", "rollout_toonflow_lock", "token_mask_from_cells", "wall_timed"]
