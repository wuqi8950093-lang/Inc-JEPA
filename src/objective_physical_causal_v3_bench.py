"""Objective Physical Causal Domain from true latent L2 offset energy.

No propagation halo or object-time label is used.  The domain is defined by
the true normalized-latent squared-L2 offset between a cumulative
counterfactual branch and the simulator no-edit branch, restricted to tokens
after the first edit frame.  The top 10% and bottom 10% of that objective
energy become the strong-change and low-change/static regions, respectively.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def normalized_latents(z: torch.Tensor) -> torch.Tensor:
    return F.normalize(z.float(), dim=-1, eps=1e-6)


def latent_l2_energy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Squared L2 offset in normalized latent space, per token."""
    an = normalized_latents(a)
    bn = normalized_latents(b)
    return ((an - bn) ** 2).sum(dim=-1)


def future_mask(payload: Dict[str, Any], device: torch.device) -> torch.Tensor:
    T = int(payload["T"])
    first_edit = int(payload["schedule_frames"][0].item())
    time_nat = torch.arange(T, device=device).repeat_interleave(32)
    return time_nat > first_edit


def build_objective_thresholds(
    datasets: Dict[int, Tuple[Dict[str, Any], Dict[str, Any], int]],
    q_lo: float = 0.10,
    q_hi: float = 0.90,
) -> Dict[str, Any]:
    """Thresholds from ground-truth test latents only (method-independent)."""
    out = {"version": "v3.0-bench", "q_lo": q_lo, "q_hi": q_hi, "lengths": {}}
    for T, (payload, meta, n_base) in datasets.items():
        seq = T * 32
        device = torch.device("cpu")
        fut = future_mask(payload, device)
        z0 = normalized_latents(payload["latent"][:, 0])  # [n,N,D]
        per_k = {}
        for K in range(1, 9):
            e = latent_l2_energy(payload["latent"][:, K], z0)  # [n,N]
            vals = e[:, fut].reshape(-1).cpu().numpy()
            lo = float(np.quantile(vals, q_lo))
            hi = float(np.quantile(vals, q_hi))
            per_k[str(K)] = {
                "energy_lo": lo,
                "energy_hi": hi,
                "n_future_tokens": int(vals.size),
                "fraction_lo": float((vals <= lo).mean()),
                "fraction_hi": float((vals >= hi).mean()),
                "mean_energy": float(vals.mean()),
            }
        out["lengths"][str(seq)] = {"K": per_k}
    return out


def objective_metrics_one(
    pred_nat: torch.Tensor,
    payload: Dict[str, Any],
    base_index: int,
    K: int,
    thresholds_for_seq: Dict[str, Any],
    first_edit_frame: int | None = None,
) -> Dict[str, Any]:
    """Fidelity on objective strong-change and low-change/static regions."""
    device = pred_nat.device
    z0 = normalized_latents(payload["latent"][base_index, 0].to(device))
    zk = normalized_latents(payload["latent"][base_index, K].to(device))
    energy = latent_l2_energy(zk, z0)
    T = int(payload["T"])
    if first_edit_frame is None:
        first_edit_frame = int(payload["schedule_frames"][0].item())
    time_nat = torch.arange(T, device=device).repeat_interleave(32)
    fut = time_nat > int(first_edit_frame)
    th = thresholds_for_seq[str(K)]
    changed = fut & (energy >= float(th["energy_hi"]))
    static = fut & (energy <= float(th["energy_lo"]))
    pred = pred_nat[0].float()
    out: Dict[str, Any] = {}
    for name, mask, ref in (("changed", changed, zk), ("static", static, z0)):
        cnt = int(mask.sum().item())
        out[f"obj_{name}_tokens"] = cnt
        if cnt > 0:
            p = pred[mask]
            t = ref[mask]
            diff = p - t
            out[f"obj_{name}_cosine"] = float(F.cosine_similarity(p, t, dim=-1).mean().item())
            out[f"obj_{name}_MSE"] = float((diff * diff).mean().item())
        else:
            out[f"obj_{name}_cosine"] = float("nan")
            out[f"obj_{name}_MSE"] = float("nan")
    # All post-first-edit future tokens, independent of any threshold/label.
    all_cnt = int(fut.sum().item())
    out["obj_all_tokens"] = all_cnt
    if all_cnt > 0:
        p = pred[fut]
        t = zk[fut]
        diff = p - t
        out["obj_all_cosine"] = float(F.cosine_similarity(p, t, dim=-1).mean().item())
        out["obj_all_MSE"] = float((diff * diff).mean().item())
    else:
        out["obj_all_cosine"] = float("nan")
        out["obj_all_MSE"] = float("nan")
    out["obj_future_tokens"] = int(fut.sum().item())
    out["obj_mean_energy"] = float(energy[fut].mean().item()) if fut.any() else float("nan")
    return out


def growth_slopes(
    rows: Iterable[Dict[str, Any]], seq_len: int, method: str, key: str, mode: str = "all"
):
    """Linear and log-log error growth slopes across K=1..8."""
    rs = sorted(
        [
            r
            for r in rows
            if int(r["seq_len"]) == seq_len
            and r["method"] == method
            and r.get("mode", "all") == mode
        ],
        key=lambda r: int(r["K"]),
    )
    xs, ys = [], []
    for r in rs:
        v = r.get(key)
        if v is None:
            continue
        v = float(v)
        if np.isfinite(v) and v > 0:
            xs.append(float(r["K"]))
            ys.append(v)
    out = {"n": len(xs), "linear_slope": None, "loglog_exponent": None}
    if len(xs) >= 2:
        out["linear_slope"] = float(np.polyfit(xs, ys, 1)[0])
        out["loglog_exponent"] = float(np.polyfit(np.log(xs), np.log(ys), 1)[0])
    return out


__all__ = [
    "build_objective_thresholds",
    "future_mask",
    "growth_slopes",
    "latent_l2_energy",
    "normalized_latents",
    "objective_metrics_one",
]
