"""Data helpers for the V3.0 cumulative cascading benchmark and training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASCADE_DIR = PROJECT_ROOT / "latent_data_v3"
TOKENS_PER_FRAME = 32
NUM_STEPS = 8


def cascade_paths(split: str, T: int) -> Tuple[Path, Path]:
    name = f"{split}_t{T}"
    data = CASCADE_DIR / f"cascade_{name}_v3.pt"
    meta = CASCADE_DIR / f"cascade_{name}_meta_v3.json"
    return data, meta


def load_cascade_meta(split: str, T: int) -> Dict[str, Any]:
    _, meta_path = cascade_paths(split, T)
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing V3 cascade metadata: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_cascade_payload(split: str, T: int) -> Dict[str, Any]:
    data_path, _ = cascade_paths(split, T)
    if not data_path.exists():
        raise FileNotFoundError(f"Missing V3 cascade data: {data_path}")
    return torch.load(data_path, map_location="cpu", weights_only=True)


def step_order(N: int, qnat) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return [anchors, queries] order, anchor indices, and query indices."""
    q = torch.as_tensor(list(qnat), dtype=torch.long)
    if q.numel() == 0:
        raise ValueError("A cascading step needs a non-empty query set.")
    is_q = torch.zeros(N, dtype=torch.bool)
    is_q[q] = True
    a = (~is_q).nonzero(as_tuple=False).squeeze(-1)
    return torch.cat([a, q]), a, q


def build_step_tensors(
    payload: Dict[str, Any],
    meta: Dict[str, Any],
    base_index: int,
    step_index: int,
    z_in_override: torch.Tensor | None = None,
) -> Dict[str, Any]:
    """Create one V2-format training sample for transition K=step -> step+1.

    ``step_index`` is zero-based: zero means the first intervention (K=1),
    with input trajectory 0 and target trajectory 1.
    """
    T = int(payload["T"])
    N = int(payload["seq_len"])
    if not (0 <= step_index < NUM_STEPS):
        raise IndexError(f"step_index must be in [0,{NUM_STEPS - 1}], got {step_index}")
    base_meta = meta["base"][base_index]
    step = meta["steps"][base_index][step_index]
    edit_frame = int(step["edit_frame"])
    instruction = int(step["instruction"])
    qnat = [int(x) for x in step["query_natural"]]
    order, _, q_idx = step_order(N, qnat)
    z_in = payload["latent"][base_index, step_index] if z_in_override is None else z_in_override
    z_out = payload["latent"][base_index, step_index + 1]
    objects_in = payload["objects"][base_index, step_index]
    causal_nat = payload["causal_targets"][base_index, step_index]
    time_nat = torch.arange(T, dtype=torch.int16).repeat_interleave(TOKENS_PER_FRAME)
    role_nat = torch.where(
        time_nat < edit_frame,
        torch.zeros_like(time_nat),
        torch.where(time_nat == edit_frame, torch.ones_like(time_nat), torch.full_like(time_nat, 2)),
    ).to(torch.int8)
    time_ids = time_nat[order]
    role_ids = role_nat[order]
    object_ids = objects_in[order].to(torch.uint8)
    causal = causal_nat[order].to(torch.bool)
    edit_mask = torch.zeros((1, N), dtype=torch.bool)
    edit_mask[0, -q_idx.numel() :] = True
    return {
        "orig": z_in[order].unsqueeze(0).to(torch.float16),
        "target": z_out[order].unsqueeze(0).to(torch.float16),
        "edit_mask": edit_mask,
        "causal_target": causal.unsqueeze(0),
        "time_ids": time_ids.unsqueeze(0),
        "role_ids": role_ids.unsqueeze(0),
        "object_ids": object_ids.unsqueeze(0),
        "instruction_ids": torch.full((1, N), instruction, dtype=torch.uint8),
        "order": order,
        "q_idx": q_idx,
        "qnat": qnat,
        "edit_frame": edit_frame,
        "instruction": instruction,
        "branch": step["branch"],
        "seq_len": N,
        "T": T,
        "base_index": base_index,
        "step_index": step_index,
        "step": step_index + 1,
    }


def natural_order_masks(
    payload: Dict[str, Any],
    meta: Dict[str, Any],
    base_index: int,
    step_index: int,
) -> Dict[str, torch.Tensor]:
    """Natural-order query/future-causal/background masks for step metrics."""
    T = int(payload["T"])
    N = int(payload["seq_len"])
    step = meta["steps"][base_index][step_index]
    edit_frame = int(step["edit_frame"])
    qnat = [int(x) for x in step["query_natural"]]
    query = torch.zeros(N, dtype=torch.bool)
    query[torch.tensor(qnat, dtype=torch.long)] = True
    causal = payload["causal_targets"][base_index, step_index].bool()
    time_nat = torch.arange(T).repeat_interleave(TOKENS_PER_FRAME)
    future = time_nat > edit_frame
    return {
        "query": query,
        "future_causal": causal & future,
        "future_background": (~causal) & future,
        "time_nat": time_nat,
        "edit_frame": torch.tensor(edit_frame, dtype=torch.long),
    }


def reordered_to_natural(values: torch.Tensor, order: torch.Tensor, N: int) -> torch.Tensor:
    """Invert the [anchors, queries] permutation exactly (no approximation)."""
    if values.ndim < 2:
        raise ValueError("values must have shape [1, N] or [1, N, D]")
    out_shape = (N,) + tuple(values.shape[2:])
    out = torch.empty(out_shape, dtype=values.dtype, device=values.device)
    out[order.to(values.device)] = values[0]
    return out.unsqueeze(0).contiguous()
