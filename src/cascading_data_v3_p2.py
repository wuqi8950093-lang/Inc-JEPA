"""Phase-2 cascade data loaders and read-only reuse of Phase-1 sample helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import torch

from cascading_data_v3 import (
    build_step_tensors,
    natural_order_masks,
    reordered_to_natural,
    step_order,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASCADE_DIR = PROJECT_ROOT / "latent_data_v3_p2"
TOKENS_PER_FRAME = 32
NUM_STEPS = 8


def cascade_paths(split: str, T: int) -> Tuple[Path, Path]:
    stem = f"cascade_{split}_t{T}_v3_p2"
    return CASCADE_DIR / f"{stem}.pt", CASCADE_DIR / f"{stem}_meta_v3_p2.json"


def load_cascade_meta(split: str, T: int) -> Dict:
    _, meta_path = cascade_paths(split, T)
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing Phase-2 cascade metadata: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_cascade_payload(split: str, T: int) -> Dict:
    data_path, _ = cascade_paths(split, T)
    if not data_path.exists():
        raise FileNotFoundError(f"Missing Phase-2 cascade data: {data_path}")
    return torch.load(data_path, map_location="cpu", weights_only=True)


__all__ = [
    "CASCADE_DIR",
    "NUM_STEPS",
    "build_step_tensors",
    "cascade_paths",
    "load_cascade_meta",
    "load_cascade_payload",
    "natural_order_masks",
    "reordered_to_natural",
    "step_order",
]
