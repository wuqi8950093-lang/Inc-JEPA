"""In-memory gym-pusht frame/latent data for the V4 pixel decoder.

Raw frames are rendered only in RAM for training/validation and are never
written to disk.  The deterministic training/validation seeds are disjoint
from the locked V3 test seeds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_v2_train_pairs():
    path = PROJECT_ROOT / "latent_data" / "pairs_v2.jsonl"
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if p.get("group") == "t32" and p.get("split") == "train":
                rows.append(p)
    rows.sort(key=lambda x: int(x["pair_id"]))
    return rows


def resize_frames_batch(frames_u8: torch.Tensor, size: int = 256) -> torch.Tensor:
    """[B,T,3,96,96] uint8/float -> [B,T,3,size,size] float in [0,1]."""
    x = frames_u8.float() / 255.0
    B, T, C, H, W = x.shape
    x = x.reshape(B * T, C, H, W)
    x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
    return x.reshape(B, T, C, size, size)


def build_pixel_sequences(
    states: List[Dict[str, Any]],
    Ks: List[int],
    T: int = 32,
    device: torch.device | None = None,
    vit_batch: int = 64,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Render trajectories and extract ViT-L/16 pooled latents in RAM."""
    import sys

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from prepare_cascading_data_v3 import (
        SCHEDULE,
        make_instruction_schedule,
        simulate_cumulative,
    )
    from stage2_extract_latents import (
        GRID_H,
        GRID_W,
        LATENT_DIM,
        TOKENS_PER_FRAME,
        Simulator,
        build_vit,
        ensure_vit_weights,
        extract_features_flat,
    )

    if device is None:
        device = torch.device("cuda:0")
    schedule = SCHEDULE[T]
    sim = Simulator()
    frames_list = []
    seq_meta = []
    for si, pair in enumerate(states):
        s0 = np.asarray(pair["initial_state"], dtype=np.float64)
        theta = float(pair["approach_theta"])
        instructions = make_instruction_schedule(si)
        for K in Ks:
            roll = simulate_cumulative(
                sim, s0, theta, T, schedule, instructions, int(K), keep_frames=True
            )
            frames_list.append(roll["frames"])
            seq_meta.append({
                "state_index": si,
                "v2_pair_id": int(pair["pair_id"]),
                "K": int(K),
                "T": T,
                "instructions": instructions,
            })
        if verbose and (si == 0 or (si + 1) % 16 == 0):
            print(f"[pixel-data] simulated state {si+1}/{len(states)}", flush=True)
    sim.close()
    frames = np.stack(frames_list)  # [n_seq,T,96,96,3] uint8
    n_seq, T2, H, W, C = frames.shape
    flat = frames.reshape(n_seq * T2, H, W, C)
    if verbose:
        print(f"[pixel-data] extracting ViT latents for {n_seq*T2} frames", flush=True)
    weights = ensure_vit_weights()
    vit = build_vit(weights, device)
    lat = np.empty((n_seq * T2, TOKENS_PER_FRAME, LATENT_DIM), dtype=np.float16)
    extract_features_flat(vit, flat, lat, device, batch_size=vit_batch)
    del vit, flat
    torch.cuda.empty_cache()
    latents = torch.from_numpy(lat.reshape(n_seq, T2, TOKENS_PER_FRAME, LATENT_DIM))
    frames_t = torch.from_numpy(frames)  # uint8 on CPU
    if verbose:
        print(
            f"[pixel-data] sequences={n_seq} frames={n_seq*T2} "
            f"latent={tuple(latents.shape)} frames={tuple(frames_t.shape)} "
            f"RAM_MB={(frames_t.numel()/1024**2 + latents.numel()*2/1024**2):.1f}",
            flush=True,
        )
    return {"latents": latents, "frames_u8": frames_t, "meta": seq_meta, "T": T}


class PixelClipDataset(torch.utils.data.Dataset):
    """Non-overlapping clips of T_win consecutive frames from each sequence."""

    def __init__(self, data: Dict[str, Any], T_win: int = 4):
        self.latents = data["latents"]
        self.frames = data["frames_u8"]
        self.T = int(data["T"])
        self.T_win = int(T_win)
        self.starts = list(range(0, self.T - T_win + 1, T_win))
        self.num_seq = self.latents.shape[0]
        self.meta = data["meta"]

    def __len__(self):
        return self.num_seq * len(self.starts)

    def get_sequence(self, seq_index: int):
        return self.latents[seq_index].float(), self.frames[seq_index]

    def __getitem__(self, idx: int):
        seq_i = idx // len(self.starts)
        start = self.starts[idx % len(self.starts)]
        lat = self.latents[seq_i, start : start + self.T_win].float()
        frames = self.frames[seq_i, start : start + self.T_win].permute(0, 3, 1, 2).float() / 255.0
        return lat, frames


__all__ = [
    "PixelClipDataset",
    "build_pixel_sequences",
    "load_v2_train_pairs",
    "resize_frames_batch",
]
