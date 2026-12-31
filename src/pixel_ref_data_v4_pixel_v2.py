"""Reference-frame datasets for the V4.0-v2 residual decoder.

Each sample is a clip from the cumulative-edit trajectory K together with the
same time range from the un-edited K=0 trajectory of the same initial state.
All frames and ViT latents are produced in RAM only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch

from pixel_data_v4_pixel import build_pixel_sequences, load_v2_train_pairs


def build_reference_sequences(
    states: List[Dict[str, Any]],
    Ks: List[int],
    T: int = 32,
    device: torch.device | None = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Build K=0.. target pairs; requires 0 in Ks for the reference sequence."""
    Ks = list(dict.fromkeys(int(k) for k in Ks))
    if 0 not in Ks:
        raise ValueError("Reference dataset requires K=0 in Ks")
    data = build_pixel_sequences(
        states, Ks, T=T, device=device, verbose=verbose
    )
    meta = data["meta"]
    lookup = {(int(m["state_index"]), int(m["K"])): i for i, m in enumerate(meta)}
    orig_index = []
    for i, m in enumerate(meta):
        si = int(m["state_index"])
        k = int(m["K"])
        if (si, 0) not in lookup:
            raise KeyError(f"Missing K=0 reference for state {si} K={k}")
        orig_index.append(lookup[(si, 0)])
    data = dict(data)
    data["orig_index"] = orig_index
    data["Ks"] = Ks
    return data


class ReferenceClipDataset(torch.utils.data.Dataset):
    """Non-overlapping clips with (z_pred, z_orig, I_orig, I_gt) tuples."""

    def __init__(self, data: Dict[str, Any], T_win: int = 4):
        self.latents = data["latents"]
        self.frames = data["frames_u8"]
        self.T = int(data["T"])
        self.T_win = int(T_win)
        self.starts = list(range(0, self.T - self.T_win + 1, self.T_win))
        self.num_seq = self.latents.shape[0]
        self.meta = data["meta"]
        self.orig_index = data["orig_index"]
        self.Ks = data.get("Ks", [])

    def __len__(self):
        return self.num_seq * len(self.starts)

    def __getitem__(self, idx: int):
        seq_i = idx // len(self.starts)
        start = self.starts[idx % len(self.starts)]
        orig_i = int(self.orig_index[seq_i])
        lat_pred = self.latents[seq_i, start : start + self.T_win].float()
        lat_orig = self.latents[orig_i, start : start + self.T_win].float()
        gt_u8 = self.frames[seq_i, start : start + self.T_win]
        orig_u8 = self.frames[orig_i, start : start + self.T_win]
        target = gt_u8.permute(0, 3, 1, 2).float() / 255.0
        orig = orig_u8.permute(0, 3, 1, 2).float() / 255.0
        m = self.meta[seq_i]
        return (
            lat_pred,
            lat_orig,
            orig,
            target,
            int(m["state_index"]),
            int(m["K"]),
        )


__all__ = [
    "ReferenceClipDataset",
    "build_reference_sequences",
    "load_v2_train_pairs",
]
