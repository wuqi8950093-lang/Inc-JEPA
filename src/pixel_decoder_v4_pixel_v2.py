"""Reference-conditioned residual pixel decoder for Inc-JEPA V4.0-v2.

The original unedited frame I_orig is always available in video editing.  This
decoder therefore predicts a residual ``Delta_I`` from

    (z_pred - z_orig, z_pred, I_orig)

and returns ``clamp(I_orig + Delta_I, 0, 1)``.  A light 3-layer convolutional
reference encoder extracts high-resolution spatial features at 256x256,
128x128 and 64x64; these features are fed as skip connections into the
progressive latent-to-pixel decoder.  The latent path uses the V3 unit-sphere
state space for both z_orig and z_pred, so training and closed-loop inference
share exactly the same conditioning.

Low-resolution temporal mixing is always evaluated for the entire clip, while
the expensive high-resolution reference encoder and decoder run only for
frames selected by ``active_mask``.  This makes active-step sparse decoding
exact: frames whose latent state did not change are not decoded again and can
reuse the original or previously decoded frame buffer.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pixel_decoder_v4_pixel import ResBlock2D, UpStage, _gn


def normalize_latents(z: torch.Tensor) -> torch.Tensor:
    return F.normalize(z.float(), dim=-1, eps=1e-6)


class ReferenceEncoder3(nn.Module):
    """Three spatial conv layers with three multi-scale skip outputs."""

    def __init__(self, base: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(3, base, 3, padding=1)
        self.norm1 = _gn(base)
        self.conv2 = nn.Conv2d(base, base * 2, 4, stride=2, padding=1)
        self.norm2 = _gn(base * 2)
        self.conv3 = nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1)
        self.norm3 = _gn(base * 4)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor):
        f1 = self.act(self.norm1(self.conv1(x)))      # 256x256, base
        f2 = self.act(self.norm2(self.conv2(f1)))     # 128x128, 2*base
        f3 = self.act(self.norm3(self.conv3(f2)))     # 64x64, 4*base
        return f1, f2, f3


class TemporalResidualV2(nn.Module):
    """Factorised temporal convolution at the 4x8 latent grid.

    GroupNorm is applied per frame (not over the time axis): this keeps the
    temporal receptive field local (radius 2) so a latent change at frame t
    cannot perturb the low-resolution features of every other frame.  That
    locality is what makes active-step frame reuse exact for the pixel path.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, (3, 1, 1), padding=(1, 0, 0))
        self.norm1 = _gn(channels)
        self.conv2 = nn.Conv3d(channels, channels, (3, 1, 1), padding=(1, 0, 0))
        self.norm2 = _gn(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, H, W = x.shape

        def per_frame_norm(norm, z):
            z = z.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
            z = norm(z)
            return z.reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4)

        y = self.act(per_frame_norm(self.norm1, self.conv1(x)))
        y = per_frame_norm(self.norm2, self.conv2(y))
        return self.act(x + y)


class RefSkipFuse(nn.Module):
    """Concatenate upsampled decoder features with a reference skip and fuse."""

    def __init__(self, cin: int, cref: int, cout: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(cin + cref, cout, 3, padding=1),
            _gn(cout),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, ref_feat: torch.Tensor, size) -> torch.Tensor:
        ref_feat = F.interpolate(
            ref_feat, size=size, mode="bilinear", align_corners=False
        )
        return self.fuse(torch.cat([x, ref_feat], dim=1))


class ReferenceConditionedResidualDecoder(nn.Module):
    """Latent-delta + reference frame -> residual image, ~25M parameters."""

    def __init__(
        self,
        latent_dim: int = 1024,
        base_channels: int = 256,
        lowres_blocks: int = 2,
        ref_base: int = 32,
        output_size: int = 256,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        self.output_size = output_size
        self.latent_in_norm = nn.LayerNorm(2 * latent_dim)
        self.latent_proj = nn.Sequential(
            nn.Linear(2 * latent_dim, 512),
            nn.SiLU(inplace=True),
            nn.Linear(512, base_channels),
        )
        self.lowres = nn.Sequential(
            *[ResBlock2D(base_channels) for _ in range(lowres_blocks)]
        )
        self.temporal = TemporalResidualV2(base_channels)
        self.ref_encoder = ReferenceEncoder3(base=ref_base)
        self.up1 = UpStage(base_channels, 256, 2)
        self.up2 = UpStage(256, 192, 2)
        self.up3 = UpStage(192, 128, 2)
        self.up4 = UpStage(128, 64, 1)
        self.up5 = UpStage(64, 32, 1)
        self.up6 = UpStage(32, 16, 0)
        self.fuse3 = RefSkipFuse(128, ref_base * 4, 128)
        self.fuse4 = RefSkipFuse(64, ref_base * 4, 64)
        self.fuse5 = RefSkipFuse(32, ref_base * 2, 32)
        self.fuse6 = RefSkipFuse(16, ref_base, 16)
        self.head = nn.Conv2d(16, 3, 3, padding=1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Start from the identity mapping I_orig + 0; the head receives
        # gradients on the first step and the residual path starts learning.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def lowres_features(self, z_pred: torch.Tensor, z_orig: torch.Tensor) -> torch.Tensor:
        """Return [B,T,base,4,8] features for all frames (cheap latent path)."""
        if z_pred.ndim != 4 or z_pred.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected z [B,T,32,1024], got {tuple(z_pred.shape)}")
        if z_orig.shape != z_pred.shape:
            raise ValueError(f"z_orig shape {tuple(z_orig.shape)} != z_pred {tuple(z_pred.shape)}")
        zp = normalize_latents(z_pred)
        zo = normalize_latents(z_orig)
        delta = zp - zo
        x = torch.cat([delta, zp], dim=-1)
        x = self.latent_in_norm(x)
        B, T, L, _ = x.shape
        h = self.latent_proj(x).reshape(B * T, L, self.base_channels)
        h = h.transpose(1, 2).reshape(B * T, self.base_channels, 4, 8)
        h = self.lowres(h)
        h = h.reshape(B, T, self.base_channels, 4, 8).permute(0, 2, 1, 3, 4)
        h = self.temporal(h)
        return h.permute(0, 2, 1, 3, 4)

    def decode_frames(
        self,
        lowres: torch.Tensor,
        ref_frames: torch.Tensor,
        indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode selected flattened frame indices; returns (frames, indices)."""
        B, T, C, _, _ = lowres.shape
        flat_h = lowres.reshape(B * T, C, 4, 8)
        flat_ref = ref_frames.reshape(B * T, 3, ref_frames.shape[-2], ref_frames.shape[-1])
        if flat_ref.shape[-2:] != (256, 256):
            flat_ref = F.interpolate(
                flat_ref, size=(256, 256), mode="bicubic", align_corners=False
            )
        flat_ref = flat_ref.contiguous()
        if indices is None:
            indices = torch.arange(B * T, device=lowres.device, dtype=torch.long)
        else:
            indices = indices.to(lowres.device, dtype=torch.long)
        h = flat_h.index_select(0, indices)
        ref = flat_ref.index_select(0, indices)
        f1, f2, f3 = self.ref_encoder(ref)
        h = self.up1(h)
        h = self.up2(h)
        h = self.up3(h)
        h = self.fuse3(h, f3, (32, 64))
        h = self.up4(h)
        h = self.fuse4(h, f3, (64, 128))
        h = self.up5(h)
        h = self.fuse5(h, f2, (128, 256))
        h = self.up6(h)
        # The 4x8 latent grid upsamples to 256x512 at this stage; fuse the
        # full-resolution reference skip there, then resize the residual to
        # the square output resolution used by the training targets.
        h = self.fuse6(h, f1, (256, 512))
        residual = torch.tanh(self.head(h))
        if residual.shape[-2:] != (self.output_size, self.output_size):
            residual = F.interpolate(
                residual, size=(self.output_size, self.output_size),
                mode="bilinear", align_corners=False,
            )
        out = (ref + residual).clamp(0.0, 1.0)
        return out, indices

    def forward(
        self,
        z_pred: torch.Tensor,
        z_orig: torch.Tensor,
        ref_frames: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        frame_chunk: int = 0,
    ) -> dict:
        """If active_mask is None, return all frames; else only active frames.

        lowres_features is always computed for the whole clip, but the costly
        reference encoder and 256x256 decoder run only on active frames.
        """
        lowres = self.lowres_features(z_pred, z_orig)
        if active_mask is None:
            B, T = z_pred.shape[0], z_pred.shape[1]
            indices = torch.arange(B * T, device=lowres.device, dtype=torch.long)
            outs = []
            step = int(frame_chunk) if frame_chunk and frame_chunk > 0 else indices.numel()
            for start in range(0, indices.numel(), max(step, 1)):
                out_chunk, _ = self.decode_frames(
                    lowres, ref_frames, indices[start : start + step]
                )
                outs.append(out_chunk)
            out = torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]
            return {"frames": out.reshape(B, T, 3, 256, 256), "indices": indices,
                    "lowres": lowres}
        mask = active_mask.reshape(-1).bool()
        indices = mask.nonzero(as_tuple=False).squeeze(-1)
        if indices.numel() == 0:
            return {
                "frames": lowres.new_empty((0, 3, self.output_size, self.output_size)),
                "indices": indices,
                "mask": mask,
                "lowres": lowres,
            }
        if frame_chunk and frame_chunk > 0 and indices.numel() > frame_chunk:
            outs = []
            for start in range(0, indices.numel(), frame_chunk):
                out_chunk, _ = self.decode_frames(
                    lowres, ref_frames, indices[start : start + frame_chunk]
                )
                outs.append(out_chunk)
            out = torch.cat(outs, dim=0)
        else:
            out, _ = self.decode_frames(lowres, ref_frames, indices)
        return {"frames": out, "indices": indices, "mask": mask,
                "lowres": lowres}


def reference_residual_metrics(pred: torch.Tensor, target: torch.Tensor, orig: torch.Tensor):
    """Validation metrics with explicit copy-original baseline.

    ``pred/target/orig`` are [B,T,3,H,W] in [0,1].
    """
    p = pred.float()
    t = target.float()
    o = orig.float()
    mse = (p - t).pow(2).mean(dim=(-3, -2, -1))
    psnr = -10.0 * torch.log10(mse.clamp_min(1e-12))
    # Pixel-change mask from the true counterfactual, not from prediction.
    change = (t - o).abs().mean(dim=2, keepdim=True) > 0.01
    # Keep only frames with at least one changed pixel for changed-region stats.
    frame_has_change = change.flatten(2).any(dim=-1)  # [B,T,1]
    if change.any():
        diff = (p - t).abs()
        changed_l1 = (diff * change).sum() / (change.sum() * 3).clamp_min(1)
        base_diff = (o - t).abs()
        base_changed_l1 = (base_diff * change).sum() / (change.sum() * 3).clamp_min(1)
        # PSNR over changed pixels only, per frame, then average over frames
        mse_changed = (((p - t) ** 2) * change).sum(dim=(2, 3, 4)) / (
            change.sum(dim=(2, 3, 4)) * 3
        ).clamp_min(1)
        psnr_changed = -10.0 * torch.log10(mse_changed.clamp_min(1e-12))
        base_mse_changed = (((o - t) ** 2) * change).sum(dim=(2, 3, 4)) / (
            change.sum(dim=(2, 3, 4)) * 3
        ).clamp_min(1)
        base_psnr_changed = -10.0 * torch.log10(base_mse_changed.clamp_min(1e-12))
        valid = frame_has_change.reshape(-1).bool()
        changed_psnr = float(psnr_changed.reshape(-1)[valid].mean().item()) if valid.any() else float("nan")
        base_changed_psnr = float(base_psnr_changed.reshape(-1)[valid].mean().item()) if valid.any() else float("nan")
    else:
        changed_l1 = base_changed_l1 = changed_psnr = base_changed_psnr = float("nan")
    return {
        "full_psnr": float(psnr.mean().item()),
        "full_psnr_frames": psnr,
        "full_l1": float((p - t).abs().mean().item()),
        "copy_full_psnr": float((-10.0 * torch.log10((o - t).pow(2).mean(dim=(-3, -2, -1)).clamp_min(1e-12))).mean().item()),
        "changed_pixels": int(change.sum().item()),
        "changed_l1": float(changed_l1),
        "copy_changed_l1": float(base_changed_l1),
        "changed_psnr": changed_psnr,
        "copy_changed_psnr": base_changed_psnr,
    }


__all__ = [
    "ReferenceConditionedResidualDecoder",
    "ReferenceEncoder3",
    "normalize_latents",
    "reference_residual_metrics",
]
