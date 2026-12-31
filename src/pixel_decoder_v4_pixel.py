"""Lightweight spatio-temporal latent-to-pixel decoder for Inc-JEPA V4.

The frozen ViT-L/16 latent has 32 pooled tokens (4x8 grid, 1024-D).  This
decoder uses a temporal residual mixer at low resolution, a high-capacity 2D
residual stack at 4x8, progressive 2x upsampling, and a parallel high-frequency
detail fusion branch.  Output is a 256x256 RGB frame sequence.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(channels: int) -> nn.GroupNorm:
    groups = 8
    while channels % groups != 0 and groups > 1:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class ResBlock2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = _gn(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = _gn(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        y = self.act(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return self.act(x + y)


class TemporalResidual(nn.Module):
    """Factorised 3D temporal mixing at the 4x8 latent resolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, (3, 1, 1), padding=(1, 0, 0))
        self.norm1 = _gn(channels)
        self.conv2 = nn.Conv3d(channels, channels, (3, 1, 1), padding=(1, 0, 0))
        self.norm2 = _gn(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        # x: [B,C,T,H,W]
        y = self.act(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return self.act(x + y)


class UpStage(nn.Module):
    def __init__(self, cin: int, cout: int, nblocks: int = 1):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.proj = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            _gn(cout),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResBlock2D(cout) for _ in range(nblocks)])

    def forward(self, x):
        return self.blocks(self.proj(self.up(x)))


class SpatioTemporalPixelDecoder(nn.Module):
    def __init__(
        self,
        latent_dim: int = 1024,
        base_channels: int = 384,
        lowres_blocks: int = 7,
        output_size: int = 256,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        self.output_size = output_size
        self.latent_norm = nn.LayerNorm(latent_dim)
        self.stem = nn.Conv2d(latent_dim, base_channels, 1)
        self.temporal = TemporalResidual(base_channels)
        self.lowres = nn.Sequential(*[ResBlock2D(base_channels) for _ in range(lowres_blocks)])
        self.up1 = UpStage(base_channels, 256, 2)  # 4x8 -> 8x16
        self.up2 = UpStage(256, 192, 2)           # 8x16 -> 16x32
        self.up3 = UpStage(192, 128, 2)           # 16x32 -> 32x64
        # Parallel high-frequency detail branch from the 16x32 feature map.
        self.hf_proj = nn.Sequential(
            nn.Conv2d(192, 64, 1),
            nn.Upsample(size=(64, 128), mode="bilinear", align_corners=False),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.up4 = UpStage(128, 64, 1)            # 32x64 -> 64x128
        self.up5 = UpStage(64, 32, 1)             # 64x128 -> 128x256
        self.up6 = UpStage(32, 16, 0)             # 128x256 -> 256x256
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

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """latents [B,T,32,1024] -> frames [B,T,3,256,256] in [0,1]."""
        if latents.ndim != 4 or latents.shape[2] != 32:
            raise ValueError(f"Expected latents [B,T,32,1024], got {tuple(latents.shape)}")
        B, T, L, D = latents.shape
        x = self.latent_norm(latents.float())
        x = x.reshape(B * T, L, D).transpose(1, 2).reshape(B * T, D, 4, 8)
        h = self.stem(x)
        C = h.shape[1]
        h3 = h.reshape(B, T, C, 4, 8).permute(0, 2, 1, 3, 4)
        h3 = self.temporal(h3)
        h = h3.permute(0, 2, 1, 3, 4).reshape(B * T, C, 4, 8)
        h = self.lowres(h)
        h = self.up1(h)
        h = self.up2(h)
        hf = self.hf_proj(h)
        h = self.up3(h)
        h = self.up4(h)
        h = h + hf
        h = self.up5(h)
        h = self.up6(h)
        out = self.head(h)
        if out.shape[-2:] != (self.output_size, self.output_size):
            out = F.interpolate(out, size=(self.output_size, self.output_size), mode="bilinear", align_corners=False)
        return torch.sigmoid(out).reshape(B, T, 3, self.output_size, self.output_size)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _luma_gradients(img: torch.Tensor):
    # img [N,3,H,W] in [0,1]; use a fixed luminance weighting
    y = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    gx = F.pad(y[..., :, 1:] - y[..., :, :-1], (0, 1, 0, 0))
    gy = F.pad(y[..., 1:, :] - y[..., :-1, :], (0, 0, 0, 1))
    return gx, gy


def multi_scale_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Multi-scale luminance-gradient + Laplacian-like detail loss."""
    B, T, C, H, W = pred.shape
    p = pred.reshape(B * T, C, H, W)
    y = target.reshape(B * T, C, H, W)
    out = pred.new_tensor(0.0)
    weight = 0.0
    for s, w in ((1.0, 1.0), (0.5, 0.7), (0.25, 0.4)):
        if s != 1.0:
            ps = F.interpolate(p, scale_factor=s, mode="bilinear", align_corners=False)
            ys = F.interpolate(y, scale_factor=s, mode="bilinear", align_corners=False)
        else:
            ps, ys = p, y
        pgx, pgy = _luma_gradients(ps)
        ygx, ygy = _luma_gradients(ys)
        out = out + w * (F.l1_loss(pgx, ygx) + F.l1_loss(pgy, ygy))
        # Laplacian-like local curvature (second differences)
        p_lap = F.avg_pool2d(ps, 3, stride=1, padding=1) - ps
        y_lap = F.avg_pool2d(ys, 3, stride=1, padding=1) - ys
        out = out + 0.5 * w * F.l1_loss(p_lap, y_lap)
        weight += 1.5 * w
    return out / max(weight, 1.0)


def temporal_flicker_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match consecutive-frame changes; penalise non-smooth background flicker."""
    if pred.shape[1] < 2:
        return pred.new_tensor(0.0)
    pd = pred[:, 1:] - pred[:, :-1]
    td = target[:, 1:] - target[:, :-1]
    return F.l1_loss(pd, td)


def psnr_torch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = ((pred - target) ** 2).mean(dim=(-3, -2, -1))
    return -10.0 * torch.log10(mse.clamp_min(1e-12))


def _gaussian_window(window_size: int, sigma: float, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).to(dtype=device_dtype(dtype))


def device_dtype(dtype):
    return dtype


def ssim_map(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5):
    """SSIM map for [N,3,H,W] tensors in [0,1]."""
    if pred.ndim != 4:
        raise ValueError("ssim_map expects [N,3,H,W]")
    N, C, H, W = pred.shape
    win = _gaussian_window(window_size, sigma, pred.device, torch.float32)[None, None]
    win = win.expand(C, 1, window_size, window_size)
    mu_p = F.conv2d(pred.float(), win, padding=window_size // 2, groups=C)
    mu_t = F.conv2d(target.float(), win, padding=window_size // 2, groups=C)
    mu_p2, mu_t2, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t
    sig_p = F.conv2d(pred.float() * pred.float(), win, padding=window_size // 2, groups=C) - mu_p2
    sig_t = F.conv2d(target.float() * target.float(), win, padding=window_size // 2, groups=C) - mu_t2
    sig_pt = F.conv2d(pred.float() * target.float(), win, padding=window_size // 2, groups=C) - mu_pt
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_pt + c1) * (2 * sig_pt + c2)) / (
        (mu_p2 + mu_t2 + c1) * (sig_p + sig_t + c2) + 1e-12
    )


def ssim_torch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ssim_map(pred, target).mean(dim=(1, 2, 3))


__all__ = [
    "SpatioTemporalPixelDecoder",
    "multi_scale_gradient_loss",
    "parameter_count",
    "psnr_torch",
    "ssim_map",
    "ssim_torch",
    "temporal_flicker_loss",
]
