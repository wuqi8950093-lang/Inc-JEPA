"""Locked-test pixel decoding diagnostics for Inc-JEPA V4.

Checks (a) that the locked-test latent targets and the re-rendered true frames
are aligned, and (b) whether the decoder is stable between raw ViT pooled
latents (used for training) and the unit-normalized latent space used by the
V3 incremental world model.  Also reports native-96 vs bicubic-256 PSNR.

All raw frames stay in RAM.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import configure_environment  # noqa: E402

configure_environment()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from eval_pixel_closed_loop_v4_pixel import (  # noqa: E402
    build_gt_frames,
    edit_pixel_mask,
    frames_to_256,
)
from cascading_data_v3 import load_cascade_meta, load_cascade_payload  # noqa: E402
from pixel_decoder_v4_pixel import (  # noqa: E402
    SpatioTemporalPixelDecoder,
    parameter_count,
    psnr_torch,
    ssim_map,
)


def full_psnr_ssim(pred, true):
    p = pred[0].float()
    t = true[0].float()
    mse = float((p - t).pow(2).mean().item())
    psnr = -10.0 * torch.log10(torch.tensor(max(mse, 1e-12))).item()
    ssim = float(ssim_map(p, t).mean().item())
    return psnr, ssim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--length", type=int, default=32)
    ap.add_argument("--states", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--Ks", nargs="+", type=int, default=[0, 1, 2, 4, 8])
    args = ap.parse_args()
    device = torch.device("cuda:0")
    T = args.length
    payload = load_cascade_payload("eval", T)
    meta = load_cascade_meta("eval", T)
    gt_all = build_gt_frames(payload, meta, T)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    model = SpatioTemporalPixelDecoder(
        latent_dim=1024,
        base_channels=int(cfg.get("base_channels", 384)),
        lowres_blocks=int(cfg.get("lowres_blocks", 7)),
        output_size=256,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    print(f"[ckpt] params={parameter_count(model):,} val_psnr={ckpt.get('val_psnr')} val_ssim={ckpt.get('val_ssim')}", flush=True)
    print("[note] raw = payload pooled latent; norm = F.normalize(raw), the V3 model state space", flush=True)
    for b in args.states:
        for K in args.Ks:
            z_raw = payload["latent"][b, K].float().to(device).reshape(1, T, 32, 1024)
            z_norm = F.normalize(z_raw, dim=-1, eps=1e-6)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                p_raw = model(z_raw).float()
                p_norm = model(z_norm).float()
            true256 = frames_to_256(gt_all[b][K], device)
            edit_mask = edit_pixel_mask(meta, T, b, max(K, 1), device)
            pr = p_raw[0][:, :, edit_mask]
            pn = p_norm[0][:, :, edit_mask]
            tr = true256[0][:, :, edit_mask]
            mse_r = float((pr - tr).pow(2).mean().item())
            mse_n = float((pn - tr).pow(2).mean().item())
            psnr_r, ssim_r = full_psnr_ssim(p_raw, true256)
            psnr_n, ssim_n = full_psnr_ssim(p_norm, true256)
            raw_vs_norm = float((p_raw - p_norm).pow(2).mean().item())
            print(
                f"b={b} K={K} | raw fullPSNR={psnr_r:.2f} SSIM={ssim_r:.4f} editPSNR={-10*torch.log10(torch.tensor(mse_r)).item():.2f} | "
                f"norm fullPSNR={psnr_n:.2f} SSIM={ssim_n:.4f} editPSNR={-10*torch.log10(torch.tensor(mse_n)).item():.2f} | "
                f"raw-vs-norm MSE={raw_vs_norm:.2e}",
                flush=True,
            )
    # Native-resolution check on the decoded true latent (normalized input).
    for b in args.states[:1]:
        for K in args.Ks:
            z_norm = F.normalize(payload["latent"][b, K].float().to(device), dim=-1, eps=1e-6).reshape(1, T, 32, 1024)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(z_norm).float()
            true96 = torch.from_numpy(gt_all[b][K]).permute(0, 3, 1, 2).float().div(255.0).unsqueeze(0).to(device)
            p96 = F.interpolate(pred.reshape(T, 3, 256, 256), size=(96, 96), mode="bicubic", align_corners=False).clamp(0, 1)
            t96 = true96[0]
            mse96 = float((p96 - t96).pow(2).mean().item())
            print(f"native96 b={b} K={K} PSNR={-10*torch.log10(torch.tensor(max(mse96,1e-12))).item():.3f} "
                  f"SSIM={float(ssim_map(p96, t96).mean().item()):.4f}", flush=True)


if __name__ == "__main__":
    main()
