"""Post-hoc validation metrics for the final per-frame-normalized v2 decoder."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import RESULTS_DIR, configure_environment  # noqa: E402

configure_environment()

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from pixel_decoder_v4_pixel_v2 import ReferenceConditionedResidualDecoder  # noqa: E402
from pixel_ref_data_v4_pixel_v2 import (  # noqa: E402
    ReferenceClipDataset,
    build_reference_sequences,
    load_v2_train_pairs,
)
from train_pixel_decoder_v4_pixel_v2 import validate  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(PROJECT_ROOT / "checkpoints_v4_pixel_v2" / "pixel_decoder_best_v4_pixel_v2.pt"))
    p.add_argument("--val-Ks", nargs="+", type=int, default=[0, 1, 4, 8])
    p.add_argument("--val-states", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--json-out", default=str(RESULTS_DIR / "pixel_val_metrics_v4_pixel_v2.json"))
    args = p.parse_args()
    device = torch.device("cuda:0")
    pairs = load_v2_train_pairs()[88:88 + args.val_states]
    data = build_reference_sequences(pairs, args.val_Ks, T=32, device=device)
    ds = ReferenceClipDataset(data, T_win=4)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    model = ReferenceConditionedResidualDecoder(
        latent_dim=int(cfg.get("latent_dim", 1024)),
        base_channels=int(cfg.get("base_channels", 256)),
        lowres_blocks=int(cfg.get("lowres_blocks", 2)),
        ref_base=int(cfg.get("ref_base", 32)),
        output_size=int(cfg.get("output_size", 256)),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    metrics = validate(model, loader, device, max_batches=0)
    out = {
        "checkpoint": args.checkpoint,
        "architecture_note": "final architecture: per-frame GroupNorm inside temporal mixer (local temporal RF radius 2)",
        "val_Ks": args.val_Ks,
        "batch_size": args.batch_size,
        "metrics": metrics,
    }
    Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"metrics_json={args.json_out}")


if __name__ == "__main__":
    main()
