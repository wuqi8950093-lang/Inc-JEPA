"""Generate Phase-2 multi-scale cascade training/development latents.

Training seeds are taken only from V2 training pairs:
    Seq=1024 train: 64 states (V2 train seeds 0..63), 448 transitions
    Seq=2048 train: 24 states (V2 train seeds 64..87), 168 transitions
Development/calibration seeds (also V2 training split, disjoint from training
and from the locked V2-validation test set):
    Seq=1024 dev:   8 states (V2 train seeds 88..95)
    Seq=2048 dev:   4 states (V2 train seeds 96..99)
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import (  # noqa: E402
    RESULTS_DIR,
    check_available_disk,
    collect_environment,
    configure_environment,
    write_json,
)

configure_environment()

import torch  # noqa: E402

from model_inc_jepa import cuda_memory_report, set_cuda_memory_limit  # noqa: E402
from prepare_cascading_data_v3 import (  # noqa: E402
    build_split_file,
    load_v2_base_pairs,
)
from stage2_extract_latents import build_vit, ensure_vit_weights  # noqa: E402


LATENT_P2_DIR = PROJECT_ROOT / "latent_data_v3_p2"
SPECS = [
    {"name": "train_t32", "split": "train", "T": 32, "start": 0, "n_base": 64, "pool": "train"},
    {"name": "train_t64", "split": "train", "T": 64, "start": 64, "n_base": 24, "pool": "train"},
    {"name": "dev_t32", "split": "dev", "T": 32, "start": 88, "n_base": 8, "pool": "train"},
    {"name": "dev_t64", "split": "dev", "T": 64, "start": 96, "n_base": 4, "pool": "train"},
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=str, default=str(LATENT_P2_DIR))
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    p.add_argument("--vit-batch", type=int, default=64)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_available_disk(min_free_gb=25.0)
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("Phase-2 data preparation requires CUDA torch.")
    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    torch.manual_seed(20261229)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    train_pairs, _ = load_v2_base_pairs()
    weights = ensure_vit_weights()
    vit = build_vit(weights, device)
    manifest_path = out_dir / "cascading_manifest_v3_p2.json"
    manifest = {
        "version": "v3.0-phase2",
        "raw_frames_persisted": False,
        "source": "read-only V2 pairs_v2.jsonl + local gym-pusht + frozen ViT-L/16",
        "seed_isolation": {
            "train_t32": "V2 train pairs 0..63",
            "train_t64": "V2 train pairs 64..87",
            "dev_t32": "V2 train pairs 88..95",
            "test": "unchanged V2 validation seeds used by Phase-1 (zero leakage)",
        },
        "files": {},
        "groups": {},
    }
    if manifest_path.exists():
        import json

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print("=" * 80)
    print("Inc-JEPA V3.0 Phase-2 cascading data (train 64/24 + dev 8/4)")
    print("=" * 80)
    build_args = SimpleNamespace(vit_batch=args.vit_batch)
    for spec in SPECS:
        stem = f"cascade_{spec['name']}_v3_p2"
        out_path = out_dir / f"{stem}.pt"
        if out_path.exists() and not args.force:
            print(f"[skip] {out_path} exists (use --force to rebuild)")
            continue
        print(f"\n[build] {spec['name']} T={spec['T']} start={spec['start']} n={spec['n_base']}", flush=True)
        build = build_split_file(
            spec["split"],
            spec["T"],
            train_pairs,
            spec["start"],
            spec["n_base"],
            device,
            vit,
            build_args,
        )
        torch.save(build["payload"], out_path)
        meta_path = out_dir / f"{stem}_meta_v3_p2.json"
        meta = {
            "version": "v3.0-phase2",
            "split": spec["split"],
            "T": spec["T"],
            "seq_len": spec["T"] * 32,
            "n_base": spec["n_base"],
            "n_intervention_steps": 8,
            "v2_train_pair_start": spec["start"],
            "v2_train_pair_end": spec["start"] + spec["n_base"] - 1,
            "test_set_used": False,
            "base": build["base_meta"],
            "steps": build["steps"],
            "raw_frames_persisted": False,
            "extract_seconds": build["extract_seconds"],
            "elapsed_seconds": build["elapsed_seconds"],
        }
        write_json(meta_path, meta)
        manifest["files"][spec["name"]] = {
            "latent_file": str(out_path),
            "meta_file": str(meta_path),
            "size_bytes": out_path.stat().st_size,
            "T": spec["T"],
            "seq_len": spec["T"] * 32,
            "split": spec["split"],
            "n_base": spec["n_base"],
            "n_steps": 8,
            "n_transition_units": spec["n_base"] * 7,
        }
        manifest["groups"][spec["name"]] = {
            "split": spec["split"],
            "T": spec["T"],
            "seq_len": spec["T"] * 32,
            "n_base": spec["n_base"],
            "n_transition_units": spec["n_base"] * 7,
        }
        write_json(manifest_path, manifest)
        print(
            f"[saved] {out_path} {out_path.stat().st_size/1024**2:.1f} MiB "
            f"units={spec['n_base']*7} total={build['elapsed_seconds']:.1f}s",
            flush=True,
        )
        del build
        gc.collect()
        torch.cuda.empty_cache()
    report = {
        "status": "ok",
        "version": "v3.0-phase2",
        "manifest": str(manifest_path),
        "files": manifest["files"],
        "raw_frames_persisted": False,
        "peak_memory": cuda_memory_report(),
        "environment": collect_environment(),
    }
    write_json(RESULTS_DIR / "stage_prepare_cascading_v3_p2.json", report)
    print(f"Phase-2 data complete. peak={report['peak_memory']['peak_reserved_gb']:.3f} GiB")


if __name__ == "__main__":
    main()
