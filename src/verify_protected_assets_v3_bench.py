"""Snapshot/audit protected V2, Phase-1 and Phase-2 assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
MANIFEST = RESULTS_DIR / "protected_before_benchmark_v3_bench.json"
ROOTS = [
    "checkpoints",
    "checkpoints_v3",
    "checkpoints_v3_p2",
    "latent_data",
    "latent_data_v3",
    "latent_data_v3_p2",
    "results",
    "src",
]
ROOT_FILES = ["README.md", "Incremental_JEPA_Proposal.md", "LICENSE", ".gitignore"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect():
    files = []
    for root_name in ROOTS:
        root = PROJECT_ROOT / root_name
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if "_v3_bench" in p.name:
                continue
            files.append(p)
    for name in ROOT_FILES:
        p = PROJECT_ROOT / name
        if p.exists():
            files.append(p)
    return sorted(set(files), key=lambda x: str(x).lower())


def snapshot():
    rows = []
    t0 = time.perf_counter()
    files = collect()
    for i, p in enumerate(files, 1):
        rows.append({
            "path": str(p.relative_to(PROJECT_ROOT)),
            "size": p.stat().st_size,
            "sha256": sha256(p),
        })
        if i % 100 == 0:
            print(f"[snapshot] {i}/{len(files)}", flush=True)
    data = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "description": "Protected V2.0, Phase-1 and Phase-2 assets before benchmark/Toonflow Phase-2 work",
        "checked_files": len(rows),
        "files": rows,
    }
    MANIFEST.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[snapshot] files={len(rows)} seconds={time.perf_counter()-t0:.1f} -> {MANIFEST}")


def audit():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    mismatches, missing = [], []
    for e in manifest["files"]:
        p = PROJECT_ROOT / e["path"]
        if not p.exists():
            missing.append(e["path"])
            continue
        if p.stat().st_size != int(e["size"]) or sha256(p).lower() != e["sha256"].lower():
            mismatches.append({"path": e["path"], "expected": e["sha256"], "actual": sha256(p)})
    ckpt_dirs = {}
    for name in ("checkpoints", "checkpoints_v3", "checkpoints_v3_p2"):
        root = PROJECT_ROOT / name
        ckpt_dirs[name] = sorted(x.name for x in root.iterdir() if x.is_dir()) if root.exists() else []
    git_release = PROJECT_ROOT / "github_release"
    git_status = ""
    if (git_release / ".git").exists():
        git_status = subprocess.run(
            ["git", "-C", str(git_release), "status", "--porcelain=v1"],
            capture_output=True, text=True, check=False,
        ).stdout
    result = {
        "status": "ok" if not mismatches and not missing else "failed",
        "checked_files": len(manifest["files"]),
        "mismatches": mismatches,
        "missing": missing,
        "checkpoint_dirs": ckpt_dirs,
        "v2_checkpoint_dirs_ok": ckpt_dirs.get("checkpoints") == ["checkpoint-best", "checkpoint-last"],
        "phase1_checkpoint_dirs_ok": ckpt_dirs.get("checkpoints_v3") == ["checkpoint-best_v3", "checkpoint-last_v3"],
        "phase2_checkpoint_dirs_ok": ckpt_dirs.get("checkpoints_v3_p2") == ["checkpoint-best_v3_p2", "checkpoint-last_v3_p2"],
        "github_release_status_porcelain": git_status,
        "manifest": str(MANIFEST),
    }
    out = RESULTS_DIR / "protected_after_benchmark_audit_v3_bench.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "ok":
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", action="store_true")
    args = p.parse_args()
    if args.snapshot:
        snapshot()
    else:
        audit()


if __name__ == "__main__":
    main()
