"""Snapshot/audit protected V2.0 and V3.0 Phase-1 assets before Phase-2 work."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
MANIFEST = RESULTS_DIR / "protected_before_phase2_v3_p2.json"
ROOTS = [
    "checkpoints",
    "checkpoints_v3",
    "latent_data",
    "latent_data_v3",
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


def collect_files():
    files = []
    for root_name in ROOTS:
        root = PROJECT_ROOT / root_name
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                files.append(p)
    for name in ROOT_FILES:
        p = PROJECT_ROOT / name
        if p.exists():
            files.append(p)
    return sorted(set(files), key=lambda p: str(p).lower())


def snapshot():
    rows = []
    t0 = time.perf_counter()
    files = collect_files()
    for i, p in enumerate(files, 1):
        st = p.stat()
        rows.append(
            {
                "path": str(p.relative_to(PROJECT_ROOT)),
                "size": st.st_size,
                "sha256": sha256(p),
            }
        )
        if i % 100 == 0:
            print(f"[snapshot] {i}/{len(files)} files", flush=True)
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "description": "Protected V2.0 and Phase-1 assets before V3.0 Phase-2 work",
        "checked_files": len(rows),
        "files": rows,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[snapshot] files={len(rows)} seconds={time.perf_counter()-t0:.1f} -> {MANIFEST}")


def audit():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    mismatches = []
    missing = []
    for e in manifest["files"]:
        p = PROJECT_ROOT / e["path"]
        if not p.exists():
            missing.append(e["path"])
            continue
        if p.stat().st_size != int(e["size"]) or sha256(p).lower() != e["sha256"].lower():
            mismatches.append({"path": e["path"], "expected": e["sha256"], "actual": sha256(p)})
    v2_dirs = sorted(p.name for p in (PROJECT_ROOT / "checkpoints").iterdir() if p.is_dir())
    p1_dirs = sorted(p.name for p in (PROJECT_ROOT / "checkpoints_v3").iterdir() if p.is_dir())
    git_status = ""
    git_release = PROJECT_ROOT / "github_release"
    if (git_release / ".git").exists():
        git_status = subprocess.run(
            ["git", "-C", str(git_release), "status", "--porcelain=v1"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    new_files = []
    for root_name in ("src", "results", "latent_data_v3_p2", "checkpoints_v3_p2"):
        root = PROJECT_ROOT / root_name
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.name != "REPORT_V3_PHASE2_v3_p2.md":
                if "_v3_p2" in p.name:
                    new_files.append(str(p.relative_to(PROJECT_ROOT)))
    result = {
        "status": "ok" if not mismatches and not missing else "failed",
        "checked_files": len(manifest["files"]),
        "mismatches": mismatches,
        "missing": missing,
        "v2_checkpoint_dirs": v2_dirs,
        "v2_checkpoint_dirs_ok": v2_dirs == ["checkpoint-best", "checkpoint-last"],
        "phase1_checkpoint_dirs": p1_dirs,
        "phase1_checkpoint_dirs_ok": p1_dirs == ["checkpoint-best_v3", "checkpoint-last_v3"],
        "github_release_status_porcelain": git_status,
        "new_phase2_artifact_count": len(new_files),
        "report_explicit_name": "results/REPORT_V3_PHASE2_v3_p2.md",
        "manifest": str(MANIFEST),
    }
    out = RESULTS_DIR / "protected_after_phase2_audit_v3_p2.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "ok" or not result["v2_checkpoint_dirs_ok"] or not result["phase1_checkpoint_dirs_ok"]:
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
