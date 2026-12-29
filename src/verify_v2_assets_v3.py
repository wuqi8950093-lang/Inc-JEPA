"""Audit that all pre-V3 protected assets are byte-for-byte unchanged."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = json.loads((RESULTS_DIR / "v2_protected_manifest_v3.json").read_text(encoding="utf-8-sig"))
    mismatches = []
    missing = []
    for entry in manifest["files"]:
        path = PROJECT_ROOT / entry["path"]
        if not path.exists():
            missing.append(entry["path"])
            continue
        got = sha256(path)
        if got.lower() != entry["sha256"].lower() or path.stat().st_size != int(entry["size"]):
            mismatches.append(
                {"path": entry["path"], "expected": entry["sha256"], "actual": got, "size": path.stat().st_size}
            )
    ckpt_root = PROJECT_ROOT / "checkpoints"
    ckpt_dirs = sorted(p.name for p in ckpt_root.iterdir() if p.is_dir()) if ckpt_root.exists() else []
    # New files are only allowed outside V2 checkpoints/results-v2 sets.  Record
    # newly created _v3 files and the explicitly named report exception.
    new_v3 = []
    for root_name in ("src", "results", "latent_data_v3", "checkpoints_v3"):
        root = PROJECT_ROOT / root_name
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if "_v3" not in p.name and p.name != "REPORT_V3_PHASE1.md":
                continue
            new_v3.append(str(p.relative_to(PROJECT_ROOT)))
    git_status = ""
    git_release = PROJECT_ROOT / "github_release"
    if (git_release / ".git").exists():
        git_status = subprocess.run(
            ["git", "-C", str(git_release), "status", "--porcelain=v1"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    result = {
        "status": "ok" if not mismatches and not missing else "failed",
        "checked_files": len(manifest["files"]),
        "mismatches": mismatches,
        "missing": missing,
        "v2_checkpoint_dirs": ckpt_dirs,
        "v2_checkpoint_dirs_ok": ckpt_dirs == ["checkpoint-best", "checkpoint-last"],
        "github_release_status_porcelain": git_status,
        "new_v3_artifact_count": len(new_v3),
        "report_exact_name_exception": "results/REPORT_V3_PHASE1.md",
        "manifest": str(RESULTS_DIR / "v2_protected_manifest_v3.json"),
    }
    out = RESULTS_DIR / "v2_integrity_audit_v3.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "ok" or not result["v2_checkpoint_dirs_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
