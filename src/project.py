"""Shared paths and environment setup for the Inc-JEPA project."""

from __future__ import annotations

import json
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
MODELS_CACHE = PROJECT_ROOT / "models_cache"
LATENT_DIR = PROJECT_ROOT / "latent_data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RAW_DATA_DIR = PROJECT_ROOT / "raw_data"
QWEN_DIR = MODELS_CACHE / "Qwen2.5-3B-Instruct"
QWEN_REPO = "Qwen/Qwen2.5-3B-Instruct"


def configure_environment() -> None:
    """Set cache locations *before* huggingface/transformers import."""
    MODELS_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(MODELS_CACHE))
    os.environ.setdefault("TORCH_HOME", str(MODELS_CACHE / "torch"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))


def ensure_project_dirs() -> None:
    for p in (MODELS_CACHE, LATENT_DIR, CHECKPOINT_DIR, RESULTS_DIR, RAW_DATA_DIR, SRC_DIR):
        p.mkdir(parents=True, exist_ok=True)


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def human_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0:
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} PiB"


def check_available_disk(min_free_gb: float = 20.0) -> float:
    """Fail early if the drive is too full to respect the project disk budget."""
    ensure_project_dirs()
    free_gb = shutil.disk_usage(PROJECT_ROOT).free / 1024**3
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Only {free_gb:.2f} GiB free on the project drive; require at least {min_free_gb:.0f} GiB "
            "to respect the <35 GiB project budget and extraction headroom."
        )
    return free_gb


def package_versions() -> Dict[str, str]:
    import importlib.metadata as md

    out: Dict[str, str] = {}
    for name in ("torch", "torchvision", "transformers", "peft", "bitsandbytes", "accelerate", "timm", "einops", "safetensors", "huggingface_hub", "matplotlib", "numpy", "pyarrow", "datasets", "av"):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = "not-installed"
    return out


def collect_environment() -> Dict[str, Any]:
    import torch

    info: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "packages": package_versions(),
        "hf_home": os.environ.get("HF_HOME"),
        "hf_endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = {
            "name": props.name,
            "total_gb": props.total_memory / 1024**3,
            "capability": f"{props.major}.{props.minor}",
            "cuda": torch.version.cuda,
        }
    else:
        info["gpu"] = None
    try:
        ram = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize"],
            text=True,
            timeout=20,
        ).strip()
        info["ram_gb"] = round(float(ram) / 1024 / 1024, 2)
    except Exception:
        pass
    return info


def project_disk_report() -> Dict[str, Any]:
    usage = {
        "project_total_gb": round(dir_size_bytes(PROJECT_ROOT) / 1024**3, 3),
        "models_cache_gb": round(dir_size_bytes(MODELS_CACHE) / 1024**3, 3),
        "latent_data_gb": round(dir_size_bytes(LATENT_DIR) / 1024**3, 3),
        "checkpoints_gb": round(dir_size_bytes(CHECKPOINT_DIR) / 1024**3, 3),
        "results_gb": round(dir_size_bytes(RESULTS_DIR) / 1024**3, 3),
        "raw_data_gb": round(dir_size_bytes(RAW_DATA_DIR) / 1024**3, 3),
    }
    try:
        usage["drive_free_gb"] = round(shutil.disk_usage(PROJECT_ROOT).free / 1024**3, 2)
    except OSError:
        pass
    return usage


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def modelscope_repo_files(repo_id: str, revision: str = "master") -> Dict[str, Dict[str, Any]]:
    """Return the ModelScope file table for a model repo."""
    import requests

    url = f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo/files"
    r = requests.get(url, params={"Revision": revision, "Root": ""}, timeout=30)
    r.raise_for_status()
    payload = r.json()
    files = payload.get("Data", {}).get("Files", [])
    if not files:
        raise RuntimeError(f"ModelScope returned no files for {repo_id}: {payload}")
    return {f["Name"]: f for f in files}


def modelscope_download_file(
    repo_id: str,
    filename: str,
    dest: Path,
    *,
    revision: str = "master",
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    retries: int = 4,
) -> Path:
    """Download one file from ModelScope with resumable retries and hash checks.

    ModelScope is used as the automatic high-speed mirror in this environment
    (measured >40 MB/s here, versus stalled/slow direct HF transfers).
    """
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        if not expected_sha256 or _sha256_file(dest) == expected_sha256:
            print(f"[modelscope] skip {filename} ({human_bytes(dest.stat().st_size)})")
            return dest
    tmp = dest.with_name(dest.name + ".part")
    url = f"https://www.modelscope.cn/models/{repo_id}/resolve/{revision}/{filename}"
    last_error: Optional[BaseException] = None
    for attempt in range(1, retries + 1):
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            if expected_size is not None and have > expected_size:
                tmp.unlink()
                have = 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            print(f"[modelscope] {filename}: attempt {attempt}, resume at {human_bytes(have)}", flush=True)
            with requests.get(url, headers=headers, stream=True, timeout=(20, 180), allow_redirects=True) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code} for {url}")
                mode = "ab" if (have and r.status_code == 206) else "wb"
                if mode == "wb":
                    have = 0
                t0 = time.perf_counter()
                last_report = t0
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        have += len(chunk)
                        now = time.perf_counter()
                        if now - last_report >= 5.0:
                            speed = have / max(now - t0, 1e-6) / 1024**2
                            if expected_size:
                                pct = 100.0 * have / expected_size
                                print(f"  {human_bytes(have)} / {human_bytes(expected_size)} ({pct:.1f}%) {speed:.1f} MiB/s", flush=True)
                            else:
                                print(f"  {human_bytes(have)} {speed:.1f} MiB/s", flush=True)
                            last_report = now
            if expected_size is not None and tmp.stat().st_size != expected_size:
                raise RuntimeError(f"size mismatch: got {tmp.stat().st_size}, expected {expected_size}")
            if expected_sha256:
                digest = _sha256_file(tmp)
                if digest.lower() != str(expected_sha256).lower():
                    raise RuntimeError(f"sha256 mismatch: got {digest}, expected {expected_sha256}")
            os.replace(tmp, dest)
            print(f"[modelscope] done {filename} -> {human_bytes(dest.stat().st_size)}", flush=True)
            return dest
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"[modelscope] {filename} attempt {attempt} failed: {exc}", flush=True)
            time.sleep(min(20, 3 * attempt))
    raise RuntimeError(f"Failed to download {filename} from ModelScope after {retries} attempts: {last_error}")


def modelscope_download_repo(
    repo_id: str,
    dest_dir: Path,
    filenames: Iterable[str],
    *,
    revision: str = "master",
) -> Dict[str, Any]:
    """Download selected files, using the repo's size+sha256 metadata."""
    table = modelscope_repo_files(repo_id, revision)
    out: Dict[str, Any] = {"repo_id": repo_id, "revision": revision, "source": "modelscope", "files": {}}
    for name in filenames:
        if name not in table:
            raise KeyError(f"{name} not present in ModelScope repo {repo_id}; available={list(table)[:10]}")
        entry = table[name]
        p = modelscope_download_file(
            repo_id,
            name,
            Path(dest_dir) / name,
            revision=revision,
            expected_size=int(entry.get("Size", 0)) or None,
            expected_sha256=entry.get("Sha256"),
        )
        out["files"][name] = {"path": str(p), "size": p.stat().st_size, "sha256": entry.get("Sha256")}
    return out
