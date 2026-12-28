"""Stage 2 (V2.0): physics-grounded counterfactual branching dataset.

For every initial Push-T state we generate one shared prefix and three branches:
    baseline: hold the pusher at a staging point (no edit)
    isolated: move the pusher away; no pusher-block contact (instruction 0)
    collision: drive the pusher through the block (instruction 1)

The V2 training target is a counterfactual pair:
    input/anchor latents + no-edit baseline trajectory
    instruction -> edited branch
    prediction base = baseline latent
    prediction delta = sigmoid(predicted causal mask) * latent_predictor(hidden)

The causal mask labels are object-time propagation domains derived from the
simulator's actual contact frame. For the collision branch, one grid-cell halo
around the struck block after contact models secondary propagation and brings
the collision positive rate into the intended 20%-35% range. The isolated
branch has no block labels and no halo.

Six thousand samples are produced across T=8/16/32 (Seq=256/512/1024):
    T=8 : 2100 pairs = 4200 samples (3900 train / 300 val)
    T=16:  650 pairs = 1300 samples (1000 train / 300 val)
    T=32:  250 pairs =  500 samples ( 200 train / 300 val)
Each pair contributes one isolated and one collision sample; both branches of
a pair stay in the same split.

No raw Push-T video is downloaded in V2. The lightweight gym-pusht simulation
runs locally and only FP16 latent tensors/masks are persisted.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

warnings.filterwarnings("ignore")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import (  # noqa: E402
    LATENT_DIR,
    MODELS_CACHE,
    RAW_DATA_DIR,
    RESULTS_DIR,
    check_available_disk,
    collect_environment,
    configure_environment,
    ensure_project_dirs,
    human_bytes,
    modelscope_download_repo,
    project_disk_report,
    write_json,
)

configure_environment()
ensure_project_dirs()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402

from model_inc_jepa import cuda_memory_report, set_cuda_memory_limit  # noqa: E402


SEED = 20261227
TOKENS_PER_FRAME = 32
GRID_H, GRID_W = 4, 8
LATENT_DIM = 1024
N_QUERIES = 12
PUSHER_THR = 0.01
BLOCK_THR = 0.02
VIT_REPO = "timm/vit_large_patch16_224.augreg_in21k_ft_in1k"
VIT_DIR = MODELS_CACHE / "vit_large_patch16_224.augreg_in21k_ft_in1k"

# train_pairs/val_pairs: each pair gives 2 samples (isolated + collision).
SPECS = [
    {"tag": "t8", "T": 8, "prefix": 2, "train_pairs": 1950, "val_pairs": 150},
    {"tag": "t16", "T": 16, "prefix": 4, "train_pairs": 500, "val_pairs": 150},
    {"tag": "t32", "T": 32, "prefix": 8, "train_pairs": 100, "val_pairs": 150},
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=str, default=str(LATENT_DIR))
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    p.add_argument("--vit-batch", type=int, default=64)
    p.add_argument("--force", action="store_true")
    p.add_argument("--debug-pairs-per-split", type=int, default=0)
    p.add_argument("--debug-name", type=str, default="")
    return p.parse_args()


def ensure_vit_weights() -> Path:
    weights = VIT_DIR / "model.safetensors"
    if weights.exists() and weights.stat().st_size > 1_000_000_000:
        print(f"[vit] local weights present: {human_bytes(weights.stat().st_size)}")
        return weights
    print("[vit] downloading ViT-L ImageNet weights via ModelScope ...", flush=True)
    modelscope_download_repo(VIT_REPO, VIT_DIR, ["model.safetensors", "config.json"])
    return weights


def build_vit(weights_path: Path, device: torch.device):
    import timm
    from safetensors.torch import load_file

    print("[vit] building timm vit_large_patch16_224 ...", flush=True)
    model = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0, img_size=224)
    sd = load_file(str(weights_path))
    if "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    sd = {k[len("module.") :] if k.startswith("module.") else k: v for k, v in sd.items()}
    model_sd = model.state_dict()
    filtered = {k: v for k, v in sd.items() if k in model_sd and tuple(v.shape) == tuple(model_sd[k].shape)}
    missing = [k for k in model_sd if k not in filtered and not k.startswith("head.")]
    if missing:
        raise RuntimeError(f"ViT checkpoint missing required parameters (first 10): {missing[:10]}")
    model.load_state_dict(filtered, strict=False)
    model.eval().to(device=device, dtype=torch.bfloat16)
    print(f"[vit] loaded {len(filtered)}/{len(model_sd)} tensors")
    return model


def extract_features_flat(vit, frames: np.ndarray, out: np.ndarray, device: torch.device, batch_size: int = 64) -> None:
    """Extract [batch,32,1024] FP16 tokens from a flat uint8 frame array."""
    n = frames.shape[0]
    if out.shape != (n, TOKENS_PER_FRAME, LATENT_DIM):
        raise ValueError(f"feature output shape {out.shape} does not match {n} frames")
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = torch.from_numpy(frames[start:end]).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False).to(torch.bfloat16).to(device)
        with torch.inference_mode():
            feat = vit.forward_features(x)
        if feat.ndim != 3:
            raise RuntimeError(f"Unexpected ViT feature shape {tuple(feat.shape)}")
        patches = feat[:, 1:, :] if feat.shape[1] == 197 else feat
        if patches.shape[1] != 196:
            raise RuntimeError(f"Unexpected ViT token count {patches.shape[1]}")
        grid = patches.reshape(end - start, 14, 14, LATENT_DIM).permute(0, 3, 1, 2)
        pooled = F.adaptive_avg_pool2d(grid, (GRID_H, GRID_W)).flatten(2).transpose(1, 2)
        out[start:end] = pooled.float().cpu().numpy().astype(np.float16)
        if (start // batch_size) % 25 == 0:
            print(f"  vit {end}/{n} frames ({time.perf_counter()-t0:.1f}s)", flush=True)


def frame_to_tokens(frame: np.ndarray):
    """Return object ids [32], p_frac/b_frac [4,8] for one 96x96 RGB frame."""
    arr = frame.astype(np.int16)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    target_green = (g - r > 40) & (g - b > 40)
    pusher = (b - r > 60) & (b - g > 30) & (b > 150)
    block = (b - r > 15) & (r < 220) & (g - r >= 5) & (g - b < 25) & (~pusher) & (~target_green)
    p_frac = pusher.astype(np.float32).reshape(GRID_H, 96 // GRID_H, GRID_W, 96 // GRID_W).mean(axis=(1, 3))
    b_frac = block.astype(np.float32).reshape(GRID_H, 96 // GRID_H, GRID_W, 96 // GRID_W).mean(axis=(1, 3))
    pf = p_frac.reshape(-1)
    bf = b_frac.reshape(-1)
    obj = np.zeros(TOKENS_PER_FRAME, dtype=np.uint8)
    pp = pf > PUSHER_THR
    bb = bf > BLOCK_THR
    obj[pp] = 1
    obj[bb] = 2
    both = pp & bb
    obj[both] = np.where(pf[both] >= bf[both], 1, 2).astype(np.uint8)
    return obj, p_frac.astype(np.float16), b_frac.astype(np.float16)


def make_queries(baseline_obj: np.ndarray, baseline_pfrac: np.ndarray, P: int):
    """Pick 12 local query cells around the pusher at the first divergent frame."""
    candidates = np.where(baseline_obj[P] == 1)[0]
    if candidates.size == 0:
        return None
    seed_cell = int(candidates[np.argmax(baseline_pfrac[P].reshape(-1)[candidates])])
    rows = np.repeat(np.arange(GRID_H), GRID_W)
    cols = np.tile(np.arange(GRID_W), GRID_H)
    rs, cs = int(rows[seed_cell]), int(cols[seed_cell])
    dist = np.sqrt((rows - rs) ** 2 + (cols - cs) ** 2)
    cells = sorted(np.argsort(dist, kind="stable")[:N_QUERIES].tolist())
    qnat = [P * TOKENS_PER_FRAME + c for c in cells]
    return {"qnat": qnat, "seed_cell": seed_cell, "seed_row": rs, "seed_col": cs}


def build_labels(
    baseline_obj: np.ndarray,
    target_obj: np.ndarray,
    qnat: List[int],
    T: int,
    P: int,
    branch: str,
    contact_frame: int,
):
    """Object-time causal domain in natural token order."""
    N = T * TOKENS_PER_FRAME
    labels = np.zeros(N, dtype=bool)
    labels[qnat] = True
    for t in range(P, T):
        # The pusher is directly edited from the first divergent frame onward.
        labels[t * TOKENS_PER_FRAME : (t + 1) * TOKENS_PER_FRAME] |= (target_obj[t] == 1)
        if branch == "collision" and t >= contact_frame:
            # Secondary block propagation halo (one grid cell) after real contact.
            bmask = (target_obj[t] == 2).reshape(GRID_H, GRID_W)
            if bmask.any():
                bmask = binary_dilation(bmask, structure=np.ones((3, 3), dtype=bool))
                labels[t * TOKENS_PER_FRAME : (t + 1) * TOKENS_PER_FRAME] |= bmask.reshape(-1)
    return labels


class Simulator:
    def __init__(self):
        import gymnasium as gym
        import gym_pusht  # noqa: F401

        self.env = gym.make("gym_pusht/PushT-v0", obs_type="state", render_mode="rgb_array")
        self.ue = self.env.unwrapped

    def close(self):
        self.env.close()

    def rollout(self, s0, branch: str, u, staging, T: int, P: int, keep_frames: bool = True):
        env = self.env
        ue = self.ue
        env.reset(options={"reset_to_state": s0})
        frames = []
        states = []
        infos = []
        for i in range(T):
            if keep_frames:
                frames.append(ue._render(visualize=False).copy())
            states.append(ue.get_obs().copy())
            if i >= T - 1:
                break
            if branch == "baseline":
                act = staging
            elif i < P - 1:
                act = staging
            elif branch == "isolated":
                act = staging - 180.0 * u
            else:
                block_pos = ue.get_obs()[2:4]
                act = block_pos + 35.0 * u
            act = np.clip(np.asarray(act, dtype=np.float32), 0.0, 512.0)
            _, _, _, _, info = env.step(act)
            infos.append(info)
        return {
            "frames": np.stack(frames) if keep_frames else None,
            "states": np.stack(states),
            "infos": infos,
        }


def tokenize_trajectory(frames: np.ndarray):
    L = frames.shape[0]
    objects = np.empty((L, TOKENS_PER_FRAME), dtype=np.uint8)
    pfrac = np.empty((L, GRID_H, GRID_W), dtype=np.float16)
    bfrac = np.empty((L, GRID_H, GRID_W), dtype=np.float16)
    for i in range(L):
        o, pf, bf = frame_to_tokens(frames[i])
        objects[i] = o
        pfrac[i] = pf
        bfrac[i] = bf
    return objects, pfrac, bfrac


def generate_pairs(sim: Simulator, T: int, P: int, n_pairs: int, seed: int):
    """Generate n_pairs valid counterfactual triples (baseline/iso/collision)."""
    rng = np.random.default_rng(seed)
    frames_all = np.empty((n_pairs, 3, T, 96, 96, 3), dtype=np.uint8)
    objects_all = np.empty((n_pairs, 3, T, TOKENS_PER_FRAME), dtype=np.uint8)
    pfrac_all = np.empty((n_pairs, 3, T, GRID_H, GRID_W), dtype=np.float16)
    bfrac_all = np.empty((n_pairs, 3, T, GRID_H, GRID_W), dtype=np.float16)
    pairs: List[Dict[str, Any]] = []
    tries = 0
    rejected = {"contact": 0, "block_motion": 0, "query": 0}
    t0 = time.perf_counter()
    max_tries = max(n_pairs * 25, 100)
    while len(pairs) < n_pairs and tries < max_tries:
        tries += 1
        bx = float(rng.uniform(190, 322))
        by = float(rng.uniform(190, 322))
        ang = float(rng.uniform(-np.pi, np.pi))
        theta = float(rng.uniform(-np.pi, np.pi))
        u = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
        start = np.array([bx, by]) - 135.0 * u
        staging = np.array([bx, by]) - 80.0 * u
        if not (np.all(start > 35) and np.all(start < 477) and np.all(staging > 35) and np.all(staging < 477)):
            continue
        s0 = np.array([start[0], start[1], bx, by, ang], dtype=np.float64)
        base = sim.rollout(s0, "baseline", u, staging, T, P, keep_frames=True)
        iso = sim.rollout(s0, "isolated", u, staging, T, P, keep_frames=True)
        col = sim.rollout(s0, "collision", u, staging, T, P, keep_frames=True)
        sb, si, sc = base["states"], iso["states"], col["states"]
        # Identical shared prefix (states are before the branch action takes effect).
        if not (
            np.allclose(sb[:P], si[:P], atol=1e-6)
            and np.allclose(sb[:P], sc[:P], atol=1e-6)
            and np.array_equal(base["frames"][:P], iso["frames"][:P])
            and np.array_equal(base["frames"][:P], col["frames"][:P])
        ):
            rejected["block_motion"] += 1
            continue
        block_base = sb[:, 2:4]
        block_iso = si[:, 2:4]
        block_col = sc[:, 2:4]
        disp_base = float(np.linalg.norm(block_base - block_base[0], axis=1).max())
        disp_iso = float(np.linalg.norm(block_iso - block_base, axis=1).max())
        disp_col = float(np.linalg.norm(block_col[-1] - block_base[-1]))
        if disp_base > 0.5 or disp_iso > 0.5 or disp_col < 5.0:
            rejected["block_motion"] += 1
            continue
        contact_frames = [k + 1 for k, info in enumerate(col["infos"]) if info.get("n_contacts", 0) > 0]
        if not contact_frames:
            rejected["contact"] += 1
            continue
        cf = int(contact_frames[0])
        if cf < P or cf > T - 2:
            rejected["contact"] += 1
            continue
        ob, pb, bb = tokenize_trajectory(base["frames"])
        oi, pi, bi = tokenize_trajectory(iso["frames"])
        oc, pc, bc = tokenize_trajectory(col["frames"])
        q = make_queries(ob, pb, P)
        if q is None:
            rejected["query"] += 1
            continue
        j = len(pairs)
        frames_all[j, 0], frames_all[j, 1], frames_all[j, 2] = base["frames"], iso["frames"], col["frames"]
        objects_all[j, 0], objects_all[j, 1], objects_all[j, 2] = ob, oi, oc
        pfrac_all[j, 0], pfrac_all[j, 1], pfrac_all[j, 2] = pb, pi, pc
        bfrac_all[j, 0], bfrac_all[j, 1], bfrac_all[j, 2] = bb, bi, bc
        pairs.append(
            {
                "local_pair": j,
                "initial_state": [float(x) for x in s0],
                "approach_theta": theta,
                "block_displacement_base_px": disp_base,
                "block_displacement_isolated_px": disp_iso,
                "block_displacement_collision_px": disp_col,
                "contact_frame": cf,
                "query_natural": [int(x) for x in q["qnat"]],
                "seed_cell": int(q["seed_cell"]),
                "seed_row": int(q["seed_row"]),
                "seed_col": int(q["seed_col"]),
            }
        )
        if j == 0 or (j + 1) % 250 == 0:
            print(
                f"  gen T={T} pairs {j+1}/{n_pairs} tries={tries} elapsed={time.perf_counter()-t0:.1f}s "
                f"last_contact_frame={cf}",
                flush=True,
            )
    if len(pairs) != n_pairs:
        raise RuntimeError(f"Only generated {len(pairs)}/{n_pairs} pairs for T={T}; rejected={rejected}")
    print(f"[generate] T={T} pairs={n_pairs} tries={tries} rejected={rejected} seconds={time.perf_counter()-t0:.1f}", flush=True)
    return {
        "frames": frames_all,
        "objects": objects_all,
        "pfrac": pfrac_all,
        "bfrac": bfrac_all,
        "pairs": pairs,
    }


def save_pair_preview(frames_all, T, P, branch, path: Path):
    idxs = sorted(set([max(0, P - 1), P, min(T - 1, P + 2), min(T - 1, P + 4)]))
    rows = []
    for trajectory_index in (1, 2):
        row = np.concatenate([frames_all[0, trajectory_index, i] for i in idxs], axis=1)
        rows.append(row)
    grid = np.concatenate(rows, axis=0)
    from PIL import Image

    Image.fromarray(grid).resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.Resampling.NEAREST).save(path)


def build_group_tensors(group: Dict[str, Any], T: int, P: int, n_train_pairs: int, n_val_pairs: int, device: torch.device, vit, args, pair_id_offset: int):
    n_pairs = n_train_pairs + n_val_pairs
    n_samples = 2 * n_pairs
    N = T * TOKENS_PER_FRAME
    print(f"\n[group {group}] T={T} pairs={n_pairs} samples={n_samples} Seq={N}", flush=True)
    """..."""

    sim = Simulator()
    gen = generate_pairs(sim, T, P, n_pairs, SEED + 1000 * T)
    sim.close()
    frames_all = gen["frames"]
    objects_all = gen["objects"]
    pfrac_all = gen["pfrac"]
    bfrac_all = gen["bfrac"]
    pairs = gen["pairs"]

    # Save one visual counterfactual example (first collision pair at this length).
    preview_path = RESULTS_DIR / f"counterfactual_pair_preview_v2{('_' + args.debug_name) if args.debug_name else ''}.png"
    if group == "t8":
        save_pair_preview(frames_all, T, P, "collision", preview_path)
        print(f"[preview] {preview_path}")

    # Flatten and extract ViT-L features for all 3 trajectories.
    flat_frames = frames_all.reshape(n_pairs * 3 * T, 96, 96, 3)
    frac = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
    features = np.empty((n_pairs * 3 * T, TOKENS_PER_FRAME, LATENT_DIM), dtype=np.float16)
    t_extract = time.perf_counter()
    extract_features_flat(vit, flat_frames, features, device, batch_size=args.vit_batch)
    extract_seconds = time.perf_counter() - t_extract
    print(f"[group {group}] ViT extraction {extract_seconds:.1f}s, peak reserved {cuda_memory_report()['peak_reserved_gb']:.3f} GiB", flush=True)
    del frames_all, flat_frames
    gc.collect()

    orig = torch.empty((n_samples, N, LATENT_DIM), dtype=torch.float16)
    target = torch.empty((n_samples, N, LATENT_DIM), dtype=torch.float16)
    edit_mask = torch.zeros((n_samples, N), dtype=torch.bool)
    causal_target = torch.empty((n_samples, N), dtype=torch.bool)
    time_ids = torch.empty((n_samples, N), dtype=torch.int16)
    role_ids = torch.empty((n_samples, N), dtype=torch.int8)
    object_ids = torch.empty((n_samples, N), dtype=torch.uint8)
    target_object_ids = torch.empty((n_samples, N), dtype=torch.uint8)
    instruction_ids = torch.empty((n_samples, N), dtype=torch.uint8)
    orig_index = torch.empty((n_samples, N), dtype=torch.int16)
    object_masks = torch.empty((n_samples, T, 2, GRID_H, GRID_W), dtype=torch.float16)
    contact_frames = torch.full((n_samples,), -1, dtype=torch.int16)
    branch_ids = torch.empty((n_samples,), dtype=torch.uint8)
    sample_meta: List[Dict[str, Any]] = []
    n_train_samples = 2 * n_train_pairs

    time_nat = np.repeat(np.arange(T), TOKENS_PER_FRAME)
    for j, pm in enumerate(pairs):
        base_feat = features[(j * 3 + 0) * T : (j * 3 + 1) * T].reshape(N, LATENT_DIM)
        ob = objects_all[j, 0].reshape(-1)
        qnat = pm["query_natural"]
        qset = set(qnat)
        anat = [i for i in range(N) if i not in qset]
        order = np.array(anat + qnat, dtype=np.int64)
        roles_nat = np.where(time_nat < P, 0, np.where(time_nat == P, 1, 2))
        for b, branch in enumerate(("isolated", "collision")):
            row = 2 * j + b
            target_feat = features[(j * 3 + 1 + b) * T : (j * 3 + 2 + b) * T].reshape(N, LATENT_DIM)
            tob = objects_all[j, 1 + b].reshape(-1)
            labels_nat = build_labels(ob, objects_all[j, 1 + b], qnat, T, P, branch, pm["contact_frame"])
            orig[row].copy_(torch.from_numpy(base_feat[order]))
            target[row].copy_(torch.from_numpy(target_feat[order]))
            causal_target[row].copy_(torch.from_numpy(labels_nat[order]))
            edit_mask[row, -N_QUERIES:] = True
            time_ids[row].copy_(torch.from_numpy(time_nat[order].astype(np.int16)))
            role_ids[row].copy_(torch.from_numpy(roles_nat[order].astype(np.int8)))
            object_ids[row].copy_(torch.from_numpy(ob[order].astype(np.uint8)))
            target_object_ids[row].copy_(torch.from_numpy(tob[order].astype(np.uint8)))
            orig_index[row].copy_(torch.from_numpy(order.astype(np.int16)))
            pmask = pfrac_all[j, 0]
            bmask = bfrac_all[j, 0]
            object_masks[row].copy_(torch.from_numpy(np.stack([pmask, bmask], axis=1).astype(np.float16)))
            inst = b
            instruction_ids[row].fill_(inst)
            contact_frames[row] = pm["contact_frame"] if branch == "collision" else -1
            branch_ids[row] = b
            split = "train" if j < n_train_pairs else "val"
            sample_meta.append(
                {
                    "group": group,
                    "row_in_group": row,
                    "pair_local": j,
                    "pair_id": pair_id_offset + j,
                    "branch": branch,
                    "instruction": inst,
                    "split": split,
                    "length": T,
                    "prefix": P,
                    "seq_len": N,
                    "contact_frame": pm["contact_frame"] if branch == "collision" else -1,
                    "positive_rate": float(labels_nat.mean()),
                }
            )
    del features, objects_all, pfrac_all, bfrac_all
    gc.collect()
    if orig.shape[0] != n_samples:
        raise RuntimeError("sample count mismatch")
    print(
        f"[group {group}] rates isolated={float(causal_target[0::2].float().mean()):.4f} "
        f"collision={float(causal_target[1::2].float().mean()):.4f}",
        flush=True,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "orig": f"orig_{group}_fp16.pt",
        "target": f"target_{group}_fp16.pt",
        "masks": f"masks_{group}.pt",
    }
    torch.save(orig, out_dir / files["orig"])
    torch.save(target, out_dir / files["target"])
    masks = {
        "edit_mask": edit_mask,
        "causal_target": causal_target,
        "time_ids": time_ids,
        "role_ids": role_ids,
        "object_ids": object_ids,
        "target_object_ids": target_object_ids,
        "instruction_ids": instruction_ids,
        "orig_natural_index": orig_index,
        "object_masks": object_masks,
        "contact_frame": contact_frames,
        "branch_ids": branch_ids,
    }
    torch.save(masks, out_dir / files["masks"])
    group_info = {
        "tag": group,
        "time_steps": T,
        "prefix": P,
        "seq_len": N,
        "n_pairs": n_pairs,
        "n_samples": n_samples,
        "train_pairs": n_train_pairs,
        "val_pairs": n_val_pairs,
        "train_samples": n_train_samples,
        "val_samples": n_samples - n_train_samples,
        "files": files,
        "sizes_bytes": {k: (out_dir / v).stat().st_size for k, v in files.items()},
        "extract_seconds": extract_seconds,
        "pairs": pairs,
        "sample_meta": sample_meta,
    }
    del orig, target, masks, edit_mask, causal_target, time_ids, role_ids, object_ids, target_object_ids, instruction_ids, orig_index, object_masks, contact_frames, branch_ids
    gc.collect()
    torch.cuda.empty_cache()
    return group_info


def main() -> None:
    args = parse_args()
    debug = args.debug_name or args.debug_pairs_per_split > 0 or Path(args.output_dir) != LATENT_DIR
    if debug and not args.debug_name:
        args.debug_name = "debug"
    suffix = f"_{args.debug_name}" if args.debug_name else ""
    print("=" * 80)
    print("Inc-JEPA Stage 2 (V2.0): counterfactual branching dataset")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    check_available_disk()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest_v2.json"
    if manifest_path.exists() and not args.force and not debug:
        print(f"[resume] {manifest_path} exists; use --force to regenerate")
        return
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("Stage 2 requires CUDA torch.")
    set_cuda_memory_limit(args.max_vram_gb)
    torch.manual_seed(SEED)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda:0")
    weights = ensure_vit_weights()
    vit = build_vit(weights, device)

    t_all = time.perf_counter()
    groups_info: Dict[str, Any] = {}
    all_samples: List[Dict[str, Any]] = []
    all_pairs: List[Dict[str, Any]] = []
    train_ids: List[int] = []
    val_ids: List[int] = []
    sample_id_offset = 0
    pair_id_offset = 0
    for spec in SPECS:
        group = spec["tag"]
        n_train_pairs = spec["train_pairs"]
        n_val_pairs = spec["val_pairs"]
        if args.debug_pairs_per_split > 0:
            n_train_pairs = min(n_train_pairs, args.debug_pairs_per_split)
            n_val_pairs = min(n_val_pairs, args.debug_pairs_per_split)
        info = build_group_tensors(
            group, spec["T"], spec["prefix"], n_train_pairs, n_val_pairs, device, vit, args, pair_id_offset
        )
        for pm in info["pairs"]:
            all_pairs.append({"group": group, "T": spec["T"], "prefix": spec["prefix"], **{k: v for k, v in pm.items() if k != "local_pair"}, "pair_id": pair_id_offset + pm["local_pair"], "split": "train" if pm["local_pair"] < n_train_pairs else "val"})
        # Assign global sample ids and split indices.
        for sm in info["sample_meta"]:
            sm["row"] = sm["row_in_group"]
            sm["sample_id"] = sample_id_offset + sm["row_in_group"]
            del sm["row_in_group"]
            all_samples.append(sm)
            if sm["split"] == "train":
                train_ids.append(sm["sample_id"])
            else:
                val_ids.append(sm["sample_id"])
        n_train_samples = 2 * n_train_pairs
        sample_id_offset += 2 * info["n_pairs"]
        pair_id_offset += info["n_pairs"]
        groups_info[group] = {k: v for k, v in info.items() if k not in ("pairs", "sample_meta")}
        groups_info[group]["n_train_pairs_actual"] = n_train_pairs
        groups_info[group]["n_val_pairs_actual"] = n_val_pairs
        # per-group split sample ids (for Stage 4 convenience)
        groups_info[group]["train_sample_ids"] = list(range(sample_id_offset - 2 * info["n_pairs"], sample_id_offset - 2 * info["n_pairs"] + n_train_samples))
        groups_info[group]["val_sample_ids"] = list(range(sample_id_offset - 2 * info["n_pairs"] + n_train_samples, sample_id_offset))
        # Save pair metadata as a separate JSON line file at the end.
        all_samples.sort(key=lambda x: x["sample_id"])

    overall = {"isolated": [0, 0], "collision": [0, 0]}
    for group_name, info in groups_info.items():
        masks = torch.load(out_dir / info["files"]["masks"], map_location="cpu", weights_only=True)
        causal = masks["causal_target"]
        branch = masks["branch_ids"]
        for b, name in ((0, "isolated"), (1, "collision")):
            sel = branch == b
            overall[name][0] += int(causal[sel].sum().item())
            overall[name][1] += int(causal[sel].numel())
        info["rates"] = {
            "isolated": float(causal[branch == 0].float().mean()),
            "collision": float(causal[branch == 1].float().mean()),
            "all": float(causal.float().mean()),
        }
        info["shape"] = list(causal.shape)
        del masks, causal, branch

    rates = {k: v[0] / max(v[1], 1) for k, v in overall.items()}
    manifest = {
        "version": "v2.0",
        "seed": SEED,
        "description": "Physics-grounded counterfactual pairs from gym-pusht; baseline/isolated/collision branches; 6000 samples across Seq=256/512/1024.",
        "latent_dim": LATENT_DIM,
        "tokens_per_frame": TOKENS_PER_FRAME,
        "token_grid": [GRID_H, GRID_W],
        "n_queries": N_QUERIES,
        "total_samples": sum(g["n_samples"] for g in groups_info.values()),
        "total_pairs": sum(g["n_pairs"] for g in groups_info.values()),
        "overall_causal_positive_rates": rates,
        "groups": groups_info,
        "samples": all_samples,
        "debug": debug,
        "raw_data": "No raw Push-T download is used in V2; trajectories are generated by gym-pusht and only FP16 latents/masks are kept.",
    }
    write_json(manifest_path, manifest)
    write_json(
        out_dir / "splits_v2.json",
        {
            "seed": SEED,
            "train": train_ids,
            "val": val_ids,
            "train_samples": len(train_ids),
            "val_samples": len(val_ids),
            "val_samples_per_length": {"t8": 2 * groups_info["t8"]["val_pairs"], "t16": 2 * groups_info["t16"]["val_pairs"], "t32": 2 * groups_info["t32"]["val_pairs"]},
            "group_split": "Both branches of a pair are kept in the same split; all prefixes are shared and prefix frames are identical across branches.",
        },
    )
    with open(out_dir / "samples_v2.jsonl", "w", encoding="utf-8") as f:
        for sm in all_samples:
            f.write(json.dumps(sm, ensure_ascii=False) + "\n")
    with open(out_dir / "pairs_v2.jsonl", "w", encoding="utf-8") as f:
        for p in all_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    peak = cuda_memory_report()
    raw_present = (RAW_DATA_DIR / "pusht").exists()
    report = {
        "status": "ok",
        "version": "v2.0",
        "counts": {"total_samples": manifest["total_samples"], "total_pairs": manifest["total_pairs"], "train": len(train_ids), "val": len(val_ids)},
        "groups": {
            g: {
                "T": i["time_steps"],
                "Seq": i["seq_len"],
                "n_pairs": i["n_pairs"],
                "n_samples": i["n_samples"],
                "train_samples": i["train_samples"],
                "val_samples": i["val_samples"],
                "rates": i.get("rates", {}),
                "extract_seconds": i.get("extract_seconds", 0.0),
            }
            for g, i in groups_info.items()
        },
        "overall_causal_positive_rates": rates,
        "target_rate_note": "Isolated target ~5%-8%; collision target ~20%-35%. Collision labels use a one-cell spatial propagation halo on the struck block after the first physical contact frame.",
        "rate_check": {
            "isolated_in_5_8pct": bool(0.05 <= rates["isolated"] <= 0.08),
            "collision_in_20_35pct": bool(0.20 <= rates["collision"] <= 0.35),
        },
        "feature_extractor": {"name": "vit_large_patch16_224", "pretrained": VIT_REPO, "token_grid": [GRID_H, GRID_W], "latent_dim": LATENT_DIM, "dtype": "float16"},
        "raw_data_present": raw_present,
        "raw_data_note": "V2 uses local gym-pusht simulation; no raw dataset download is needed and raw_data/pusht remains absent.",
        "seconds_total": time.perf_counter() - t_all,
        "peak_cuda_memory": peak,
        "disk": project_disk_report(),
        "environment": env,
        "manifest": str(manifest_path),
        "splits": str(out_dir / "splits_v2.json"),
    }
    report_path = RESULTS_DIR / f"stage2_extraction_v2{suffix}.json"
    write_json(report_path, report)
    print("\n" + "=" * 80)
    print("STAGE 2 V2 COMPLETE" if not debug else "STAGE 2 V2 DEBUG COMPLETE")
    print(f"Samples={manifest['total_samples']} pairs={manifest['total_pairs']} train={len(train_ids)} val={len(val_ids)}")
    print(f"Rates: isolated={rates['isolated']:.4f} collision={rates['collision']:.4f} | target checks={report['rate_check']}")
    print(f"Groups: {json.dumps({g: {'Seq': i['seq_len'], 'samples': i['n_samples'], 'rates': i.get('rates')} for g, i in groups_info.items()}, ensure_ascii=False)}")
    print(f"Peak CUDA reserved={peak['peak_reserved_gb']:.3f} GiB | project={project_disk_report()['project_total_gb']:.3f} GiB | raw_data/pusht exists={raw_present}")
    print(f"Manifest: {manifest_path}")
    print(f"Report: {report_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
