"""V3.0 phase-1 cascading counterfactual data builder.

This script builds cumulative K=1..8 intervention trajectories from the
initial states of the V2 Push-T counterfactual pairs.  It reuses the frozen
ViT-L/16 latent pipeline and the gym-pusht simulator, but persists only:

* FP16 pooled ViT latents (natural token order),
* object-id maps and contact frames,
* precomputed causal-domain labels and query schedules.

No raw RGB frames are written to disk.  All outputs use the ``_v3`` suffix and
live in a new ``latent_data_v3`` directory; V2 data is opened read-only.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import (  # noqa: E402
    LATENT_DIR,
    RESULTS_DIR,
    check_available_disk,
    collect_environment,
    configure_environment,
    write_json,
)

configure_environment()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from model_inc_jepa import cuda_memory_report, set_cuda_memory_limit  # noqa: E402
from stage2_extract_latents import (  # noqa: E402
    GRID_H,
    GRID_W,
    LATENT_DIM,
    N_QUERIES,
    SEED,
    TOKENS_PER_FRAME,
    Simulator,
    build_labels,
    build_vit,
    ensure_vit_weights,
    extract_features_flat,
    tokenize_trajectory,
)


LATENT_V3_DIR = PROJECT_ROOT / "latent_data_v3"
SPECS = {
    "train": {"t32": 32, "t64": 8},
    "eval": {"t32": 32, "t64": 16},
}
SCHEDULE = {
    32: [8, 11, 14, 17, 20, 23, 26, 29],
    64: [16, 22, 28, 34, 40, 46, 52, 58],
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=str, default=str(LATENT_V3_DIR))
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    p.add_argument("--vit-batch", type=int, default=64)
    p.add_argument("--force", action="store_true")
    p.add_argument("--splits", nargs="+", default=["train", "eval"])
    p.add_argument("--lengths", nargs="+", type=int, default=[32, 64])
    return p.parse_args()


def load_v2_base_pairs() -> List[Dict[str, Any]]:
    """Load V2 pair metadata read-only and return T=32 train/val pools."""
    path = LATENT_DIR / "pairs_v2.jsonl"
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if p.get("group") == "t32":
                rows.append(p)
    train = [p for p in rows if p.get("split") == "train"]
    val = [p for p in rows if p.get("split") == "val"]
    return sorted(train, key=lambda x: int(x["pair_id"])), sorted(val, key=lambda x: int(x["pair_id"]))


def select_queries(obj: np.ndarray, pfrac: np.ndarray, frame: int) -> Dict[str, int]:
    """12 nearest cells around the strongest pusher cell at ``frame``.

    This mirrors ``stage2_extract_latents.make_queries`` but is robust to a
    frame where the pusher mask is momentarily empty.
    """
    candidates = np.where(obj[frame] == 1)[0]
    flat_p = pfrac[frame].reshape(-1).astype(np.float32)
    if candidates.size == 0:
        seed_cell = int(np.argmax(flat_p))
    else:
        seed_cell = int(candidates[int(np.argmax(flat_p[candidates]))])
    rows = np.repeat(np.arange(GRID_H), GRID_W)
    cols = np.tile(np.arange(GRID_W), GRID_H)
    rs, cs = int(rows[seed_cell]), int(cols[seed_cell])
    dist = np.sqrt((rows - rs) ** 2 + (cols - cs) ** 2)
    cells = sorted(np.argsort(dist, kind="stable")[:N_QUERIES].tolist())
    qnat = [frame * TOKENS_PER_FRAME + int(c) for c in cells]
    return {"qnat": qnat, "seed_cell": seed_cell, "seed_row": rs, "seed_col": cs}


def make_instruction_schedule(base_index: int) -> List[int]:
    """Alternate collision/isolated interventions, balancing the first edit."""
    base = [1, 0, 1, 0, 1, 0, 1, 0]
    return base if base_index % 2 == 0 else [1 - x for x in base]


def simulate_cumulative(
    sim: Simulator,
    s0: np.ndarray,
    theta: float,
    T: int,
    schedule_frames: List[int],
    instructions: List[int],
    K: int,
    keep_frames: bool = True,
) -> Dict[str, Any]:
    """Roll out the first K cumulative interventions.

    Action segment j begins at action index ``t_j - 1`` so the first observed
    frame that can differ is frame ``t_j``, matching V2's prefix convention.
    The final intervention's policy continues to the end of the rollout.
    """
    env = sim.env
    ue = sim.ue
    env.reset(options={"reset_to_state": s0})
    u = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    frames: List[np.ndarray] = []
    states: List[np.ndarray] = []
    contacts = np.zeros(T, dtype=bool)
    for i in range(T):
        if keep_frames:
            frames.append(ue._render(visualize=False).copy())
        states.append(ue.get_obs().copy())
        if i >= T - 1:
            break
        active_j = None
        for j in range(K - 1, -1, -1):
            if i >= schedule_frames[j] - 1:
                active_j = j
                break
        obs = ue.get_obs()
        pusher_pos = obs[:2].astype(np.float64)
        block_pos = obs[2:4].astype(np.float64)
        if active_j is None:
            action = block_pos - 80.0 * u
        elif instructions[active_j] == 1:
            action = block_pos + 35.0 * u
        else:
            action = pusher_pos - 180.0 * u
        action = np.clip(np.asarray(action, dtype=np.float32), 0.0, 512.0)
        _, _, _, _, info = env.step(action)
        contacts[i + 1] = bool(info.get("n_contacts", 0) > 0)
    return {
        "frames": np.stack(frames) if keep_frames else None,
        "states": np.stack(states),
        "contacts": contacts,
    }


def build_split_file(
    split: str,
    T: int,
    pairs: List[Dict[str, Any]],
    start_index: int,
    n_base: int,
    device: torch.device,
    vit,
    args,
) -> Dict[str, Any]:
    frames_list: List[np.ndarray] = []
    objects_list: List[np.ndarray] = []
    pfrac_list: List[np.ndarray] = []
    bfrac_list: List[np.ndarray] = []
    contacts_list: List[np.ndarray] = []
    base_meta: List[Dict[str, Any]] = []
    all_steps: List[List[Dict[str, Any]]] = []
    causal_np: np.ndarray = np.zeros((n_base, 8, T * TOKENS_PER_FRAME), dtype=bool)

    sim = Simulator()
    t0 = time.perf_counter()
    for b in range(n_base):
        pair_meta = pairs[start_index + b]
        s0 = np.asarray(pair_meta["initial_state"], dtype=np.float64)
        theta = float(pair_meta["approach_theta"])
        schedule_frames = SCHEDULE[T]
        instructions = make_instruction_schedule(b)
        traj_frames = []
        traj_objects = []
        traj_pfrac = []
        traj_bfrac = []
        traj_contacts = []
        for K in range(9):
            roll = simulate_cumulative(
                sim, s0, theta, T, schedule_frames, instructions, K, keep_frames=True
            )
            frames = roll["frames"]
            objs, pf, bf = tokenize_trajectory(frames)
            traj_frames.append(frames)
            traj_objects.append(objs)
            traj_pfrac.append(pf)
            traj_bfrac.append(bf)
            traj_contacts.append(roll["contacts"])
        frames_arr = np.stack(traj_frames)
        objects_arr = np.stack(traj_objects)
        contacts_arr = np.stack(traj_contacts)
        frames_list.append(frames_arr)
        objects_list.append(objects_arr)
        pfrac_list.append(np.stack(traj_pfrac))
        bfrac_list.append(np.stack(traj_bfrac))
        contacts_list.append(contacts_arr)
        base_meta.append(
            {
                "v2_pair_id": int(pair_meta["pair_id"]),
                "v2_group": pair_meta["group"],
                "v2_split": pair_meta["split"],
                "initial_state": [float(x) for x in s0],
                "approach_theta": theta,
                "instructions": instructions,
                "schedule_frames": schedule_frames,
            }
        )

        steps: List[Dict[str, Any]] = []
        for j in range(8):
            edit_frame = int(schedule_frames[j])
            inst = int(instructions[j])
            input_src = objects_arr[j]
            target_src = objects_arr[j + 1]
            q = select_queries(input_src, np.asarray(traj_pfrac[j]), edit_frame)
            branch = "collision" if inst == 1 else "isolated"
            new_contact = -1
            if inst == 1:
                cf_candidates = np.where(contacts_arr[j + 1, edit_frame:] > 0)[0]
                if cf_candidates.size:
                    new_contact = int(edit_frame + cf_candidates[0])
            labels = build_labels(
                input_src,
                target_src,
                q["qnat"],
                T,
                edit_frame,
                branch,
                new_contact,
            )
            causal_np[b, j] = labels.astype(bool)
            steps.append(
                {
                    "step": j + 1,
                    "edit_frame": edit_frame,
                    "instruction": inst,
                    "branch": branch,
                    "query_natural": [int(x) for x in q["qnat"]],
                    "seed_cell": int(q["seed_cell"]),
                    "seed_row": int(q["seed_row"]),
                    "seed_col": int(q["seed_col"]),
                    "contact_frame_new": int(new_contact),
                    "positive_rate": float(labels.mean()),
                }
            )
        all_steps.append(steps)
        if b == 0 or (b + 1) % 4 == 0:
            print(
                f"[{split} T={T}] simulated {b + 1}/{n_base} base states "
                f"({time.perf_counter() - t0:.1f}s) contact_rates_K8={traj_contacts[8].mean():.2f}",
                flush=True,
            )
    sim.close()

    n_frames = n_base * 9 * T
    flat_frames = np.stack(frames_list).reshape(n_frames, 96, 96, 3)
    objects_all = np.stack(objects_list)
    pfrac_all = np.stack(pfrac_list)
    bfrac_all = np.stack(bfrac_list)
    contacts_all = np.stack(contacts_list)
    del frames_list, objects_list, pfrac_list, bfrac_list, contacts_list
    gc.collect()

    features = np.empty((n_frames, TOKENS_PER_FRAME, LATENT_DIM), dtype=np.float16)
    t_extract = time.perf_counter()
    extract_features_flat(vit, flat_frames, features, device, batch_size=args.vit_batch)
    extract_seconds = time.perf_counter() - t_extract
    del flat_frames
    gc.collect()

    N = T * TOKENS_PER_FRAME
    latent = torch.from_numpy(features.reshape(n_base, 9, N, LATENT_DIM))
    objects_t = torch.from_numpy(objects_all.reshape(n_base, 9, N))
    causal_t = torch.from_numpy(causal_np)
    contacts_t = torch.from_numpy(contacts_all)
    pfrac_t = torch.from_numpy(pfrac_all)  # [n,9,T,4,8] for audit/reproducibility
    bfrac_t = torch.from_numpy(bfrac_all)
    del features, objects_all, pfrac_all, bfrac_all, contacts_all
    gc.collect()

    payload = {
        "version": "v3.0",
        "split": split,
        "T": int(T),
        "seq_len": int(N),
        "n_base": int(n_base),
        "schedule_frames": torch.tensor(SCHEDULE[T], dtype=torch.int16),
        "latent": latent,  # [n_base, 9 (K=0..8), N, 1024] FP16, natural order
        "objects": objects_t,  # [n_base, 9, N] uint8
        "contacts": contacts_t,  # [n_base, 9, T] bool
        "pfrac": pfrac_t.half(),
        "bfrac": bfrac_t.half(),
        "causal_targets": causal_t,  # [n_base, 8, N] bool for transition K=j -> j+1
    }
    return {
        "payload": payload,
        "base_meta": base_meta,
        "steps": all_steps,
        "extract_seconds": extract_seconds,
        "elapsed_seconds": time.perf_counter() - t0,
    }


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_available_disk(min_free_gb=25.0)
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("V3 cascading data preparation requires CUDA torch.")
    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    v2_train, v2_val = load_v2_base_pairs()
    pools = {"train": v2_train, "eval": v2_val}
    starts = {"train_t32": 0, "train_t64": 32, "eval_t32": 0, "eval_t64": 32}
    weights = ensure_vit_weights()
    vit = build_vit(weights, device)
    manifest_path = out_dir / "cascading_manifest_v3.json"
    manifest: Dict[str, Any] = {
        "version": "v3.0",
        "description": "Cumulative K=1..8 cascading Push-T interventions from V2 pair initial states.",
        "raw_frames_persisted": False,
        "source": "read-only V2 pairs_v2.jsonl initial_state + local gym-pusht + frozen ViT-L/16",
        "schedule_frames": SCHEDULE,
        "files": {},
        "groups": {},
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print("=" * 80)
    print("Inc-JEPA V3.0 cascading data preparation (K=1..8, Seq=1024/2048)")
    print("=" * 80)
    for split in args.splits:
        for T in args.lengths:
            name = f"{split}_t{T}"
            out_path = out_dir / f"cascade_{name}_v3.pt"
            if out_path.exists() and not args.force:
                print(f"[skip] {out_path} exists (use --force to rebuild)")
                continue
            n_base = SPECS[split][f"t{T}"]
            build = build_split_file(
                split,
                T,
                pools[split],
                starts[name],
                n_base,
                device,
                vit,
                args,
            )
            torch.save(build["payload"], out_path)
            meta_path = out_dir / f"cascade_{name}_meta_v3.json"
            meta = {
                "version": "v3.0",
                "split": split,
                "T": T,
                "seq_len": T * TOKENS_PER_FRAME,
                "n_base": n_base,
                "n_intervention_steps": 8,
                "instructions_alternate_by_base": True,
                "base": build["base_meta"],
                "steps": build["steps"],
                "raw_frames_persisted": False,
                "extract_seconds": build["extract_seconds"],
                "elapsed_seconds": build["elapsed_seconds"],
            }
            write_json(meta_path, meta)
            manifest["files"][name] = {
                "latent_file": str(out_path),
                "meta_file": str(meta_path),
                "size_bytes": out_path.stat().st_size,
                "T": T,
                "seq_len": T * TOKENS_PER_FRAME,
                "split": split,
                "n_base": n_base,
                "n_steps": 8,
            }
            manifest["groups"][name] = {
                "split": split,
                "T": T,
                "seq_len": T * TOKENS_PER_FRAME,
                "n_base": n_base,
                "states_per_base": 9,
                "schedule_frames": SCHEDULE[T],
            }
            write_json(manifest_path, manifest)
            print(
                f"[saved] {out_path} size={out_path.stat().st_size/1024**2:.1f} MiB "
                f"extract={build['extract_seconds']:.1f}s total={build['elapsed_seconds']:.1f}s",
                flush=True,
            )
            del build
            gc.collect()
            torch.cuda.empty_cache()
    report = {
        "status": "ok",
        "version": "v3.0",
        "manifest": str(manifest_path),
        "files": manifest["files"],
        "raw_frames_persisted": False,
        "peak_memory": cuda_memory_report(),
        "environment": collect_environment(),
    }
    report_path = RESULTS_DIR / "stage_prepare_cascading_v3.json"
    write_json(report_path, report)
    print(f"V3 cascading data complete: {report_path}")
    print(f"peak reserved={report['peak_memory']['peak_reserved_gb']:.3f} GiB")


if __name__ == "__main__":
    main()
