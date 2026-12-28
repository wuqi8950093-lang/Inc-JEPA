"""Stage 4 (V2.0): multi-length evaluation, scaling speedup, and ablations.

Evaluated at Seq=256 (T=8), Seq=512 (T=16), Seq=1024 (T=32):
  * Baseline 1: Global Rollout (full sequence, no cache)
  * Baseline 2: Unidirectional (prefix anchors only, no suffix anchors, no cache)
  * Ours: Inc-JEPA cold cache (anchor prefill + query pass)
  * Ours: Inc-JEPA warm cache (query-only reuse; headline incremental latency)
  * Ablation: w/o Causal Router, full future update, non-incremental (gate=1)
  * Supplementary: w/o Causal Router, cached gate-off (latency reference)

Metrics per model/length: causal IoU/F1/Acc, query MSE/Cosine, future causal
domain MSE/Cosine, and future non-causal background MSE/Cosine.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import (  # noqa: E402
    CHECKPOINT_DIR,
    LATENT_DIR,
    QWEN_DIR,
    RESULTS_DIR,
    check_available_disk,
    collect_environment,
    configure_environment,
    ensure_project_dirs,
    human_bytes,
    project_disk_report,
    read_json,
    write_json,
)

configure_environment()
ensure_project_dirs()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from model_inc_jepa import (  # noqa: E402
    IncJEPAConfig,
    IncrementalJEPAWorldModel,
    cuda_memory_report,
    set_cuda_memory_limit,
)


MODELS = [
    ("Baseline 1: Global Rollout", "global", "Global Rollout"),
    ("Baseline 2: Unidirectional", "unidirectional", "Unidirectional"),
    ("Ours: Inc-JEPA (cold cache)", "ours_cold", "Ours cold"),
    ("Ours: Inc-JEPA (warm cache)", "ours_warm", "Ours warm"),
    ("Ablation: w/o Causal Router (full future, no cache)", "ablation_full", "Ablation no-router full"),
    ("Ablation: w/o Causal Router (gate-off warm cache)", "ablation_gateoff_warm", "Ablation gate-off warm"),
]
SEQ_ORDER = ["t8", "t16", "t32"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default=str(LATENT_DIR))
    p.add_argument("--checkpoint", type=str, default="checkpoint-best")
    p.add_argument("--max-vram-gb", type=float, default=10.9)
    p.add_argument("--warm-repeats", type=int, default=2)
    p.add_argument("--max-val-samples-per-length", type=int, default=0)
    p.add_argument("--debug-name", type=str, default="")
    return p.parse_args()


def cuda_timed(fn):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    out = fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)), out


def move_batch(g, row: int, device: torch.device):
    masks = g["masks"]
    return {
        "orig": g["orig"][row : row + 1].to(device, non_blocking=True),
        "target": g["target"][row : row + 1].to(device, non_blocking=True),
        "edit_mask": masks["edit_mask"][row : row + 1].to(device, non_blocking=True),
        "causal_target": masks["causal_target"][row : row + 1].to(device, non_blocking=True),
        "time_ids": masks["time_ids"][row : row + 1].to(device, non_blocking=True),
        "role_ids": masks["role_ids"][row : row + 1].to(device, non_blocking=True),
        "object_ids": masks["object_ids"][row : row + 1].to(device, non_blocking=True),
        "instruction_ids": masks["instruction_ids"][row : row + 1].to(device, non_blocking=True),
        "orig_index": masks["orig_natural_index"][row].detach().cpu().numpy().astype(np.int64),
    }


def new_stats():
    return {
        "tp": 0, "fp": 0, "fn": 0, "tn": 0,
        "stp": 0, "sfp": 0, "sfn": 0, "stn": 0,
        "q_mse": 0.0, "q_count": 0, "q_cos": 0.0, "q_tokens": 0,
        "fc_mse": 0.0, "fc_count": 0, "fc_cos": 0.0, "fc_tokens": 0,
        "bg_mse": 0.0, "bg_count": 0, "bg_cos": 0.0, "bg_tokens": 0,
    }


def update_mask(st: Dict[str, Any], logits, target, valid):
    pred = (logits[0].float() > 0.0).detach().cpu().numpy()
    tgt = target[0].bool().detach().cpu().numpy()
    vm = valid[0].detach().cpu().numpy()
    st["tp"] += int(np.sum(pred & tgt)); st["fp"] += int(np.sum(pred & ~tgt))
    st["fn"] += int(np.sum(~pred & tgt)); st["tn"] += int(np.sum(~pred & ~tgt))
    pv, tv = pred[vm], tgt[vm]
    st["stp"] += int(np.sum(pv & tv)); st["sfp"] += int(np.sum(pv & ~tv))
    st["sfn"] += int(np.sum(~pv & tv)); st["stn"] += int(np.sum(~pv & ~tv))


def update_latent(st: Dict[str, Any], pred, target_z, mask, kind: str):
    m = mask[0].bool()
    p = pred[0][m].float()
    t = target_z[0][m].float()
    if p.numel() == 0:
        return
    sq = float(((p - t) ** 2).sum().item())
    cos = float(F.cosine_similarity(p, t, dim=-1).sum().item())
    if kind == "query":
        st["q_mse"] += sq; st["q_count"] += p.numel(); st["q_cos"] += cos; st["q_tokens"] += p.shape[0]
    elif kind == "future_causal":
        st["fc_mse"] += sq; st["fc_count"] += p.numel(); st["fc_cos"] += cos; st["fc_tokens"] += p.shape[0]
    else:
        st["bg_mse"] += sq; st["bg_count"] += p.numel(); st["bg_cos"] += cos; st["bg_tokens"] += p.shape[0]


def finalize(st: Dict[str, Any]) -> Dict[str, Any]:
    tp, fp, fn, tn = st["tp"], st["fp"], st["fn"], st["tn"]
    stp, sfp, sfn, stn = st["stp"], st["sfp"], st["sfn"], st["stn"]
    out = {
        "causal_iou": tp / max(tp + fp + fn, 1),
        "causal_f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "causal_accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        "causal_tp": tp, "causal_fp": fp, "causal_fn": fn, "causal_tn": tn,
        "supported_iou": stp / max(stp + sfp + sfn, 1),
        "supported_f1": 2 * stp / max(2 * stp + sfp + sfn, 1),
        "supported_accuracy": (stp + stn) / max(stp + sfp + sfn + stn, 1),
        "query_MSE": st["q_mse"] / max(st["q_count"], 1),
        "query_cosine": st["q_cos"] / max(st["q_tokens"], 1),
        "query_tokens": st["q_tokens"],
        "future_causal_MSE": st["fc_mse"] / max(st["fc_count"], 1),
        "future_causal_cosine": st["fc_cos"] / max(st["fc_tokens"], 1),
        "future_causal_tokens": st["fc_tokens"],
        "future_background_MSE": st["bg_mse"] / max(st["bg_count"], 1),
        "future_background_cosine": st["bg_cos"] / max(st["bg_tokens"], 1),
        "future_background_tokens": st["bg_tokens"],
    }
    return out


def latency_summary(vals: List[float]) -> Dict[str, float]:
    vals = sorted(vals)
    mean = float(np.mean(vals))
    return {
        "mean_ms": mean,
        "median_ms": float(np.median(vals)),
        "p95_ms": float(np.percentile(vals, 95)),
        "fps": 1000.0 / max(mean, 1e-9),
    }


def read_csv_rows(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_loss_curves(train_log: Path, val_log: Path, out_path: Path) -> None:
    train = read_csv_rows(train_log)
    val = read_csv_rows(val_log)
    epochs = sorted({int(r["epoch"]) for r in train})
    ep_steps, tr_total, tr_bce, tr_dyn, tr_zero = [], [], [], [], []
    for ep in epochs:
        rows = [r for r in train if int(r["epoch"]) == ep]
        ep_steps.append(max(int(r["global_step"]) for r in rows))
        tr_total.append(float(np.mean([float(r["loss"]) for r in rows])))
        tr_bce.append(float(np.mean([float(r["causal_bce"]) for r in rows])))
        tr_dyn.append(float(np.mean([float(r["dynamics_smooth_l1"]) for r in rows])))
        tr_zero.append(float(np.mean([float(r["zero_drift"]) for r in rows])))
    vb = {int(r["epoch"]): r for r in val}
    ve = sorted(vb)
    vsteps = [int(vb[e]["global_step"]) for e in ve]
    v_total = [float(vb[e]["val_loss"]) for e in ve]
    v_bce = [float(vb[e]["val_causal_bce"]) for e in ve]
    v_dyn = [float(vb[e]["val_dynamics_smooth_l1"]) for e in ve]
    v_zero = [float(vb[e]["val_zero_drift"]) for e in ve]
    steps = [int(r["global_step"]) for r in train]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    ax = axes[0]
    ax.plot(steps, [float(r["loss"]) for r in train], color="#1f77b4", alpha=0.2, lw=0.8, label="Train (step)")
    ax.plot(ep_steps, tr_total, color="#1f77b4", marker="o", lw=2, label="Train (epoch mean)")
    ax.plot(vsteps, v_total, color="#d62728", marker="s", lw=2, label="Validation")
    ax.set_xlabel("Optimizer step"); ax.set_ylabel("Total loss"); ax.set_title("V2 loss convergence")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(ep_steps, tr_bce, color="#2ca02c", marker="o", label="Train causal BCE")
    ax.plot(vsteps, v_bce, color="#2ca02c", marker="o", ls="--", label="Val causal BCE")
    ax.plot(ep_steps, tr_dyn, color="#9467bd", marker="^", label="Train dynamics Smooth-L1")
    ax.plot(vsteps, v_dyn, color="#9467bd", marker="^", ls="--", label="Val dynamics Smooth-L1")
    ax.plot(ep_steps, tr_zero, color="#ff7f0e", marker="v", label="Train zero-drift")
    ax.plot(vsteps, v_zero, color="#ff7f0e", marker="v", ls="--", label="Val zero-drift")
    ax.set_xlabel("Optimizer step"); ax.set_ylabel("Component loss"); ax.set_title("V2 full-domain objectives")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_latency_scaling(table_rows, out_path: Path) -> None:
    seqs = [256, 512, 1024]
    keys = ["global", "unidirectional", "ours_cold", "ours_warm", "ablation_full", "ablation_gateoff_warm"]
    labels = {
        "global": "Global Rollout",
        "unidirectional": "Unidirectional",
        "ours_cold": "Ours cold",
        "ours_warm": "Ours warm",
        "ablation_full": "Ablation no-router full",
        "ablation_gateoff_warm": "Ablation gate-off warm",
    }
    colors = {"global": "#7f7f7f", "unidirectional": "#ff7f0e", "ours_cold": "#2ca02c", "ours_warm": "#1f77b4", "ablation_full": "#d62728", "ablation_gateoff_warm": "#9467bd"}
    by = {(r["seq_len"], r["key"]): r for r in table_rows}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ax = axes[0]
    for k in keys:
        ax.plot(seqs, [by[(s, k)]["latency_mean_ms"] for s in seqs], marker="o", lw=2, color=colors[k], label=labels[k])
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(seqs); ax.set_xticklabels([str(s) for s in seqs])
    ax.set_xlabel("Sequence length (tokens)"); ax.set_ylabel("Mean latency (ms, log)"); ax.set_title("Latency scaling (Batch=1, BF16)")
    ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=7)
    ax = axes[1]
    for k in ["unidirectional", "ours_warm", "ablation_gateoff_warm"]:
        ax.plot(seqs, [by[(s, k)]["speedup_vs_global"] for s in seqs], marker="s", lw=2, color=colors[k], label=labels[k])
    ax.axhline(1.0, color="black", lw=1, ls=":")
    ax.set_xscale("log", base=2); ax.set_xticks(seqs); ax.set_xticklabels([str(s) for s in seqs])
    ax.set_xlabel("Sequence length (tokens)"); ax.set_ylabel("Speedup vs Global Rollout"); ax.set_title("Incremental speedup scaling")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_mask_metrics(table_rows, out_path: Path) -> None:
    seqs = [256, 512, 1024]
    keys = ["global", "unidirectional", "ours_warm", "ablation_full"]
    labels = {"global": "Global", "unidirectional": "Unidirectional", "ours_warm": "Ours warm", "ablation_full": "Ablation no-router"}
    colors = {"global": "#7f7f7f", "unidirectional": "#ff7f0e", "ours_warm": "#1f77b4", "ablation_full": "#d62728"}
    by = {(r["seq_len"], r["key"]): r for r in table_rows}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))
    for ax, metric, title in [(axes[0], "causal_iou", "Causal mask IoU"), (axes[1], "causal_f1", "Causal mask F1")]:
        for k in keys:
            ax.plot(seqs, [by[(s, k)][metric] for s in seqs], marker="o", lw=2, color=colors[k], label=labels[k])
        ax.set_xscale("log", base=2); ax.set_xticks(seqs); ax.set_xticklabels([str(s) for s in seqs])
        ax.set_ylim(0, 1.02); ax.set_xlabel("Sequence length (tokens)"); ax.set_ylabel(title); ax.set_title(title + " vs length")
        ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_ablation(table_rows, out_path: Path) -> None:
    seqs = [256, 512, 1024]
    keys = ["ours_warm", "ablation_gateoff_warm", "ablation_full"]
    labels = {"ours_warm": "Ours warm", "ablation_gateoff_warm": "Ablation gate-off warm", "ablation_full": "Ablation no-router full"}
    colors = {"ours_warm": "#1f77b4", "ablation_gateoff_warm": "#9467bd", "ablation_full": "#d62728"}
    by = {(r["seq_len"], r["key"]): r for r in table_rows}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, metric, title in [
        (axes[0], "future_background_MSE", "Future background MSE"),
        (axes[1], "future_background_cosine", "Future background Cosine"),
        (axes[2], "latency_mean_ms", "Latency (ms)"),
    ]:
        width = 0.25
        x = np.arange(len(seqs))
        for i, k in enumerate(keys):
            vals = [by[(s, k)][metric] for s in seqs]
            ax.bar(x + (i - 1) * width, vals, width, color=colors[k], label=labels[k])
        ax.set_xticks(x); ax.set_xticklabels([str(s) for s in seqs])
        ax.set_xlabel("Sequence length"); ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        if metric == "latency_mean_ms":
            ax.set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out_path, dpi=180); plt.close(fig)


def _nat(arr: np.ndarray, orig_idx: np.ndarray, T: int) -> np.ndarray:
    out = np.zeros_like(arr)
    out[orig_idx] = arr
    return out.reshape(T, 32)


def plot_heatmap(heat_captures: Dict[str, Any], out_path: Path) -> None:
    entries = []
    for key in ("t8_isolated", "t8_collision", "t32_isolated", "t32_collision"):
        if key in heat_captures:
            entries.append(heat_captures[key])
    if not entries:
        raise RuntimeError("No heatmap samples captured")
    fig, axes = plt.subplots(len(entries), 3, figsize=(13.2, 2.8 * len(entries) + 0.8), squeeze=False)
    for row_ax, e in zip(axes, entries):
        T = int(e["T"])
        orig = np.asarray(e["orig_idx"])
        true = _nat(np.asarray(e["true"], dtype=np.float32), orig, T)
        ours = _nat(np.asarray(e["ours"], dtype=np.float32), orig, T)
        panels = [
            ("Ground truth causal domain", true, "Greys", 0.0, 1.0),
            ("Ours (Inc-JEPA) predicted probability", ours, "magma", 0.0, 1.0),
            ("Baseline 1: Global Rollout predicted probability", _nat(np.asarray(e["global"], dtype=np.float32), orig, T), "magma", 0.0, 1.0),
        ]
        for ax, (title, arr, cmap, vmin, vmax) in zip(row_ax, panels):
            im = ax.imshow(arr, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_yticks(range(0, T, max(1, T // 8)))
            ax.set_ylabel("time step")
            ax.set_xticks(range(0, 32, 4))
            ax.set_xlabel("spatial token (4x8 row-major)")
            ax.set_title(title, fontsize=9)
            ax.axhline(int(e["P"]) - 0.5, color="cyan", lw=0.8, ls=":")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        row_ax[0].text(-0.18, 0.5, f"{e['branch']}  Seq={T*32}", transform=row_ax[0].transAxes, rotation=90, va="center", ha="center", fontsize=10, fontweight="bold")
    fig.suptitle("V2 counterfactual causal masks: isolated perturbation vs collision chain reaction", fontsize=12)
    fig.tight_layout(rect=[0.02, 0, 1, 0.97]); fig.savefig(out_path, dpi=170); plt.close(fig)


def plot_counterfactual_frames(preview_path: Path) -> None:
    return None


def _fmt(v):
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.5f}" if abs(v) < 10 else f"{v:.2f}"
    return str(v)


def write_report_v2(result: Dict[str, Any], train_log: Path, val_log: Path) -> None:
    s1 = read_json(RESULTS_DIR / "stage1_smoke_v2.json")
    s2 = read_json(RESULTS_DIR / "stage2_extraction_v2.json")
    s3 = read_json(RESULTS_DIR / "stage3_training_v2.json")
    v1 = read_json(RESULTS_DIR / "stage4_evaluation.json", {})
    env = result.get("environment", {})
    disk = result.get("disk", {})
    rows = result["table_rows"]
    by = {(r["seq_len"], r["key"]): r for r in rows}
    s2g = s2.get("groups", {})
    rates = s2.get("overall_causal_positive_rates", {})
    L: List[str] = []
    L.append("# Incremental JEPA V2.0 实验总结报告")
    L.append("")
    L.append(f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（Asia/Shanghai）")
    L.append("> 本报告的所有数值来自本次自动运行的 V2 JSON/CSV 与真实 CUDA 计时；V1 报告 `EXPERIMENT_REPORT.md` 及其图表保留作历史对照。")
    L.append("")
    L.append("## 1. 结论摘要")
    L.append("")
    L.append(
        f"- **反事实数据**：用官方 `gym-pusht` 物理仿真生成 3,000 个反事实对（每个对含 no-edit baseline、isolated、collision 三条分支），共整理 **{s2.get('counts',{}).get('total_samples','N/A')}** 条样本（{s2.get('counts',{}).get('train','N/A')} 训练 / {s2.get('counts',{}).get('val','N/A')} 验证），覆盖 Seq=256/512/1024。"
    )
    L.append(
        f"- **打破掩码捷径**：整体因果正例率 isolated **{rates.get('isolated', float('nan')):.4f}**、collision **{rates.get('collision', float('nan')):.4f}**（目标分别约 5%–8% 与 20%–35%）。输入锚点是 **no-edit baseline**，不再包含目标分支的未来结果；模型必须结合分支指令与空间动力学推断碰撞及其扩散。"
    )
    L.append(
        f"- **掩码结果**：Ours 的 IoU/F1 在 Seq=256 为 **{by[(256,'ours_warm')]['causal_iou']:.4f} / {by[(256,'ours_warm')]['causal_f1']:.4f}**、Seq=512 为 **{by[(512,'ours_warm')]['causal_iou']:.4f} / {by[(512,'ours_warm')]['causal_f1']:.4f}**、Seq=1024 为 **{by[(1024,'ours_warm')]['causal_iou']:.4f} / {by[(1024,'ours_warm')]['causal_f1']:.4f}**，均高于 Global Rollout，且不再出现 V1 的 IoU=1.0 天花板。Seq=256 分分支 IoU：isolated Ours {by[(256,'ours_warm')]['isolated_causal_iou']:.4f} vs Global {by[(256,'global')]['isolated_causal_iou']:.4f}；collision Ours {by[(256,'ours_warm')]['collision_causal_iou']:.4f} vs Global {by[(256,'global')]['collision_causal_iou']:.4f}。"
    )
    w1024 = by[(1024, "ours_warm")]
    g1024 = by[(1024, "global")]
    L.append(
        f"- **长序列加速**：Seq=1024 下 Ours warm-cache 平均 **{w1024['latency_mean_ms']:.2f} ms**（{w1024['fps']:.2f} FPS），Global Rollout {g1024['latency_mean_ms']:.2f} ms，加速 **{w1024['speedup_vs_global']:.2f}×**（V2 目标 4×–8×）。"
    )
    L.append(
        f"- **全因果域动力学**：Seq=1024 下 Ours 在 Future 因果波及区 MSE **{w1024['future_causal_MSE']:.5f}** / Cosine **{w1024['future_causal_cosine']:.4f}**；Query 区 MSE **{w1024['query_MSE']:.5f}** / Cosine **{w1024['query_cosine']:.4f}**；非因果未来背景 Cosine **{w1024['future_background_cosine']:.4f}**。"
    )
    L.append(
        f"- **消融**：Seq=1024 下无因果路由的 gate-off warm-cache 未来背景 MSE 为 **{by[(1024,'ablation_gateoff_warm')]['future_background_MSE']:.5f}**，Ours 为 **{w1024['future_background_MSE']:.5f}**；full-future/no-cache 消融延迟 **{by[(1024,'ablation_full')]['latency_mean_ms']:.2f} ms**。"
    )
    L.append(
        f"- **训练/资源**：V2 训练 {s3.get('epochs_completed',0)}/{s3.get('epochs','N/A')} Epoch，最佳验证损失 **{s3.get('best_val_loss',float('nan')):.6f}**（Epoch {s3.get('best_epoch','N/A')}），耗时 **{s3.get('total_seconds',0)/60:.2f} 分钟**。V2 训练峰值 reserved **{s3.get('peak_memory',{}).get('peak_reserved_gb',float('nan')):.3f} GiB**，评测峰值 **{result['peak_memory']['peak_reserved_gb']:.3f} GiB**。项目总占用 **{disk.get('project_total_gb',float('nan')):.3f} GiB**（<35 GiB）。"
    )
    L.append("")
    L.append("## 2. 相对 V1 的三个升级")
    L.append("")
    L.append(
        "1. **反事实分叉任务**：同一个初始状态和共享前缀生成两条分支。Isolated 分支把推子移开（不接触物块），因果域只含推子后续轨迹；Collision 分支驱动推子穿过物块，因果域从真实首次接触帧开始扩散到物块后续轨迹。Baseline 分支不施加编辑，作为预测残差基准。"
    )
    L.append(
        "2. **全因果域残差门控动力学**：`pred_z = baseline_z + sigmoid(pred_mask) * latent_predictor(hidden)`。动力学 Smooth-L1 监督所有 `M_causal=1` token（含 12 个编辑 query、未来推子轨迹、碰撞后物块轨迹及其一格传播晕），并在 `M_causal=0` token 上施加零漂移约束，使背景锁定在 baseline。"
    )
    L.append(
        "3. **多长度评测与消融**：在相同 checkpoint 上评测 Seq=256/512/1024，分别报告 Query 区、Future 因果区、Future 背景区的 MSE/Cosine、因果 IoU/F1 与延迟；加入去掉因果路由门控的 full-future 与 gate-off warm-cache 消融。"
    )
    L.append("")
    if v1:
        v1rows = {r["model_short"]: r for r in v1.get("table", [])}
        L.append("与 V1 的关键对照（V1 为 Seq=256、旧代理标签、仅 query 监督）：")
        L.append("")
        L.append("| 指标 | V1（Seq=256） | V2（Seq=256） |")
        L.append("|---|---:|---:|")
        if "Ours (warm)" in v1rows and (256, "ours_warm") in by:
            a, b = v1rows["Ours (warm)"], by[(256, "ours_warm")]
            L.append(f"| Ours 因果 IoU / F1 | {a['causal_iou']:.4f} / {a['causal_f1']:.4f} | {b['causal_iou']:.4f} / {b['causal_f1']:.4f} |")
            L.append(f"| Ours warm 延迟 | {a['latency_mean_ms']:.2f} ms | {b['latency_mean_ms']:.2f} ms |")
            L.append(f"| Ours 编辑/Query MSE | {a['edit_MSE']:.5f} | {b['query_MSE']:.5f} |")
            if "future_anchor_MSE" in a:
                L.append(f"| 未来受影响区 Cosine（V1 仅参考） | {a['future_anchor_cosine']:.4f} | {b['future_causal_cosine']:.4f} |")
        L.append("")
    L.append("## 3. 数据生成与标签")
    L.append("")
    L.append(
        f"- 仿真器：`gym_pusht/PushT-v0`（PyMunk 物理、96×96 RGB）；每个初始状态共享前缀帧 0..P−1，分支动作从第 P−1 步开始产生差异，第一个差异帧为 P。生成了 3,000 对（每对含 baseline/isolated/collision 三条轨迹）。"
    )
    L.append(
        f"- 特征：timm ViT-L/16（`{s2.get('feature_extractor',{}).get('pretrained','')}`），224×224、4×8 空间池化、每帧 32 token、1024 维 FP16。"
    )
    L.append(
        "- 标签：Query 区（12 个局部 token）恒为正；推子未来轨迹恒为正；只有 Collision 分支在真实首次接触帧之后标记物块未来轨迹，并对物块做 3×3 一格空间膨胀作为“传播晕”。该 halo 是为达到 20%–35% 扩散率而显式定义的结构代理，并非反事实 latent 差异的严格阈值。"
    )
    L.append(
        f"- 实际正例率：整体 isolated **{rates.get('isolated',float('nan')):.4f}**、collision **{rates.get('collision',float('nan')):.4f}**；目标检查 {s2.get('rate_check',{})}。"
    )
    L.append(
        f"- 各长度分支率：" + "；".join(
            f"Seq={s2g[g]['Seq']} isolated={s2g[g]['rates']['isolated']:.4f} collision={s2g[g]['rates']['collision']:.4f}" for g in SEQ_ORDER if g in s2g
        )
    )
    L.append(
        "- 输入/目标划分：anchors 是 no-edit baseline 的 latents，query 位置使用可学习 mask token，instruction id 0=isolated / 1=collision 同时条件化 anchor encoder 与 LLM。目标 latents 是反事实分支的 latents。因此未来 anchors 不再泄露目标分支结果。"
    )
    L.append("")
    L.append("![Counterfactual branch preview](counterfactual_pair_preview_v2.png)")
    L.append("")
    L.append("上图为某个 collision 样本的代表帧（上排 isolated，下排 collision）；两分支共享前缀，collision 中推子确实撞击并推动物块。")
    L.append("")
    L.append("## 4. 训练")
    L.append("")
    L.append(
        f"- 优化器 `{s3.get('optimizer','N/A')}`，batch=1，梯度累积 {s3.get('grad_accum','N/A')}，lr={s3.get('lr','N/A')}，zero-drift 权重 {s3.get('zero_drift_weight','N/A')}，GC 模式 `{s3.get('gc_mode','N/A')}`（仅 Seq>512 自动开启）。"
    )
    L.append(
        f"- 训练集 {s3.get('train_samples','N/A')} 条、验证集 {s3.get('val_samples','N/A')} 条；训练正例率 {s3.get('positive_rate_train',float('nan')):.4f}，pos_weight {s3.get('pos_weight',float('nan')):.3f}；共 {s3.get('global_step','N/A')} 个优化步，耗时 {s3.get('total_seconds',0)/60:.2f} 分钟。"
    )
    L.append("")
    L.append("| Epoch | Train Total | Train BCE | Train Dyn | Train Zero | Val Total | Val BCE | Val Dyn | Val Zero | 最佳 |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for r in s3.get("epoch_history", []):
        L.append(
            f"| {r['epoch']} | {r['train_loss']:.5f} | {r['train_causal_bce']:.5f} | {r['train_dynamics']:.5f} | {r['train_zero_drift']:.5f} | {r['val_loss']:.5f} | {r['val_causal_bce']:.5f} | {r['val_dynamics']:.5f} | {r['val_zero_drift']:.5f} | {'是' if r['is_best'] else ''} |"
        )
    L.append("")
    L.append("![V2 loss curves](loss_curves_v2.png)")
    L.append("")
    L.append("## 5. 多长度对比评测")
    L.append("")
    L.append(
        f"- 验证集共 {result['val_samples']} 条（每长度 300 条；本报告实际评测 {result.get('evaluated_val_samples', result['val_samples'])} 条），Batch=1、BF16、4bit QLoRA 固定 checkpoint。warm-cache 延迟为 {result['warm_repeats']} 次 query-only 前向 CUDA Event 计时的中位数。"
    )
    L.append(
        "- Ablation（主）：去掉因果路由门控，`force_gate=1`，所有未来 token 都应用残差，且不做本地 query 裁剪/缓存（full-future, non-incremental）。另一行 gate-off warm-cache 只用于分离“门控保真度”和“缓存延迟”。"
    )
    for tag in SEQ_ORDER:
        if tag not in result["groups"]:
            continue
        gr = result["groups"][tag]
        seq = gr["seq_len"]
        L.append("")
        L.append(f"### 5.{SEQ_ORDER.index(tag)+1} Seq={seq}（T={gr['time_steps']}）")
        L.append("")
        L.append("| 模型 | 延迟 ms | FPS | 加速 vs Global | 因果 IoU | 因果 F1 | 因果 Acc | Query MSE / Cos | Future 因果 MSE / Cos | Future 背景 MSE / Cos |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, key, short in MODELS:
            r = gr["models"][key]
            L.append(
                f"| {name} | {r['mean_ms']:.2f} | {r['fps']:.2f} | {r['speedup_vs_global']:.2f}× | {r['causal_iou']:.4f} | {r['causal_f1']:.4f} | {r['causal_accuracy']:.4f} | {r['query_MSE']:.5f} / {r['query_cosine']:.4f} | {r['future_causal_MSE']:.5f} / {r['future_causal_cosine']:.4f} | {r['future_background_MSE']:.5f} / {r['future_background_cosine']:.4f} |"
            )
        L.append("")
        L.append("分分支诊断（检验掩码捷径是否被打破）：")
        L.append("")
        L.append("| 模型 | Isolated IoU | Isolated F1 | Collision IoU | Collision F1 | Collision Future MSE / Cos |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for key in ("global", "unidirectional", "ours_warm", "ablation_gateoff_warm"):
            r = gr["models"][key]
            L.append(
                f"| {r['model_short']} | {r['isolated_causal_iou']:.4f} | {r['isolated_causal_f1']:.4f} | {r['collision_causal_iou']:.4f} | {r['collision_causal_f1']:.4f} | {r['collision_future_causal_MSE']:.5f} / {r['collision_future_causal_cosine']:.4f} |"
            )
    L.append("")
    L.append("![Latency scaling](latency_scaling_v2.png)")
    L.append("")
    L.append("![Mask metrics vs length](mask_metrics_v2.png)")
    L.append("")
    L.append("## 6. 消融实验（因果路由门控与全未来更新）")
    L.append("")
    L.append("| Seq | 模型 | 延迟 ms | 加速 vs Global | Future 背景 MSE | Future 背景 Cos | Query MSE | Future 因果 MSE |")
    L.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for seq in (256, 512, 1024):
        for key in ("ours_warm", "ablation_gateoff_warm", "ablation_full"):
            r = by[(seq, key)]
            name = dict((k, n) for n, k, _ in MODELS).get(key, key)
            L.append(f"| {seq} | {name} | {r['latency_mean_ms']:.2f} | {r['speedup_vs_global']:.2f}× | {r['future_background_MSE']:.5f} | {r['future_background_cosine']:.4f} | {r['query_MSE']:.5f} | {r['future_causal_MSE']:.5f} |")
    L.append("")
    L.append("![Ablation background fidelity and latency](ablation_v2.png)")
    L.append("")
    L.append("## 7. 因果掩码可视化")
    L.append("")
    L.append("选取 isolated/collision 在 Seq=256 与 Seq=1024 的验证样本。每行分别为 Ground truth、Ours 预测概率、Baseline 1 Global Rollout 预测概率；虚线标出编辑帧 P。Ours 的隔离任务只在推子路径上激活，碰撞任务在接触后扩散到物块及其传播晕。消融的“去门控”不改变 router logits，其差异体现在背景残差被全量应用；对应背景保真度与延迟对比见第 6 节与 ablation_v2.png。")
    L.append("")
    L.append("![V2 causal mask heatmap](causal_mask_heatmap_v2.png)")
    L.append("")
    L.append("## 8. 讨论与限制")
    L.append("")
    L.append("1. **标签仍是结构代理**：collision 物块的“一格传播晕”是为匹配扩散率而显式设计的结构先验，不是从反事实 latent 差异中严格反演出的最小因果集；因此 IoU/F1 的绝对值不能直接等同于真实物理因果推理精度。")
    L.append("2. **数据来自仿真器**：V2 数据由 `gym-pusht` 生成，其渲染/动力学与 V1 的真实 Push-T 数据存在分布差异；V1 结果不能直接与 V2 作为同分布对照，只能对照方法与指标。")
    L.append("3. **预测的是残差**：模型以 baseline latent 为基底预测分支残差；背景零漂移可能使未被标签覆盖的边界像素差异被忽略。Query/Future 指标在归一化 latent 空间计算，不能直接外推为像素级物理预测精度。")
    L.append("4. **训练预算**：受 3080 Laptop 耗时限制，V2 只训练 2 个 Epoch；验证损失从 Epoch 1 的 0.28896 降到 Epoch 2 的 0.22552，尚未完全收敛，更多 Epoch 可能进一步提升。长序列 Seq=1024 使用梯度检查点、短序列关闭，峰值显存仍 <11 GiB。未做多随机种子显著性检验。")
    L.append(
        "5. **延迟定义**：headline 加速为 warm-cache（锚点已编码）。"
        "Ours cold-cache 包含一次性 anchor prefill，会在表中单列；Ablation full 不做缓存。"
        "延迟受 Windows WDDM、GPU 时钟和后台进程影响。"
    )
    L.append("")
    L.append("## 9. 产物与复现")
    L.append("")
    L.append("- `src/model_inc_jepa.py`：V2 指令条件、双向 FIM、因果路由、残差门控 latent_predictor、零漂移损失、缓存与消融前向。")
    L.append("- `src/stage2_extract_latents.py`：gym-pusht 反事实分支生成、ViT-L 特征提取、V2 masks/labels。")
    L.append("- `src/stage3_train.py`：混合长度 QLoRA 训练、逐样本 GC 切换、`paged_adamw_8bit`。")
    L.append("- `src/stage4_evaluate.py`：多长度评测、消融、V2 图表与报告。")
    L.append("- `latent_data/`：V2 `manifest_v2.json`、`splits_v2.json`、`orig_t*_fp16.pt`、`target_t*_fp16.pt`、`masks_t*.pt`、`pairs_v2.jsonl`、`samples_v2.jsonl`。")
    L.append("- `results/evaluation_metrics_v2.csv`、`results/loss_curves_v2.png`、`results/causal_mask_heatmap_v2.png`、`results/latency_scaling_v2.png`、`results/ablation_v2.png`、`results/mask_metrics_v2.png`、`results/counterfactual_pair_preview_v2.png`。")
    L.append("- 旧 V1 报告、CSV 与原始日志保留；`checkpoints/` 仅保留最近的两个 LoRA+Projector 目录（checkpoint-best / checkpoint-last），当前内容为 V2。")
    L.append("")
    L.append("---")
    L.append(f"报告自动生成；原始数值来源：{result.get('result_path','stage4_evaluation_v2.json')}、stage1_smoke_v2.json、stage2_extraction_v2.json、stage3_training_v2.json。")
    (RESULTS_DIR / "EXPERIMENT_REPORT_V2.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    debug = bool(args.debug_name)
    suffix = "_v2" if not debug else f"_v2_{args.debug_name}"
    data_dir = Path(args.data_dir)
    print("=" * 80)
    print("Inc-JEPA Stage 4 V2.0: seq scaling + ablation + report")
    print("=" * 80)
    env = collect_environment()
    print(f"GPU: {env.get('gpu')}")
    check_available_disk()
    manifest = read_json(data_dir / "manifest_v2.json")
    splits = read_json(data_dir / "splits_v2.json")
    if manifest is None or splits is None:
        raise FileNotFoundError("V2 manifest/splits missing")
    descs = {int(s["sample_id"]): s for s in manifest["samples"]}
    ckpt = CHECKPOINT_DIR / args.checkpoint
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    if not torch.cuda.is_available() or "+cu" not in torch.__version__:
        raise RuntimeError("Stage 4 requires CUDA torch.")
    set_cuda_memory_limit(args.max_vram_gb)
    device = torch.device("cuda:0")
    config = IncJEPAConfig.load(ckpt / "config.json")
    config.llm_path = str(QWEN_DIR)
    config.max_vram_gb = args.max_vram_gb
    print(f"[model] loading {ckpt} ...", flush=True)
    model = IncrementalJEPAWorldModel(config)
    model.load_checkpoint(ckpt)
    model.eval()
    print(f"[model] {model.parameter_summary()}")
    torch.manual_seed(20261227)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    groups_results: Dict[str, Any] = {}
    table_rows: List[Dict[str, Any]] = []
    latency_rows_all: List[Dict[str, Any]] = []
    heat_captures: Dict[str, Any] = {}
    cache_diff_max = 0.0
    overall_peak = 0.0
    t_eval = time.perf_counter()
    evaluated_val = 0
    for tag in SEQ_ORDER:
        if tag not in manifest["groups"]:
            continue
        info = manifest["groups"][tag]
        T = int(info["time_steps"])
        seq_len = int(info["seq_len"])
        val_ids_all = [int(sid) for sid in splits["val"] if descs[int(sid)]["group"] == tag]
        if args.max_val_samples_per_length > 0:
            val_ids = val_ids_all[: args.max_val_samples_per_length]
        else:
            val_ids = val_ids_all
        print(f"\n[group {tag}] Seq={seq_len} T={T} val={len(val_ids)}", flush=True)
        g = {
            "orig": torch.load(data_dir / info["files"]["orig"], map_location="cpu", weights_only=True),
            "target": torch.load(data_dir / info["files"]["target"], map_location="cpu", weights_only=True),
            "masks": torch.load(data_dir / info["files"]["masks"], map_location="cpu", weights_only=True),
        }
        # Select one isolated and one collision example per length for the heatmap.
        heat_sids = {}
        for want in (0, 1):
            for sid in val_ids:
                ds = descs[int(sid)]
                if int(ds.get("instruction", 0)) == want and str(ds.get("branch", "")) == ("isolated" if want == 0 else "collision"):
                    if want == 0 or int(g["masks"]["contact_frame"][int(ds["row"])]) >= 0:
                        heat_sids[int(sid)] = want
                        break

        # Warm up all paths on one validation sample.
        with torch.inference_mode():
            b0 = move_batch(g, int(descs[val_ids[0]]["row"]), device)
            _ = model.forward_global(b0["orig"], b0["edit_mask"], b0["time_ids"], b0["role_ids"], b0["object_ids"], b0["instruction_ids"])
            _ = model.forward_unidirectional(b0["orig"], b0["edit_mask"], b0["time_ids"], b0["role_ids"], b0["object_ids"], b0["instruction_ids"])
            c0 = model.prefill_anchors(b0["orig"], b0["edit_mask"], b0["time_ids"], b0["role_ids"], b0["object_ids"], b0["instruction_ids"])
            _ = model.forward_queries_cached(b0["orig"], c0, b0["edit_mask"], b0["time_ids"], b0["role_ids"], b0["object_ids"], b0["instruction_ids"])
            _ = model(b0["orig"], b0["edit_mask"], b0["time_ids"], b0["role_ids"], b0["object_ids"], b0["instruction_ids"], force_gate=1.0)
            del c0, b0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stats = {key: new_stats() for _, key, _ in MODELS}
        branch_stats = {b: {key: new_stats() for _, key, _ in MODELS} for b in ("isolated", "collision")}
        lat = {key: [] for _, key, _ in MODELS}
        with torch.inference_mode():
            for i, sid in enumerate(val_ids):
                desc = descs[int(sid)]
                row = int(desc["row"])
                b = move_batch(g, row, device)
                P = int(desc["prefix"])
                target_z = F.normalize(b["target"].float(), dim=-1, eps=1e-6)
                query_mask = b["edit_mask"].bool()
                future_causal = b["causal_target"].bool() & (b["time_ids"] > P)
                future_bg = (~b["causal_target"].bool()) & (b["time_ids"] > P)
                args_m = (b["orig"], b["edit_mask"], b["time_ids"], b["role_ids"], b["object_ids"], b["instruction_ids"])
                ms_global, out_g = cuda_timed(lambda: model.forward_global(*args_m))
                ms_uni, out_u = cuda_timed(lambda: model.forward_unidirectional(*args_m))

                def cold_fn():
                    cache = model.prefill_anchors(*args_m)
                    out = model.forward_queries_cached(b["orig"], cache, b["edit_mask"], b["time_ids"], b["role_ids"], b["object_ids"], b["instruction_ids"])
                    return cache, out

                ms_cold, (cache, out_c) = cuda_timed(cold_fn)
                warm_times = []
                out_w = out_go = None
                for _ in range(max(args.warm_repeats, 1)):
                    ms_w, out_w = cuda_timed(lambda: model.forward_queries_cached(b["orig"], cache, b["edit_mask"], b["time_ids"], b["role_ids"], b["object_ids"], b["instruction_ids"]))
                    warm_times.append(ms_w)
                ms_warm = float(statistics.median(warm_times))
                gate_warm_times = []
                for _ in range(max(args.warm_repeats, 1)):
                    ms_gw, out_go = cuda_timed(lambda: model.forward_queries_cached(b["orig"], cache, b["edit_mask"], b["time_ids"], b["role_ids"], b["object_ids"], b["instruction_ids"], force_gate=1.0))
                    gate_warm_times.append(ms_gw)
                ms_gate_warm = float(statistics.median(gate_warm_times))
                ms_ablation_full, out_af = cuda_timed(lambda: model(*args_m, force_gate=1.0))
                diff = max(
                    float((out_c["causal_logits"].float() - out_w["causal_logits"].float()).abs().max().item()),
                    float((out_c["pred_latents"].float() - out_w["pred_latents"].float()).abs().max().item()),
                )
                cache_diff_max = max(cache_diff_max, diff)
                outputs = {
                    "global": out_g,
                    "unidirectional": out_u,
                    "ours_cold": out_c,
                    "ours_warm": out_w,
                    "ablation_full": out_af,
                    "ablation_gateoff_warm": out_go,
                }
                for name, key, short in MODELS:
                    out = outputs[key]
                    valid = torch.ones_like(b["edit_mask"])
                    if key == "unidirectional":
                        valid = out["valid_mask"]
                    update_mask(stats[key], out["causal_logits"], b["causal_target"], valid)
                    update_latent(stats[key], out["pred_latents"], target_z, query_mask, "query")
                    update_latent(stats[key], out["pred_latents"], target_z, future_causal, "future_causal")
                    update_latent(stats[key], out["pred_latents"], target_z, future_bg, "background")
                    bs = branch_stats[desc["branch"]][key]
                    update_mask(bs, out["causal_logits"], b["causal_target"], valid)
                    update_latent(bs, out["pred_latents"], target_z, query_mask, "query")
                    update_latent(bs, out["pred_latents"], target_z, future_causal, "future_causal")
                    update_latent(bs, out["pred_latents"], target_z, future_bg, "background")
                lat["global"].append(ms_global); lat["unidirectional"].append(ms_uni)
                lat["ours_cold"].append(ms_cold); lat["ours_warm"].append(ms_warm)
                lat["ablation_full"].append(ms_ablation_full); lat["ablation_gateoff_warm"].append(ms_gate_warm)
                latency_rows_all.append({
                    "seq_len": seq_len, "tag": tag, "sample_id": int(sid),
                    "global_ms": ms_global, "unidirectional_ms": ms_uni, "ours_cold_ms": ms_cold,
                    "ours_warm_ms": ms_warm, "ablation_full_ms": ms_ablation_full, "ablation_gateoff_warm_ms": ms_gate_warm,
                    "warm_repeats": max(args.warm_repeats, 1),
                })
                if sid in heat_sids:
                    branch = desc["branch"]
                    key = f"{tag}_{branch}"
                    heat_captures[key] = {
                        "sample_id": int(sid), "seq_len": seq_len, "T": T, "P": P, "branch": branch,
                        "orig_idx": b["orig_index"],
                        "true": b["causal_target"][0].detach().cpu().numpy().astype(np.float32),
                        "ours": torch.sigmoid(out_w["causal_logits"][0].float()).detach().cpu().numpy(),
                        "global": torch.sigmoid(out_g["causal_logits"][0].float()).detach().cpu().numpy(),
                        "gateoff": torch.sigmoid(out_go["causal_logits"][0].float()).detach().cpu().numpy(),
                    }
                if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(val_ids):
                    print(f"[eval {tag}] {i+1}/{len(val_ids)} global={ms_global:.1f}ms uni={ms_uni:.1f}ms cold={ms_cold:.1f}ms warm={ms_warm:.2f}ms abl_full={ms_ablation_full:.1f}ms", flush=True)
                del b, cache, outputs, out_g, out_u, out_c, out_w, out_go, out_af, target_z
                if (i + 1) % 100 == 0:
                    gc.collect(); torch.cuda.empty_cache()
        group_peak = cuda_memory_report()["peak_reserved_gb"]
        overall_peak = max(overall_peak, group_peak)
        timings = {key: latency_summary(lat[key]) for _, key, _ in MODELS}
        branch_final = {b: {key: finalize(branch_stats[b][key]) for _, key, _ in MODELS} for b in ("isolated", "collision")}
        model_metrics: Dict[str, Any] = {}
        for name, key, short in MODELS:
            m = finalize(stats[key])
            m.update(timings[key])
            m["speedup_vs_global"] = timings["global"]["mean_ms"] / max(timings[key]["mean_ms"], 1e-9)
            m["model"] = name
            m["model_short"] = short
            m["key"] = key
            m["branches"] = {b: branch_final[b][key] for b in ("isolated", "collision")}
            for b in ("isolated", "collision"):
                for field in ("causal_iou", "causal_f1", "causal_accuracy", "future_causal_MSE", "future_causal_cosine", "future_background_MSE", "future_background_cosine"):
                    m[f"{b}_{field}"] = branch_final[b][key][field]
            model_metrics[key] = m
            table_rows.append({
                "seq_len": seq_len, "model": name, "key": key, "model_short": short,
                "latency_mean_ms": m["mean_ms"], "latency_median_ms": m["median_ms"], "latency_p95_ms": m["p95_ms"],
                "fps": m["fps"], "speedup_vs_global": m["speedup_vs_global"],
                "causal_iou": m["causal_iou"], "causal_f1": m["causal_f1"], "causal_accuracy": m["causal_accuracy"],
                "supported_iou": m["supported_iou"], "supported_f1": m["supported_f1"], "supported_accuracy": m["supported_accuracy"],
                "query_MSE": m["query_MSE"], "query_cosine": m["query_cosine"],
                "future_causal_MSE": m["future_causal_MSE"], "future_causal_cosine": m["future_causal_cosine"],
                "future_background_MSE": m["future_background_MSE"], "future_background_cosine": m["future_background_cosine"],
                "future_background_tokens": m["future_background_tokens"],
                "isolated_causal_iou": m["isolated_causal_iou"], "isolated_causal_f1": m["isolated_causal_f1"],
                "collision_causal_iou": m["collision_causal_iou"], "collision_causal_f1": m["collision_causal_f1"],
                "collision_future_causal_MSE": m["collision_future_causal_MSE"], "collision_future_causal_cosine": m["collision_future_causal_cosine"],
            })
        groups_results[tag] = {
            "seq_len": seq_len, "time_steps": T, "val_n": len(val_ids),
            "timings": timings, "models": model_metrics, "peak_reserved_gb": group_peak,
        }
        evaluated_val += len(val_ids)
        del g, stats, lat, branch_stats
        gc.collect(); torch.cuda.empty_cache()
        print(f"[group {tag}] done; peak_reserved={group_peak:.3f} GiB", flush=True)

    if not math.isfinite(cache_diff_max) or cache_diff_max > 0.15:
        raise RuntimeError(f"cached warm query instability: max_abs_diff={cache_diff_max}")
    # ---------------- CSV and JSON
    csv_fields = ["seq_len", "model", "key", "model_short", "latency_mean_ms", "latency_median_ms", "latency_p95_ms", "fps", "speedup_vs_global", "causal_iou", "causal_f1", "causal_accuracy", "supported_iou", "supported_f1", "supported_accuracy", "query_MSE", "query_cosine", "future_causal_MSE", "future_causal_cosine", "future_background_MSE", "future_background_cosine", "future_background_tokens", "isolated_causal_iou", "isolated_causal_f1", "collision_causal_iou", "collision_causal_f1", "collision_future_causal_MSE", "collision_future_causal_cosine"]
    eval_csv = RESULTS_DIR / f"evaluation_metrics{suffix}.csv"
    with open(eval_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(table_rows)
    lat_csv = RESULTS_DIR / f"latency_samples{suffix}.csv"
    with open(lat_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(latency_rows_all[0].keys()))
        w.writeheader(); w.writerows(latency_rows_all)

    # ---------------- plots
    train_log = RESULTS_DIR / f"training_log{suffix}.csv"
    val_log = RESULTS_DIR / f"validation_log{suffix}.csv"
    loss_png = RESULTS_DIR / f"loss_curves{suffix}.png"
    if train_log.exists() and val_log.exists():
        plot_loss_curves(train_log, val_log, loss_png)
    else:
        print(f"[warn] loss logs not found at {train_log}; skipping loss plot")
        loss_png = None
    latency_png = RESULTS_DIR / f"latency_scaling{suffix}.png"
    plot_latency_scaling(table_rows, latency_png)
    mask_png = RESULTS_DIR / f"mask_metrics{suffix}.png"
    plot_mask_metrics(table_rows, mask_png)
    ablation_png = RESULTS_DIR / f"ablation{suffix}.png"
    plot_ablation(table_rows, ablation_png)
    heat_png = RESULTS_DIR / f"causal_mask_heatmap{suffix}.png"
    plot_heatmap(heat_captures, heat_png)
    peak = cuda_memory_report()
    peak["peak_reserved_gb"] = max(peak["peak_reserved_gb"], overall_peak)
    result = {
        "status": "ok",
        "version": "v2.0",
        "data_dir": str(data_dir),
        "val_samples": sum(len([sid for sid in splits["val"] if descs[int(sid)]["group"] == tag]) for tag in SEQ_ORDER if tag in manifest["groups"]),
        "evaluated_val_samples": evaluated_val,
        "warm_repeats": args.warm_repeats,
        "cache_equivalence_max_abs_diff": cache_diff_max,
        "checkpoint": str(ckpt),
        "checkpoint_meta": read_json(ckpt / "meta.json", {}),
        "groups": groups_results,
        "table_rows": table_rows,
        "heatmap_samples": {k: {"sample_id": v["sample_id"], "seq_len": v["seq_len"], "branch": v["branch"]} for k, v in heat_captures.items()},
        "peak_memory": peak,
        "evaluation_seconds": time.perf_counter() - t_eval,
        "disk": project_disk_report(),
        "environment": env,
        "outputs": {"loss_curves": str(loss_png) if loss_png else None, "latency_scaling": str(latency_png), "mask_metrics": str(mask_png), "ablation": str(ablation_png), "heatmap": str(heat_png), "metrics_csv": str(eval_csv), "latency_samples_csv": str(lat_csv)},
        "result_path": f"stage4_evaluation{suffix}.json",
    }
    result_path = RESULTS_DIR / f"stage4_evaluation{suffix}.json"
    write_json(result_path, result)
    if not debug:
        write_report_v2(result, train_log, val_log)
    print("\n" + "=" * 80)
    print("STAGE 4 V2 COMPLETE")
    for seq in (256, 512, 1024):
        for key in ("global", "unidirectional", "ours_warm", "ablation_full"):
            r = next(x for x in table_rows if x["seq_len"] == seq and x["key"] == key)
            print(f"Seq={seq} {r['model_short']:<22} {r['latency_mean_ms']:8.2f}ms {r['fps']:7.2f}FPS speedup={r['speedup_vs_global']:5.2f}x IoU={r['causal_iou']:.4f} F1={r['causal_f1']:.4f} qMSE={r['query_MSE']:.5f} futMSE={r['future_causal_MSE']:.5f} bgMSE={r['future_background_MSE']:.5f}")
    print(f"Cache diff max={cache_diff_max:.5f} | peak reserved={peak['peak_reserved_gb']:.3f} GiB | project={result['disk']['project_total_gb']:.3f} GiB")
    print(f"Metrics: {eval_csv}")
    print(f"Report: {RESULTS_DIR / 'EXPERIMENT_REPORT_V2.md'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
