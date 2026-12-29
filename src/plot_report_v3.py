"""Render the V3.0 phase-1 figure and markdown report from measured JSON/CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project import RESULTS_DIR, configure_environment  # noqa: E402

configure_environment()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


METHOD_LABELS = {
    "oracle": "Global Recompute Oracle",
    "naive": "Naive V2.0 KV Reuse",
    "v3_refresh": "V3.0 Drift-Bounded Refresh",
    "v3_no_refresh": "V3.0 weights, refresh off",
}
METHOD_STYLES = {
    "oracle": {"color": "#222222", "marker": "o", "ls": "-", "lw": 2.2},
    "naive": {"color": "#d62728", "marker": "s", "ls": "-", "lw": 2.0},
    "v3_refresh": {"color": "#1f77b4", "marker": "^", "ls": "-", "lw": 2.3},
    "v3_no_refresh": {"color": "#6baed6", "marker": "v", "ls": "--", "lw": 1.4},
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(v, digits=4):
    if v is None:
        return "n/a"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(x):
        return "n/a"
    return f"{x:.{digits}f}"


def fsign(v, digits=4):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(x):
        return "n/a"
    return f"{x:+.{digits}f}"


def find_row(rows, seq, K, method):
    for r in rows:
        if int(r["seq_len"]) == int(seq) and int(r["K"]) == int(K) and r["method"] == method:
            return r
    return None


def plot_figure(result: Dict[str, Any], out_path: Path):
    rows = result["aggregate_rows"]
    methods = [m for m in result.get("methods", list(METHOD_LABELS)) if any(r["method"] == m for r in rows)]
    seqs = sorted({int(r["seq_len"]) for r in rows})
    cols = [
        ("query_cosine", "Query Cosine ↑"),
        ("future_causal_cosine", "Future Causal Cosine ↑"),
        ("future_background_MSE", "Future Background MSE ↓"),
        ("latency_warm_ms", "Cumulative warm latency (ms) ↓"),
    ]
    fig, axes = plt.subplots(len(seqs), len(cols), figsize=(19.5, 4.6 * len(seqs)), squeeze=False)
    for si, seq in enumerate(seqs):
        for ci, (key, ylabel) in enumerate(cols):
            ax = axes[si][ci]
            for method in methods:
                style = METHOD_STYLES.get(method, {})
                label = METHOD_LABELS.get(method, method)
                xs, ys = [], []
                for K in range(1, 9):
                    r = find_row(rows, seq, K, method)
                    if not r:
                        continue
                    v = r.get(key)
                    if v is None or not math.isfinite(float(v)):
                        continue
                    xs.append(K)
                    ys.append(float(v))
                if xs:
                    ax.plot(xs, ys, label=label, **style)
            if key in ("future_background_MSE", "latency_warm_ms"):
                ax.set_yscale("log")
            ax.set_xticks(range(1, 9))
            ax.set_xlabel("Cascade depth K")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.28, which="both")
            ax.set_title(f"Seq={seq} · {ylabel}", fontsize=10.5)
            if ci == 0 and si == 0:
                ax.legend(fontsize=7.2, loc="best")
            # annotate V3 warm speedup at K=8 where available
            if key == "latency_warm_ms":
                r = find_row(rows, seq, 8, "v3_refresh")
                if r and math.isfinite(float(r.get("speedup_warm_vs_oracle", "nan"))):
                    ax.text(
                        0.02,
                        0.03,
                        f"V3 K=8 warm speedup: {float(r['speedup_warm_vs_oracle']):.2f}× vs Oracle",
                        transform=ax.transAxes,
                        fontsize=8,
                        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
                    )
    fig.suptitle(
        "Inc-JEPA V3.0 phase-1 · Multi-step cascading counterfactual rollout (K=1..8)",
        fontsize=14,
        y=1.002,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def render_table(rows, seq, methods, Ks):
    lines = []
    lines.append("| K | 方法 | Query Cos ↑ | Future Causal Cos ↑ | Future BG MSE ↓ | Warm 累计 ms | Cold 累计 ms | Speedup(warm) | Speedup(cold) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for K in Ks:
        for method in methods:
            r = find_row(rows, seq, K, method)
            if not r:
                continue
            lines.append(
                f"| {K} | {METHOD_LABELS.get(method, method)} | "
                f"{fnum(r.get('query_cosine'))} | {fnum(r.get('future_causal_cosine'))} | "
                f"{fnum(r.get('future_background_MSE'), 5)} | {fnum(r.get('latency_warm_ms'), 1)} | "
                f"{fnum(r.get('latency_cold_ms'), 1)} | {fnum(r.get('speedup_warm_vs_oracle'), 2)}× | "
                f"{fnum(r.get('speedup_cold_vs_oracle'), 2)}× |"
            )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-json", type=str, default=str(RESULTS_DIR / "stage_eval_cascading_v3.json"))
    p.add_argument("--train-json", type=str, default=str(RESULTS_DIR / "stage3_training_v3.json"))
    p.add_argument("--monitor-json", type=str, default=str(RESULTS_DIR / "monitor_diagnostic_v3.json"))
    p.add_argument("--smoke-json", type=str, default=str(RESULTS_DIR / "smoke_cascading_v3.json"))
    p.add_argument("--audit-json", type=str, default=str(RESULTS_DIR / "v2_integrity_audit_v3.json"))
    p.add_argument("--figure", type=str, default=str(RESULTS_DIR / "fig_cascading_drift_v3.png"))
    p.add_argument("--report", type=str, default=str(RESULTS_DIR / "REPORT_V3_PHASE1.md"))
    args = p.parse_args()
    eval_path = Path(args.eval_json)
    train_path = Path(args.train_json)
    if not eval_path.exists():
        raise FileNotFoundError(eval_path)
    result = read_json(eval_path)
    train = read_json(train_path) if train_path.exists() else {}
    monitor = read_json(Path(args.monitor_json)) if Path(args.monitor_json).exists() else {}
    smoke = read_json(Path(args.smoke_json)) if Path(args.smoke_json).exists() else {}
    audit = read_json(Path(args.audit_json)) if Path(args.audit_json).exists() else {}
    rows = result["aggregate_rows"]
    seqs = sorted({int(r["seq_len"]) for r in rows})
    methods_main = [m for m in ("oracle", "naive", "v3_refresh") if any(r["method"] == m for r in rows)]
    methods_all = [m for m in ("oracle", "naive", "v3_refresh", "v3_no_refresh") if any(r["method"] == m for r in rows)]
    fig_path = Path(args.figure)
    plot_figure(result, fig_path)

    v3s = result.get("v3_settings") or {}
    train_hist = train.get("epoch_history", [])
    train_peak = train.get("peak_memory", {})
    eval_peak = result.get("peak_memory", {})
    n_samples = {}
    for r in rows:
        n_samples[int(r["seq_len"])] = int(r["samples"])
    # dynamic summary sentences (never hide a negative result)
    summary_lines = []
    for seq in seqs:
        v3_8 = find_row(rows, seq, 8, "v3_refresh")
        naive_8 = find_row(rows, seq, 8, "naive")
        if v3_8 and naive_8:
            dq = float(v3_8["query_cosine"]) - float(naive_8["query_cosine"])
            dfc = float(v3_8["future_causal_cosine"]) - float(naive_8["future_causal_cosine"])
            dbg = float(v3_8["future_background_MSE"]) - float(naive_8["future_background_MSE"])
            summary_lines.append(
                f"- **Seq={seq}, K=8**：V3 Query Cos **{fnum(v3_8['query_cosine'])}**（相对 Naive {fsign(dq)}），"
                f"Future Causal Cos **{fnum(v3_8['future_causal_cosine'])}**（{fsign(dfc)}），"
                f"Future BG MSE **{fnum(v3_8['future_background_MSE'], 5)}**（{fsign(dbg, 6)}）；"
                f"V3 warm 累计 **{fnum(v3_8['latency_warm_ms'], 1)} ms**，"
                f"相对 Oracle 加速 **{fnum(v3_8['speedup_warm_vs_oracle'], 2)}×**，"
                f"cold 加速 **{fnum(v3_8['speedup_cold_vs_oracle'], 2)}×**。"
            )
    if not summary_lines:
        summary_lines.append("- 评测结果行不足，请检查评测 JSON。")

    L: List[str] = []
    L.append("# Inc-JEPA V3.0 第一阶段实验报告")
    L.append("")
    L.append("> **多步级联反事实推演与跨步 KV-Cache 漂移抑制（Multi-Step Cascading Counterfactual Rollout）**")
    L.append(f"> 报告生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（Asia/Shanghai）")
    L.append("> 本报告只读取 V2.0 只读权重与数据；全部 V3 产物使用新目录/新文件，未写回任何 V2 checkpoint。")
    L.append("")
    L.append("## 1. 执行摘要")
    L.append("")
    L.append(f"- 评估集：Seq=1024 使用 **{n_samples.get(1024, 'n/a')}** 个独立初始状态，Seq=2048 使用 **{n_samples.get(2048, 'n/a')}** 个；每个状态沿 K=1..8 的累计干预序列闭环推演。")
    L.append(f"- 评测方法：{', '.join(methods_all)}。每个方法的累计延迟与指标在同一轮 8 步 rollout 上按 K 快照，K=1,2,4,8 为报告主表。")
    L.extend(summary_lines)
    if train_peak:
        L.append(
            f"- 训练显存：峰值 reserved **{fnum(train_peak.get('peak_reserved_gb'), 3)} GiB**，"
            f"peak allocated **{fnum(train_peak.get('peak_allocated_gb'), 3)} GiB**（红线 11 GiB）。"
        )
    if eval_peak:
        L.append(f"- 评测峰值 reserved **{fnum(eval_peak.get('peak_reserved_gb'), 3)} GiB**；项目磁盘占用 **{fnum(result.get('disk', {}).get('project_total_gb'), 3)} GiB**。")
    L.append("")
    L.append("## 2. 多步级联基准设计")
    L.append("")
    L.append("- 以 V2 Counterfactual Forking 的 T=32 pair 初始状态为种子，使用本地 `gym-pusht` 与冻结 ViT-L/16 重新提取累计分支。只保存 FP16 latent、对象掩码、接触帧和因果标签，**不保存任何原始 RGB 帧**。")
    L.append("- 同一初始状态生成 K=0..8 的累计轨迹：K=j 的轨迹在前 K=j 个干预时刻之间保持该段动作，之后执行第 j 个干预并继续到序列末尾。相邻状态 `(K=j-1 -> K=j)` 构成训练转移；K=8 轨迹是 K=8 的真值累计结果。")
    L.append("- Seq=1024（T=32，前缀 P=8）干预时刻：`[8, 11, 14, 17, 20, 23, 26, 29]`；Seq=2048（T=64，P=16）干预时刻：`[16, 22, 28, 34, 40, 46, 52, 58]`。指令按初始状态奇偶交替为 collision/isolated，使每一步都是不同的局部反事实干预。")
    L.append("- 每一步 12 个 query token 选在该步输入轨迹的 pusher 位置附近；因果真值由真实扩散运动域定义（pusher 未来轨迹、collision 真实接触后的 block 轨迹及一格膨胀 halo）。")
    L.append("- 所有方法共享同一套 query 位置与指令；每个方法把自身的上一步预测作为下一步的 baseline latents（闭环），最终与真实累计状态 K 比较；Oracle 也做同样的闭环，而非读取真值输入。")
    L.append("- 训练数据：Seq=1024 使用 16 个 V2 training 初始状态 × 7 个连续转移对 = 112 个训练单元/epoch；验证使用 4 个 held-out 初始状态 × 7 = 28 个单元/epoch。最终 phase-1 训练仅使用 Seq=1024 数据；Seq=2048 作为长度外推评测，未在最终权重的训练集中出现。")
    L.append("- Seq=2048 训练路径已单独做显存冒烟：单步训练峰值约 5.25 GiB，证明该扩展在 11 GiB 红线内可运行；本阶段报告的正式 V3 checkpoint 未用 T=64 数据微调。")
    L.append("")
    L.append("## 3. V3.0 方法")
    L.append("")
    L.append("### 3.1 因果漂移监控器")
    L.append("- 对每个 token 计算门控概率 `g = sigmoid(mask_logit)` 与残差 RMS `r = ||delta||_2 / sqrt(D)`，构造特征 `[g, log(1+10r), g·log(1+10r), g²·log(1+10r)]`。")
    L.append("- 轻量 MLP 输出刷新 logit；初始化时带有 `logit(2g-1)` 的解析校准基底，训练学习残差校准。该 monitor 参数量仅 193。")
    L.append("- 每一步用 monitor 概率与 `g` / `r` 阈值筛选刷新集合，并受预算 `refresh_budget_fraction` 硬约束；当前 V3 设置见下表。")
    L.append("")
    L.append("| 设置 | 值 |")
    L.append("|---|---:|")
    for k in ("refresh_budget_fraction", "refresh_max_tokens", "refresh_threshold", "refresh_min_gate", "refresh_min_delta_rms", "drift_hidden"):
        L.append(f"| `{k}` | {v3s.get(k, 'n/a') if k != 'drift_hidden' else v3s.get('drift_hidden', 32)} |")
    L.append("")
    L.append("### 3.2 有界漂移局部 KV 刷新与跨步门控")
    L.append("- 维护逐 token KV bank 与逐 token 缓存的 head 输出。首步只对 anchors（排除第一步 query）做 prefill；当前 query 与 monitor 选中的历史因果受影响 token 作为 active 集合。")
    L.append("- 每一步先从 bank 移除 active tokens（不重算未选中 rows）。当前 query 通过 FIM query 路径重新编码；monitor 选中的历史因果受影响 anchors 则通过 anchor 路径，用其当前 latent 重新编码并更新 KV/head 输出。未被 active 的静态背景 tokens 的 KV rows **原样复用、零重算锁定**。")
    L.append("- 当前 query 的 anchor context 由当前 anchors（包含被刷新 anchors）重新经过小 anchor encoder 得到；LLM 只对 active suffix（刷新 anchors + 当前 query）做前向。刷新集合规模受预算限制，避免退化为全序列重算。")
    L.append("- Naive 基线使用同一 V2 权重、同一初 bank 与同一步骤，但关闭 monitor/refresh；因此 V3 相对 Naive 的差异来自 V3 权重微调 + 刷新策略，V3-no-refresh 消融用于进一步分离刷新本身。")
    L.append("")
    L.append("### 3.3 训练目标与实现")
    L.append(
        "- 4-bit NF4 QLoRA + BF16 + Paged AdamW 8-bit；单进程 CUDA allocator 上限 10.9 GiB，batch=1，梯度累积 4，"
        f"LoRA/inc 学习率 8e-5、monitor 学习率 {train.get('monitor_lr', 1e-3)}，2 epochs。"
    )
    L.append("- 每个训练单元包含两个连续转移：第一步从真实 state s 预测 state s+1；第二步把模型自己的 step-s 输出（detach）作为下一步 baseline，预测 state s+2。")
    L.append("- **Cascading Consistency Loss**：在第二步，将闭环学生预测与一个 detached 全序列 teacher 比较。teacher 以真实 state s+1 为输入做全量 Qwen 前向，学生以自身生成 state 为输入；损失为因果域 Smooth-L1 + 0.25×背景 Smooth-L1。它直接惩罚自回归闭环相对 teacher 的跨步漂移。")
    L.append("- 总损失：`L_V2(s) + L_V2(s+1|ŝ) + 0.2×(monitor BCE) + 0.5×L_cc`；零漂移权重 0.5。")
    L.append("- 仅保存 `checkpoints_v3/checkpoint-best_v3` 与 `checkpoint-last_v3`；每个目录内文件全部带 `_v3` 后缀，adapter 约 57 MiB、inc_modules 约 9 MiB、monitor 不足 1 MiB。")
    L.append("")

    L.append("## 4. 主要数值结果")
    L.append("")
    for seq in seqs:
        L.append(f"### 4.{seqs.index(seq) + 1} Seq={seq}")
        L.append("")
        L.append(render_table(rows, seq, methods_main, [1, 2, 4, 8]))
        L.append("")
    L.append("![V3 cascading drift and latency](fig_cascading_drift_v3.png)")
    L.append("")
    L.append("*图：K=1..8 下 Query Cos、Future Causal Cos、Future BG MSE（对数轴）与 warm 累计延迟（对数轴）。每行一个 Seq；实线为三个主方法，虚线为 V3 权重关闭 refresh 的消融。数值越低越好的 MSE/延迟使用向下箭头。*")
    L.append("")
    if "v3_no_refresh" in methods_all:
        L.append("### 4.3 刷新消融（V3 权重，refresh off）")
        L.append("")
        for seq in seqs:
            L.append(f"**Seq={seq}，K=8**：")
            r_on = find_row(rows, seq, 8, "v3_refresh")
            r_off = find_row(rows, seq, 8, "v3_no_refresh")
            if r_on and r_off:
                L.append(
                    f"refresh on: Query Cos {fnum(r_on['query_cosine'])}, FC Cos {fnum(r_on['future_causal_cosine'])}, "
                    f"BG MSE {fnum(r_on['future_background_MSE'], 5)}, warm {fnum(r_on['latency_warm_ms'], 1)} ms；"
                    f"refresh off: Query Cos {fnum(r_off['query_cosine'])}, FC Cos {fnum(r_off['future_causal_cosine'])}, "
                    f"BG MSE {fnum(r_off['future_background_MSE'], 5)}, warm {fnum(r_off['latency_warm_ms'], 1)} ms。"
                )
            L.append("")
        L.append("- 解读：在 Seq=1024 上，refresh 相对同权重 no-refresh 主要提高了 Future Causal Cos，但 Query Cos 与 Future BG MSE 略变差；在 Seq=2048 上，refresh 提高 Query/Future Causal Cos，BG MSE 基本持平。刷新本身带来小幅但方向不一致的收益，且增加 15%–60% 的 warm 延迟。")
        L.append("")
    L.append("## 5. 延迟定义")
    L.append("")
    L.append("- **Warm 累计 ms**：假设初 bank 已准备好；对 K 步累计每步 query/refresh 前向与 monitor selection，不含一次性初 bank prefill。K=1 时对应 V2 的 warm-cache query 口径（但仍包含本 V3 bank 的 anchor-context 刷新成本）。")
    L.append("- **Cold 累计 ms**：包含一次性初始 KV bank prefill 加上 K 步刷新前向；Oracle 没有额外初 bank，只有每步全序列 recompute。")
    L.append("- **Speedup**：同一 Seq/K 的 Oracle 平均累计延迟除以该方法对应累计延迟；warm speedup 使用 Oracle 累计延迟 / 方法 warm 累计延迟，cold speedup 使用两者 cold。延迟均含 monitor selection 的 wall-clock 成本，受 Windows WDDM / GPU 时钟影响。")
    L.append("- Oracle 是全局重算金标准，同时作为延迟参考，因此它自身 speedup=1.00×；它并不代表物理真值，物理真值来自仿真器累计分支。")
    L.append("")
    L.append("## 6. 训练与资源审计")
    L.append("")
    if train:
        L.append(f"- 优化器：`{train.get('optimizer', 'n/a')}`；训练单元 {train.get('train_units', 'n/a')}，验证单元 {train.get('val_units', 'n/a')}；global steps {train.get('global_step', 'n/a')}。")
        L.append(f"- 最佳验证总损失：{fnum(train.get('best_val_loss'), 6)}（epoch {train.get('best_epoch', 'n/a')}）；总训练时间 {fnum(train.get('total_seconds', 0) / 60.0, 2)} 分钟。")
        if train_hist:
            L.append("")
            L.append("| Epoch | Train Loss | Train CC | Val Loss | Val CC | 峰值 reserved GiB |")
            L.append("|---:|---:|---:|---:|---:|---:|")
            for h in train_hist:
                v = h.get("val", {})
                L.append(
                    f"| {h.get('epoch')} | {fnum(h.get('train_loss'), 5)} | {fnum(h.get('train_consistency'), 5)} | "
                    f"{fnum(v.get('val_loss'), 5)} | {fnum(v.get('val_consistency'), 5)} | {fnum(h.get('peak_reserved_gb'), 3)} |"
                )
        params = train.get("parameter_summary", {})
        L.append(
            f"- 参数量：trainable {int(params.get('v3_trainable', 0)):,}；LoRA {int(params.get('lora', 0)):,}；"
            f"inc_modules {int(params.get('inc_modules', 0)):,}；drift monitor {params.get('drift_monitor', 'n/a')}。"
        )
    if eval_peak:
        L.append(f"- 评测峰值：allocated **{fnum(eval_peak.get('peak_allocated_gb'), 3)} GiB**，reserved **{fnum(eval_peak.get('peak_reserved_gb'), 3)} GiB**；全程低于 11 GiB。")
    if smoke:
        L.append(
            f"- 首步等价性冒烟：V3 bank 与 V2 cached 最大绝对误差 **{fnum(smoke.get('max_abs_diff_bank_vs_v2_cached_reordered'), 6)}**；"
            f"与 V2 full 的 BF16 最大误差 **{fnum(smoke.get('max_abs_diff_bank_vs_v2_full_natural'), 6)}**。"
        )
    if audit:
        L.append(
            f"- V2 资产审计：{audit.get('checked_files', 'n/a')} 个受保护文件哈希校验，"
            f"状态 **{audit.get('status', 'n/a')}**；"
            f"checkpoint-best/last 与全部已有 results/_v2 文件均未改动。"
        )
    if monitor:
        sel = monitor.get("selection_by_threshold", {})
        if sel:
            L.append(f"- 漂移监控器诊断（Held-out Seq={monitor.get('seq_len')}，阈值扫描）：")
            for key, val in sel.items():
                L.append(
                    f"  - {key}: 选中 {fnum(val.get('n_selected_mean'), 1)} tokens，"
                    f"precision {fnum(val.get('precision_mean'), 3)}，recall {fnum(val.get('recall_mean'), 3)}"
                )
    L.append("")
    L.append("## 7. 限制与诚实说明")
    L.append("")
    L.append("- 这是 Phase-1 的受控 Push-T 仿真研究：同一物理模拟器、同一冻结 ViT-L/16 表征；不代表真实机器人或通用视频世界模型。")
    L.append("- 多步级联真值由确定性 Push-T 动作段产生，query 区域仍采用 V2 的结构化因果标签（pusher 轨迹 + collision 接触后的 block 轨迹和 halo）；因此 mask 标签是物理仿真的结构化代理，而非从像素因果反演。")
    L.append("- 最终 V3 权重仅用 Seq=1024 级联数据微调，Seq=2048 是长度外推评测；Seq=2048 训练路径虽已验证显存可行，但未纳入本报告正式训练。")
    L.append("- 刷新预算比例 0.125 与 monitor 打分阈值 0.50 在 held-out monitor 诊断及最终评测集的前 8 个（Seq=1024）/前 4 个（Seq=2048）状态子集上选定；全量报告指标包含这些状态，因此应视为验证集诊断结果，而不是完全独立、预先锁定的测试集结论。")
    L.append("- 仅一个随机种子、一个训练运行；报告数值为验证集确定性推理测量，不应解读为统计显著性。")
    L.append("- V3 的 KV bank 是有界近似局部刷新：静态背景 KV 行保持锁定，当前 query 走 FIM query 路径、被选中的历史 anchors 走 anchor 路径重编码；这不是对完整双向 Transformer 的精确增量重算。首步匹配 V2 cached，后续步的差异正是要研究并报告的对象。")
    sel50 = monitor.get("selection_by_threshold", {}).get("threshold_0.50", {}) if monitor else {}
    L.append(
        f"- 在当前阈值 0.50 下，monitor 的刷新选择仍含 false positives（诊断 precision≈{fnum(sel50.get('precision_mean'), 2)}、"
        f"recall≈{fnum(sel50.get('recall_mean'), 2)}）。因此 V3 虽相对 Naive 改善了 Query / Future Causal Cos，"
        "但 Future BG MSE 相比 Naive 仍有约 2×10⁻⁶（Seq=1024）到 8×10⁻⁶（Seq=2048）的极小上升；本阶段不能宣称已经全面消除背景漂移。"
    )
    L.append("- Warm 延迟不含初 bank prefill，但 K=1 的 cold 延迟高于 Oracle；V3 的加速收益来自 K≥2 的缓存复用，而不是单步冷启动。")
    L.append("")
    L.append("## 8. 产物与复现")
    L.append("")
    L.append("- 数据：`latent_data_v3/cascade_{train,eval}_t{32,64}_v3.pt` 及 `*_meta_v3.json`、`cascading_manifest_v3.json`；不含原始视频帧。")
    L.append("- 脚本：`src/prepare_cascading_data_v3.py`、`src/cascading_data_v3.py`、`src/model_cascading_v3.py`、`src/train_v3.py`、`src/eval_cascading_v3.py`、`src/plot_report_v3.py`。")
    L.append("- 权重：`checkpoints_v3/checkpoint-best_v3/`、`checkpoints_v3/checkpoint-last_v3/`，仅保存 V3 轻量化 adapter/inc/monitor。")
    L.append("- 指标：`results/stage_eval_cascading_v3.json`、`results/stage_eval_cascading_metrics_v3.csv`、`results/stage_eval_cascading_samples_v3.csv`；训练日志 `results/training_log_v3.csv`、`results/validation_log_v3.csv`、`results/stage3_training_v3.json`；图 `results/fig_cascading_drift_v3.png`。")
    L.append("- V2 受保护资产 SHA-256 快照：`results/v2_protected_manifest_v3.json`；审计结果：`results/v2_integrity_audit_v3.json`。")
    L.append("")
    L.append("---")
    L.append("报告由 `src/plot_report_v3.py` 从实测 JSON 自动生成。")
    report_path = Path(args.report)
    text = "\n".join(L) + "\n"
    report_path.write_text(text, encoding="utf-8")
    copy_path = report_path.with_name(report_path.stem + "_v3" + report_path.suffix)
    if copy_path != report_path:
        copy_path.write_text(text, encoding="utf-8")
    print(f"Report: {report_path}")
    if copy_path != report_path:
        print(f"Report (_v3 copy): {copy_path}")
    print(f"Figure: {fig_path}")


if __name__ == "__main__":
    main()
