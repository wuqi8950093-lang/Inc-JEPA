"""Phase-2 final figure and report generator."""

from __future__ import annotations

import argparse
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


LABELS = {
    "oracle": "Global Recompute Oracle",
    "naive": "Naive V2.0 KV Reuse",
    "v3_phase1": "V3.0 Phase-1 (MLP Refresh)",
    "v3_phase2": "V3.0 Phase-2 (Event-Triggered Sparse)",
}
STYLES = {
    "oracle": {"color": "#111111", "marker": "o", "ls": "-", "lw": 2.1},
    "naive": {"color": "#d62728", "marker": "s", "ls": "-", "lw": 1.9},
    "v3_phase1": {"color": "#8c6d31", "marker": "D", "ls": "--", "lw": 1.8},
    "v3_phase2": {"color": "#1f77b4", "marker": "^", "ls": "-", "lw": 2.4},
}
TARGET_SPEEDUP = {1024: 6.0, 2048: 13.0}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def fnum(v, d=4):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "n/a"
    return f"{x:.{d}f}" if math.isfinite(x) else "n/a"


def fsign(v, d=4):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "n/a"
    return f"{x:+.{d}f}" if math.isfinite(x) else "n/a"


def find(rows, seq, K, method):
    for r in rows:
        if int(r["seq_len"]) == int(seq) and int(r["K"]) == int(K) and r["method"] == method:
            return r
    return None


def plot(result, out_path):
    rows = result["aggregate_rows"]
    seqs = sorted({int(r["seq_len"]) for r in rows})
    methods = [m for m in ("oracle", "naive", "v3_phase1", "v3_phase2") if any(r["method"] == m for r in rows)]
    cols = [
        ("query_cosine", "Query Cosine ↑"),
        ("future_causal_cosine", "Future Causal Cosine ↑"),
        ("future_background_MSE", "Future Background MSE ↓"),
        ("latency_warm_ms", "Cumulative warm latency (ms) ↓"),
    ]
    fig, axes = plt.subplots(len(seqs), 4, figsize=(20, 4.6 * len(seqs)), squeeze=False)
    for si, seq in enumerate(seqs):
        for ci, (key, ylabel) in enumerate(cols):
            ax = axes[si][ci]
            for method in methods:
                xs, ys = [], []
                for K in range(1, 9):
                    r = find(rows, seq, K, method)
                    if not r:
                        continue
                    v = r.get(key)
                    if v is None or not math.isfinite(float(v)):
                        continue
                    xs.append(K)
                    ys.append(float(v))
                if xs:
                    ax.plot(xs, ys, label=LABELS[method], **STYLES[method])
            if key in ("future_background_MSE", "latency_warm_ms"):
                ax.set_yscale("log")
            ax.set_xticks(range(1, 9))
            ax.set_xlabel("Cascade depth K")
            ax.set_ylabel(ylabel)
            ax.set_title(f"Seq={seq} · {ylabel}", fontsize=10.3)
            ax.grid(alpha=0.28, which="both")
            if ci == 0 and si == 0:
                ax.legend(fontsize=7.3, loc="best")
            if key == "latency_warm_ms":
                r = find(rows, seq, 8, "v3_phase2")
                if r and math.isfinite(float(r.get("speedup_warm_vs_oracle", "nan"))):
                    ax.text(
                        0.02, 0.03,
                        f"Phase-2 K=8 warm speedup: {float(r['speedup_warm_vs_oracle']):.2f}× "
                        f"(target >{TARGET_SPEEDUP.get(seq, 0):.0f}×)",
                        transform=ax.transAxes, fontsize=8,
                        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none"},
                    )
    fig.suptitle(
        "Inc-JEPA V3.0 Phase-2 · Event-triggered sparse refresh vs Phase-1/Oracle/Naive (locked test)",
        fontsize=14, y=1.003,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_table(rows, seq, methods, Ks):
    lines = [
        "| K | 方法 | Query Cos ↑ | Future Causal Cos ↑ | Future BG MSE ↓ | Warm 累计 ms | Cold 累计 ms | Speedup(warm) | Speedup(cold) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for K in Ks:
        for m in methods:
            r = find(rows, seq, K, m)
            if not r:
                continue
            lines.append(
                f"| {K} | {LABELS.get(m, m)} | {fnum(r.get('query_cosine'))} | "
                f"{fnum(r.get('future_causal_cosine'))} | {fnum(r.get('future_background_MSE'), 5)} | "
                f"{fnum(r.get('latency_warm_ms'), 1)} | {fnum(r.get('latency_cold_ms'), 1)} | "
                f"{fnum(r.get('speedup_warm_vs_oracle'), 2)}× | {fnum(r.get('speedup_cold_vs_oracle'), 2)}× |"
            )
    return "\n".join(lines)


def scan_section(scan, name):
    if not scan:
        return []
    fixed = scan.get("fixed_rule", {}).get("by_rank", {})
    out = [f"### {name}（权重：{scan.get('weights_evaluated', 'n/a')}；仅 Phase-2 dev 集）", ""]
    fr = scan.get("fixed_rule", {})
    out.append(
        f"- 测试样本：`{scan.get('n_dev_steps', 'n/a')}` 个 dev 转移；固定规则 "
        f"`g>{fr.get('gate_threshold', 'n/a')} ∧ r>{fr.get('delta_rms_threshold', 'n/a')}`，"
        "预算 `0.03125`（Seq=1024 最多 32 / Seq=2048 最多 64 tokens/step）。"
    )
    out.append("")
    out.append("| Top-K 排序 | Precision | Recall | 选中 tokens/step | 零刷新步比例 |")
    out.append("|---|---:|---:|---:|---:|")
    for rank, m in fixed.items():
        out.append(
            f"| `{rank}` | {fnum(m.get('precision'), 4)} | {fnum(m.get('recall'), 4)} | "
            f"{fnum(m.get('selected_mean_per_step'), 2)} | {fnum(m.get('zero_selection_step_fraction'), 3)} |"
        )
    by_t = fixed.get("gate_probability", {}).get("by_T", {})
    if by_t:
        out.append("")
        out.append("按序列长度拆分（`gate_probability` 排序）：")
        for T, m in by_t.items():
            out.append(
                f"- T={T}：Precision {fnum(m.get('precision'), 4)}，Recall {fnum(m.get('recall'), 4)}，"
                f"selected/step {fnum(m.get('selected_mean_per_step'), 2)}，零刷新步比例 {fnum(m.get('zero_selection_step_fraction'), 3)}"
            )
    out.append("")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-json", default=str(RESULTS_DIR / "stage_eval_cascading_v3_p2.json"))
    p.add_argument("--train-json", default=str(RESULTS_DIR / "stage3_training_v3_p2.json"))
    p.add_argument("--scan-json", default=str(RESULTS_DIR / "refresh_scan_v3_p2.json"))
    p.add_argument("--final-scan-json", default=str(RESULTS_DIR / "refresh_scan_phase2_v3_p2.json"))
    p.add_argument("--audit-json", default=str(RESULTS_DIR / "protected_after_phase2_audit_v3_p2.json"))
    p.add_argument("--figure", default=str(RESULTS_DIR / "fig_cascading_drift_v3_p2.png"))
    p.add_argument("--report", default=str(RESULTS_DIR / "REPORT_V3_PHASE2_v3_p2.md"))
    args = p.parse_args()
    result = read(Path(args.eval_json))
    if not result:
        raise FileNotFoundError(args.eval_json)
    train = read(Path(args.train_json))
    initial_scan = read(Path(args.scan_json))
    final_scan = read(Path(args.final_scan_json))
    audit = read(Path(args.audit_json))
    rows = result["aggregate_rows"]
    seqs = sorted({int(r["seq_len"]) for r in rows})
    methods = [m for m in ("oracle", "naive", "v3_phase1", "v3_phase2") if any(r["method"] == m for r in rows)]
    fig_path = Path(args.figure)
    plot(result, fig_path)

    L: List[str] = []
    L.append("# Inc-JEPA V3.0 Phase-2 终极对比实验报告")
    L.append("")
    L.append("> **精准事件触发高置信稀疏刷新（Event-Triggered High-Precision Refresh）**")
    L.append(f"> 报告生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（Asia/Shanghai）")
    L.append("> 仅读取 V2.0 与 Phase-1 只读资产；所有 Phase-2 新文件使用 `_v3_p2` 后缀。")
    L.append("")
    L.append("## 1. 执行摘要")
    L.append("")
    L.append(f"- 评估集：Seq=1024 **{find(rows,1024,8,'v3_phase2')['samples'] if find(rows,1024,8,'v3_phase2') else 'n/a'}** 个状态，Seq=2048 **{find(rows,2048,8,'v3_phase2')['samples'] if find(rows,2048,8,'v3_phase2') else 'n/a'}** 个状态；所有方法闭环 8 步，同一轮 rollout 内按 K 快照。")
    L.append("- 测试集：沿用 Phase-1 锁定的 V2 validation seeds（Seq=1024 32 态、Seq=2048 16 态）；Phase-2 的训练、开发校准、排序选择均不读取该测试集。")
    for seq in seqs:
        p2 = find(rows, seq, 8, "v3_phase2")
        naive = find(rows, seq, 8, "naive")
        p1 = find(rows, seq, 8, "v3_phase1")
        if p2 and naive:
            L.append(
                f"- **Seq={seq}, K=8 Phase-2**：Query Cos **{fnum(p2['query_cosine'])}**"
                f"（Naive {fnum(naive['query_cosine'])}，{fsign(float(p2['query_cosine'])-float(naive['query_cosine']))}；"
                f"Phase-1 {fnum(p1['query_cosine']) if p1 else 'n/a'}）；"
                f"Future Causal Cos **{fnum(p2['future_causal_cosine'])}**"
                f"（Naive {fnum(naive['future_causal_cosine'])}，"
                f"{fsign(float(p2['future_causal_cosine'])-float(naive['future_causal_cosine']))}）；"
                f"Future BG MSE **{fnum(p2['future_background_MSE'], 5)}**"
                f"（Naive {fnum(naive['future_background_MSE'], 5)}，"
                f"{fsign(float(p2['future_background_MSE'])-float(naive['future_background_MSE']), 6)}）；"
                f"warm **{fnum(p2['latency_warm_ms'], 1)} ms**，"
                f"warm speedup **{fnum(p2['speedup_warm_vs_oracle'], 2)}×**"
                f"（目标 >{TARGET_SPEEDUP.get(seq, 0):.0f}×），"
                f"cold speedup **{fnum(p2['speedup_cold_vs_oracle'], 2)}×**。"
            )
    L.append("")
    L.append("### 1.1 K=8 验收目标")
    L.append("")
    L.append("| Seq | Query Cos vs Naive | Future Causal Cos vs Naive | BG MSE ≤ Naive | Warm Speedup | 目标 |")
    L.append("|---:|---|---|---|---:|---:|")
    for seq in seqs:
        p2 = find(rows, seq, 8, "v3_phase2")
        naive = find(rows, seq, 8, "naive")
        if not p2 or not naive:
            continue
        q_ok = float(p2["query_cosine"]) >= float(naive["query_cosine"])
        fc_ok = float(p2["future_causal_cosine"]) >= float(naive["future_causal_cosine"])
        bg_ok = float(p2["future_background_MSE"]) <= float(naive["future_background_MSE"])
        sp_ok = float(p2["speedup_warm_vs_oracle"]) > TARGET_SPEEDUP.get(seq, 0.0)
        L.append(
            f"| {seq} | {'改善' if q_ok else '未达'} ({fsign(float(p2['query_cosine'])-float(naive['query_cosine']))}) | "
            f"{'改善' if fc_ok else '未达'} ({fsign(float(p2['future_causal_cosine'])-float(naive['future_causal_cosine']))}) | "
            f"{'通过' if bg_ok else '未达'} ({fsign(float(p2['future_background_MSE'])-float(naive['future_background_MSE']), 6)}) | "
            f"{fnum(p2['speedup_warm_vs_oracle'], 2)}× ({'通过' if sp_ok else '未达'}) | >{TARGET_SPEEDUP.get(seq, 0):.0f}× |"
        )
    L.append("")
    L.append("## 2. 数据隔离与锁定测试集")
    L.append("")
    L.append("- Phase-2 训练数据仅来自 V2 **training split** 的 t32 pair 初始状态：Seq=1024 共 64 个状态（V2 train seeds 0..63，448 个连续转移单元），Seq=2048 共 24 个状态（V2 train seeds 64..87，168 个连续转移单元）。")
    L.append("- Phase-2 开发/校准集仅来自同一 V2 training split 的剩余初始状态：Seq=1024 8 态（train seeds 88..95，56 单元），Seq=2048 4 态（train seeds 96..99，28 单元）。未使用任何 V2 validation seed 进行 Phase-2 训练或调参。")
    L.append("- 锁定测试集为 Phase-1 的 V2 validation seeds（Seq=1024 32 态、Seq=2048 16 态），未参与 Phase-2 数据生成、训练、阈值/预算/排序选择或 checkpoint 选择。")
    if result.get("locked_test_sha256"):
        L.append("")
        L.append("| 锁定测试文件 | SHA-256 |")
        L.append("|---|---|")
        for rel, h in result["locked_test_sha256"].items():
            L.append(f"| `{rel}` | `{h}` |")
    L.append("")
    L.append("> 诚实披露：该测试集与 Phase-1 相同；Phase-1 报告已披露其刷新阈值 0.50 曾在该测试集的前 8/4 个状态上选定。因此对 V2/Naive 而言该测试集从未用于训练，但对 Phase-1 的历史阈值选择并非“从未参与任何调参”。Phase-2 的阈值、预算和排序完全在独立 dev 上锁定，没有再读取测试集调参。")
    L.append("")
    L.append("## 3. Phase-2 方法")
    L.append("")
    L.append("- **双重物理门控**：起始设计为 `g = sigmoid(mask) > 0.65` **且** 残差 RMS `r = ||delta||_2/sqrt(D) > 0.008`。但在独立 dev 上用既有 Phase-1 权重校准时，该起始规则的 Precision 仅 **0.580**，未达到 >0.80；保持 `r > 0.008` 与预算 `0.03125` 不变，先用 Phase-1 权重在 dev 上把 gate 阈值收紧到 **0.80**（Precision 0.860，作为训练期设置）。Phase-2 训练后重新在 dev 上复核发现 gate 校准漂移：0.80 的 Seq=2048 Precision 降到 0.739；因此在**不接触锁定测试集**的前提下将最终推理门控进一步收紧为 **`g > 0.95`**，dev Precision 回到 **0.901**（Seq=1024 0.940 / Seq=2048 0.826）。")
    L.append("- **稀疏 Top-K 预算**：`refresh_budget_fraction = 0.03125`，Seq=1024 每步最多 32 tokens，Seq=2048 每步最多 64 tokens；在双门控候选中按 gate 置信度排序后截断。实际校准结果显示候选中位数远低于预算，因此预算约束为硬上限。")
    L.append("- **事件触发**：若当前步无 token 同时通过双门控，刷新集合为空，该步只做当前 query 更新，刷新开销为 0；这对应 isolated 轻扰动场景的自动跳过。")
    L.append("- **替换 Phase-1 监控器**：Phase-2 推理不再使用弱监督 MLP 的刷新概率；`drift_monitor` 在 Phase-2 训练中冻结，仅作为向后兼容的状态随 checkpoint 保存。")
    L.append("- **局部 KV 语义继承 Phase-1**：当前 query 走 FIM query 路径；被选中的历史因果受影响 anchors 走 anchor 路径，用当前 latent 重编码并更新 KV/head 输出；未选中静态背景 KV rows 原样复用、零重算锁定。")
    p2_row = next((r for r in rows if r["method"] == "v3_phase2"), None)
    p2_set = (p2_row or {}).get("selector_settings") or train.get("v3_p2_settings", {})
    L.append("")
    L.append("| Phase-2 设置 | 值 |")
    L.append("|---|---:|")
    for k in ("refresh_budget_fraction", "gate_threshold", "delta_rms_threshold", "rank", "refresh_max_tokens"):
        L.append(f"| `{k}` | {p2_set.get(k, 'n/a')} |")
    L.append("")
    L.append("## 4. 校准集 Precision / Recall（仅 dev，不读锁定测试集）")
    L.append("")
    L.extend(scan_section(initial_scan, "4.1 用既有 Phase-1 权重预扫描（含起始 0.65/0.008 规则）"))
    chosen = initial_scan.get("best_precision_over_0.80_with_floor_g0.65_r0.008") if initial_scan else None
    if chosen:
        L.append(
            f"- **dev 选定的收紧规则**：`g > {chosen['gate_threshold']:.2f}`、`r > {chosen['delta_rms_threshold']:.3f}`、"
            f"预算 `{chosen['refresh_budget_fraction']}`、排序 `{chosen['rank']}`；"
            f"Precision **{fnum(chosen['precision'], 4)}**（T=32 {fnum(chosen['by_T']['32']['precision'], 4)}，"
            f"T=64 {fnum(chosen['by_T']['64']['precision'], 4)}），Recall {fnum(chosen['recall'], 4)}，"
            f"selected/step {fnum(chosen['selected_mean_per_step'], 2)}，零刷新步比例 {fnum(chosen['zero_selection_step_fraction'], 3)}。"
        )
        L.append("")
    L.extend(scan_section(final_scan, "4.2 训练后 Phase-2 权重复核"))
    L.append("")
    L.append("## 5. 主要数值结果（锁定测试集）")
    L.append("")
    for seq in seqs:
        L.append(f"### 5.{seqs.index(seq)+1} Seq={seq}")
        L.append("")
        L.append(render_table(rows, seq, methods, [1, 2, 4, 8]))
        L.append("")
    L.append("![V3 Phase-2 cascading drift and latency](fig_cascading_drift_v3_p2.png)")
    L.append("")
    L.append("*图：K=1..8，Seq=1024 与 Seq=2048；Query Cos、Future Causal Cos、Future BG MSE（对数轴）和 warm 累计延迟（对数轴）。*")
    L.append("")
    L.append("## 6. Phase-2 训练与资源审计")
    L.append("")
    if train:
        L.append(f"- 初始化：只读 Phase-1 checkpoint `{train.get('init_phase1_checkpoint', 'n/a')}`；训练仅写 `checkpoints_v3_p2`。")
        L.append(f"- 数据：Seq=1024 训练单元 {train.get('train_units_seq1024', 'n/a')}，Seq=2048 训练单元 {train.get('train_units_seq2048', 'n/a')}；验证 dev 单元 {train.get('val_units', 'n/a')}。")
        L.append(f"- 训练：{train.get('epochs', 'n/a')} epochs，batch=1，grad_accum={train.get('grad_accum', 'n/a')}，optimizer `{train.get('optimizer', 'n/a')}`，LoRA/inc lr={train.get('lr', 'n/a')}。")
        L.append(f"- 最佳 dev loss：{fnum(train.get('best_val_loss'), 6)}（epoch {train.get('best_epoch', 'n/a')}）；训练总时间 {fnum(float(train.get('total_seconds', 0))/60.0, 2)} 分钟。")
        peak = train.get("peak_memory", {})
        L.append(f"- 训练峰值显存：reserved **{fnum(peak.get('peak_reserved_gb'), 3)} GiB** / allocated **{fnum(peak.get('peak_allocated_gb'), 3)} GiB**。")
    ep = result.get("peak_memory", {})
    L.append(f"- 评测峰值显存：reserved **{fnum(ep.get('peak_reserved_gb'), 3)} GiB** / allocated **{fnum(ep.get('peak_allocated_gb'), 3)} GiB**。")
    disk = result.get("disk", {})
    L.append(f"- 评测结束时项目总占用：**{fnum(disk.get('project_total_gb'), 3)} GiB**；D 盘剩余 **{fnum(disk.get('drive_free_gb'), 1)} GiB**。")
    if audit:
        L.append(f"- 受保护资产审计：检查 **{audit.get('checked_files', 'n/a')}** 个文件，状态 **{audit.get('status', 'n/a')}**；V2 checkpoints={audit.get('v2_checkpoint_dirs_ok')}，Phase-1 checkpoints={audit.get('phase1_checkpoint_dirs_ok')}，github_release 工作区 `git status --porcelain`={audit.get('github_release_status_porcelain', 'n/a')!r}。")
    L.append("")
    L.append("## 7. 限制与结论边界")
    L.append("")
    L.append("- 仍是 Push-T / 冻结 ViT-L/16 的受控仿真研究；不代表真实机器人或通用视频世界模型。")
    L.append("- Phase-2 Phase-1 权重为初始化，Phase-2 的收益同时包含“扩大 64/24 态多尺度级联数据再训练”和“事件触发稀疏刷新”两部分的贡献；本报告主要评估最终系统相对 Naive/Phase-1 的差异，没有单独拆分两者的因果贡献。")
    L.append("- 阈值、预算、Top-K 排序在独立 dev 上选定后固定；锁定测试集未参与 Phase-2 调参。由于测试集与 Phase-1 相同且 Phase-1 曾使用其中子集选阈值，不应将本报告解释为全新盲测。")
    L.append("- 校准 Precision 是在 dev 上用与推理相同的 full-forward logits/残差统计得到的离线选择精确率；真实闭环缓存中部分 cache rows 来自更早步骤，分布可能偏移。")
    L.append("- 双门控依赖预校准的 router 概率与残差尺度。起始 0.65/0.008 规则在 dev 上 Precision 不达标；训练期先用 0.80，Phase-2 权重在 dev 复核后又因校准漂移收紧至最终推理阈值 0.95（保持残差阈值 0.008 与预算 0.03125）。该阈值偏离了最初指定的 0.65，但与指定条件的关系是“更严格子集”，不是放宽；后续若权重继续变化仍需重校准。")
    L.append("- 延迟受 Windows WDDM、GPU 时钟和后台进程影响；warm 不含一次性初始 bank prefill，cold 包含该 prefill；Speedup 以同 Seq/K 的 Oracle 累计均值为分母。")
    L.append("")
    L.append("## 8. 产物")
    L.append("")
    L.append("- 数据：`latent_data_v3_p2/` 下 `cascade_train_t32_v3_p2.pt`、`cascade_train_t64_v3_p2.pt`、`cascade_dev_t32_v3_p2.pt`、`cascade_dev_t64_v3_p2.pt` 及元数据。")
    L.append("- 脚本：`src/prepare_cascading_data_v3_p2.py`、`src/model_cascading_v3_p2.py`、`src/diagnose_refresh_v3_p2.py`、`src/train_v3_p2.py`、`src/eval_cascading_v3_p2.py`、`src/plot_report_v3_p2.py`、`src/verify_protected_assets_v3_p2.py`。")
    L.append("- 权重：`checkpoints_v3_p2/checkpoint-best_v3_p2/`、`checkpoint-last_v3_p2/`。")
    L.append("- 指标：`results/stage_eval_cascading_v3_p2.json`、`stage_eval_cascading_v3_p2_metrics.csv`、`stage_eval_cascading_v3_p2_samples.csv`；校准：`results/refresh_scan_v3_p2.json`、`results/refresh_scan_phase2_v3_p2.json`；审计：`results/protected_after_phase2_audit_v3_p2.json`。")
    L.append("")
    L.append("---")
    L.append("报告由 `src/plot_report_v3_p2.py` 从实测 JSON 自动生成。")
    text = "\n".join(L) + "\n"
    Path(args.report).write_text(text, encoding="utf-8")
    print(f"Report: {args.report}")
    print(f"Figure: {args.figure}")


if __name__ == "__main__":
    main()
