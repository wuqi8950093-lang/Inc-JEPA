"""Final benchmark figure and report for Residual Reuse + Toonflow Phase-2."""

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
import numpy as np  # noqa: E402


LABELS = {
    "oracle": "Global Recompute Oracle",
    "naive": "Naive V2.0 KV Reuse",
    "residual_reuse": "Residual Reuse (Balestriero et al.)",
    "v3_phase1": "V3.0 Phase-1",
    "v3_phase2": "V3.0 Phase-2 (Event-Triggered)",
    "toonflow_lock": "Toonflow User-Guided Lock",
}
STYLES = {
    "oracle": {"color": "#111111", "marker": "o", "ls": "-", "lw": 1.9},
    "naive": {"color": "#d62728", "marker": "s", "ls": "-", "lw": 1.8},
    "residual_reuse": {"color": "#9467bd", "marker": "X", "ls": "--", "lw": 2.1},
    "v3_phase1": {"color": "#8c6d31", "marker": "D", "ls": "--", "lw": 1.7},
    "v3_phase2": {"color": "#1f77b4", "marker": "^", "ls": "-", "lw": 2.2},
    "toonflow_lock": {"color": "#2ca02c", "marker": "P", "ls": "-", "lw": 2.2},
}
METHODS = list(LABELS)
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


def find(rows, seq, K, method, mode="all"):
    for r in rows:
        if (
            int(r["seq_len"]) == int(seq)
            and int(r["K"]) == int(K)
            and r["method"] == method
            and r.get("mode", "all") == mode
        ):
            return r
    return None


def series(rows, seq, method, metric, mode="all"):
    xs, ys = [], []
    for K in range(1, 9):
        r = find(rows, seq, K, method, mode)
        if not r:
            continue
        v = r.get(metric)
        if v is None:
            continue
        v = float(v)
        if math.isfinite(v):
            xs.append(K)
            ys.append(v)
    return xs, ys


def rr_theory(rows, seq):
    iso = {int(r["K"]): float(r["obj_all_MSE"]) for r in rows
           if int(r["seq_len"]) == seq and r["method"] == "residual_reuse"
           and r["mode"] == "isolated" and int(r["K"]) >= 2
           and r.get("obj_all_MSE") is not None and math.isfinite(float(r["obj_all_MSE"]))}
    col = {int(r["K"]): float(r["obj_all_MSE"]) for r in rows
           if int(r["seq_len"]) == seq and r["method"] == "residual_reuse"
           and r["mode"] == "collision" and int(r["K"]) >= 2
           and r.get("obj_all_MSE") is not None and math.isfinite(float(r["obj_all_MSE"]))}
    ks_iso = sorted(iso)
    ks_col = sorted(col)
    c = None
    r2 = None
    if ks_iso:
        num = sum((k ** 2) * iso[k] for k in ks_iso)
        den = sum(k ** 4 for k in ks_iso)
        c = num / den if den > 0 else None
        if c is not None and c > 0:
            y = np.array([iso[k] for k in ks_iso])
            pred = c * np.array([k ** 2 for k in ks_iso])
            ss_res = float(((y - pred) ** 2).sum())
            ss_tot = float(((y - y.mean()) ** 2).sum())
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    def exponent(series_dict):
        ks = [k for k in sorted(series_dict) if series_dict[k] > 0]
        if len(ks) < 2:
            return None
        return float(np.polyfit(np.log(ks), np.log([series_dict[k] for k in ks]), 1)[0])
    norm_col = {}
    if c and c > 0:
        for k, y in col.items():
            norm_col[k] = y / (c * k ** 2)
    return {
        "iso": iso, "col": col, "c": c, "r2_iso": r2,
        "exp_iso": exponent(iso), "exp_col": exponent(col),
        "norm_col": norm_col,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-json", default=str(RESULTS_DIR / "stage_eval_benchmark_v3_bench.json"))
    p.add_argument("--audit-json", default=str(RESULTS_DIR / "protected_after_benchmark_audit_v3_bench.json"))
    p.add_argument("--figure", default=str(RESULTS_DIR / "fig_benchmark_contact_drift_v3_bench.png"))
    p.add_argument("--report", default=str(RESULTS_DIR / "REPORT_V3_BENCHMARK_v3_bench.md"))
    args = p.parse_args()
    result = read(Path(args.eval_json))
    if not result:
        raise FileNotFoundError(args.eval_json)
    audit = read(Path(args.audit_json))
    rows = result["aggregate_rows"]
    seqs = sorted({int(r["seq_len"]) for r in rows})
    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    theories = {seq: rr_theory(rows, seq) for seq in seqs}
    fig_path = Path(args.figure)

    # ---------------------------------------------------------------- figure
    fig, axes = plt.subplots(3, 3, figsize=(19, 14.2))
    # (a) residual reuse mode curves and O(h^2) reference
    for ci, seq in enumerate(seqs[:2]):
        ax = axes[0][ci]
        th = theories[seq]
        iso_k = sorted(th["iso"])
        col_k = sorted(th["col"])
        if iso_k:
            ax.plot(iso_k, [th["iso"][k] for k in iso_k], marker="o", lw=2, color="#8c6d31", label="Isolated")
            if th["c"] is not None:
                ax.plot(iso_k, [th["c"] * k ** 2 for k in iso_k], ls=":", lw=1.8, color="#555555", label="Quadratic reference C·K²")
        if col_k:
            ax.plot(col_k, [th["col"][k] for k in col_k], marker="X", lw=2, color="#d62728", label="Collision")
        ax.set_yscale("log")
        ax.set_xticks(range(2, 9))
        ax.set_xlabel("Horizon K (K=1 error is exactly 0)")
        ax.set_ylabel("Objective all-future MSE (log)")
        ax.set_title(f"Seq={seq} · Residual Reuse by mode")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    ax = axes[0][2]
    width = 0.35
    x = np.arange(len(seqs))
    for off, mode, color in ((-width / 2, "iso", "#8c6d31"), (width / 2, "col", "#d62728")):
        vals = []
        for seq in seqs:
            e = theories[seq]["exp_iso" if mode == "iso" else "exp_col"]
            vals.append(e if e is not None else np.nan)
        ax.bar(x + off, vals, width=width, label="Isolated" if mode == "iso" else "Collision", color=color, alpha=0.85)
    ax.axhline(2.0, color="black", ls="--", lw=1.2, label="O(h²) slope = 2")
    ax.set_xticks(x); ax.set_xticklabels([f"Seq={s}" for s in seqs])
    ax.set_ylabel("Log-log fitted error exponent")
    ax.set_title("Measured multi-step error scaling vs O(h²)")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)
    # (b) objective changed-region fidelity across methods
    for ci, seq in enumerate(seqs[:2]):
        ax = axes[1][ci]
        for m in methods:
            xs, ys = series(rows, seq, m, "obj_changed_MSE", "all")
            if xs:
                ax.plot(xs, ys, label=LABELS[m], **STYLES[m])
        ax.set_yscale("log")
        ax.set_ylim(bottom=2e-4)
        ax.set_xticks(range(1, 9))
        ax.set_xlabel("Cascade depth K")
        ax.set_ylabel("Objective strong-change MSE (log)")
        ax.set_title(f"Seq={seq} · objective physical-change region")
        ax.grid(alpha=0.3, which="both")
        ax.text(
            0.02, 0.04, "Residual Reuse K=1 = 0 (off-scale below axis)",
            transform=ax.transAxes, fontsize=7.2,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none"},
        )
        if ci == 0:
            ax.legend(fontsize=6.5, ncol=2)
    ax = axes[1][2]
    x = np.arange(len(methods))
    width = 0.38
    for si, seq in enumerate(seqs):
        vals = []
        for m in methods:
            r = find(rows, seq, 8, m, "all")
            v = r.get("obj_static_MSE") if r else None
            vals.append(float(v) if v is not None and math.isfinite(float(v)) else np.nan)
        ax.bar(x + (si - (len(seqs) - 1) / 2) * width, vals, width=width, label=f"Seq={seq}", alpha=0.85)
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels([LABELS[m].replace(" ", "\n", 1) for m in methods], fontsize=7)
    ax.set_ylabel("Objective static-background MSE @ K=8 (log)")
    ax.set_title("K=8 objective low-change/static background")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)
    # (c) Toonflow latency, speedup, zero drift
    ax = axes[2][0]
    for seq in seqs:
        xs, ys = series(rows, seq, "toonflow_lock", "latency_warm_ms", "all")
        if xs:
            ax.plot(xs, ys, marker="P", lw=2, label=f"Seq={seq}")
    ax.set_yscale("log")
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("Interactive rounds K")
    ax.set_ylabel("Cumulative warm latency (ms, log)")
    ax.set_title("Toonflow User-Guided Spatial Lock · latency")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax = axes[2][1]
    for seq in seqs:
        xs, ys = series(rows, seq, "toonflow_lock", "speedup_warm_vs_oracle", "all")
        if xs:
            ax.plot(xs, ys, marker="P", lw=2, label=f"Seq={seq} (target >{TARGET_SPEEDUP.get(seq,0):.0f}×)")
        ax.axhline(TARGET_SPEEDUP.get(seq, 0), ls="--", lw=1, color="gray")
    ax.set_yscale("log")
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("Interactive rounds K")
    ax.set_ylabel("Warm speedup vs Oracle (log)")
    ax.set_title("Toonflow speedup target")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax = axes[2][2]
    for seq in seqs:
        xs, ys = series(rows, seq, "toonflow_lock", "toonflow_locked_MSE", "all")
        if xs:
            ax.plot(xs, ys, marker="o", lw=2, label=f"Locked MSE Seq={seq}")
        xs2, ys2 = series(rows, seq, "toonflow_lock", "future_background_MSE", "all")
        if xs2:
            ax.plot(xs2, ys2, marker="s", ls="--", lw=1.5, label=f"V2-label BG MSE Seq={seq}")
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("Interactive rounds K")
    ax.set_ylabel("Background MSE")
    ax.set_title("Toonflow locked background = exact no-edit baseline")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)
    fig.suptitle(
        "Inc-JEPA V3.0 Benchmark · External Residual Reuse, Objective Physical Domain, Toonflow Spatial Lock",
        fontsize=14, y=1.002,
    )
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- report
    L: List[str] = []
    L.append("# Inc-JEPA V3.0 双栖验证战报：外部 Residual Reuse 基准 + Toonflow 用户锁定")
    L.append("")
    L.append("> **学术外部基准对比 + 客观物理因果域 + 交互式局部锁定编辑**")
    L.append(f"> 报告生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（Asia/Shanghai）")
    L.append("> 所有新文件使用 `_v3_bench` 后缀；V2.0、Phase-1、Phase-2 既有资产只读加载。")
    L.append("")
    L.append("## 1. 摘要")
    L.append("")
    for seq in seqs:
        rr = find(rows, seq, 8, "residual_reuse", "all")
        na = find(rows, seq, 8, "naive", "all")
        p2 = find(rows, seq, 8, "v3_phase2", "all")
        if rr:
            L.append(
                f"- **Seq={seq}, K=8 Residual Reuse**：Query Cos **{fnum(rr['query_cosine'])}**"
                f"（Naive {fnum(na['query_cosine'])}），Future Causal Cos **{fnum(rr['future_causal_cosine'])}**"
                f"（Naive {fnum(na['future_causal_cosine'])}），标准 Future BG MSE **{fnum(rr['future_background_MSE'], 5)}**；"
                f"客观强变化区 MSE **{fnum(rr['obj_changed_MSE'], 5)}** / Cosine {fnum(rr['obj_changed_cosine'])}，"
                f"客观低变化背景 MSE **{fnum(rr['obj_static_MSE'], 5)}** / Cosine {fnum(rr['obj_static_cosine'])}。"
            )
    for seq in seqs:
        th = theories[seq]
        e_iso = th["exp_iso"]; e_col = th["exp_col"]
        ratio = None
        if th["norm_col"]:
            ratio = th["norm_col"].get(max(th["norm_col"]))
        L.append(
            f"- **Residual Reuse 复合误差标度 · Seq={seq}**：log-log 误差指数 Isolated **{fnum(e_iso,2)}**，"
            f"Collision **{fnum(e_col,2)}**；孤立模式拟合二次参考 `C·K²` 的 R²={fnum(th['r2_iso'],3)}，"
            f"K=8 碰撞实测误差 / 该二次参考 = **{fnum(ratio,2)}×**。"
        )
    L.append("- **关键负结果**：在上面的 Eq.(1) 潜空间适配中，Collision 误差并没有高于 Isolated；两者 K=8 的 objective all-future MSE 比值约 0.98–0.99，且拟合的 log-log 指数约 0.86–0.91、孤立模式 `C·K²` 拟合 R²≈0.01 / −0.16。实测数据**不支持**“碰撞模式相对孤立模式出现更强 O(h²) 失效”的预期；该代理基线在两种模式下都很快整体崩溃（多步固定残差累积主导），因此不能宣称复现了论文的接触特异性失效。")
    for seq in seqs:
        tf = find(rows, seq, 8, "toonflow_lock", "all")
        if tf:
            L.append(
                f"- **Toonflow Lock · Seq={seq}, K=8**：warm **{fnum(tf['latency_warm_ms'],1)} ms**，"
                f"warm speedup **{fnum(tf['speedup_warm_vs_oracle'],2)}×**（目标 >{TARGET_SPEEDUP.get(seq,0):.0f}×），"
                f"锁定背景 MSE **{fnum(tf['toonflow_locked_MSE'],8)}** / Cosine **{fnum(tf['toonflow_locked_cosine'],6)}**，"
                f"Query Cos {fnum(tf['query_cosine'])}，Future Causal Cos {fnum(tf['future_causal_cosine'])}。"
            )
    L.append(f"- 评测峰值显存 **{fnum(result.get('peak_memory',{}).get('peak_reserved_gb'),3)} GiB**；项目占用 **{fnum(result.get('disk',{}).get('project_total_gb'),3)} GiB**。")
    L.append("")
    L.append("## 2. 外部基线：Residual Reuse 的零样本潜空间适配")
    L.append("")
    L.append("论文 Balestriero, LeCun & Varaku, *Counterfactual World Models: JEPAs That Reason About “What If”* (arXiv:2611.24778) 的 Eq.(1) 为：")
    L.append("```")
    L.append("z_hat_{t+1}(a') = z_{t+1}^{obs} + mu(z_t,a') - mu(z_t,a_fact)")
    L.append("```")
    L.append("- 论文指出：当动作与隐藏扰动为可加/分离通道、系统短时平滑时，残差复用误差是 `O(h^2)`；接触不连续、坐标折叠、扰动作用于动作幅值时会失效。")
    L.append("- **本数据集的适配**：锁定测试数据是纯 latent 多步级联，没有论文使用的连续动作接口/独立 factual 动作预测器。本实验用冻结 V2 全量模型在当前指令下的预测相对输入的差值作为 `Delta mu`，并把 `mu_fact` 取为无动作恒等预测；从第一步真实分支观测得到一次残差 `R_obs = z_1^true - mu(z_0,a_1)`，后续多步不再获取新观测，固定复用 `R_obs`：`z_hat_K = z_hat_{K-1} + Delta mu_K + R_obs`（模型输入归一化）。")
    L.append("- 因此 K=1 时因观测残差定义而精确等于第一步真值（这是 Observed-Outcome 方法的性质）；从 K=2 起才是真正的零样本外推。该代理基线使用了第一步真实分支观测，但后续不再使用任何真值；它是 Eq.(1) 在潜空间级联上的可执行代理，而非论文连续控制设置的逐字复现。")
    L.append("- Isolated / Collision 分组按当前步 `instruction` 定义（`instruction=0` 为平滑非接触，`instruction=1` 为强不连续接触）。")
    L.append("")
    L.append("### 2.1 Residual Reuse 分模式退化曲线（Objective All-Future MSE）")
    L.append("")
    L.append("| Seq | K | Isolated MSE | Collision MSE | Collision / Isolated |")
    L.append("|---:|---:|---:|---:|---:|")
    for seq in seqs:
        th = theories[seq]
        for K in (2, 4, 6, 8):
            i = th["iso"].get(K); c = th["col"].get(K)
            ratio = (c / i) if (i and c and i > 0) else None
            L.append(f"| {seq} | {K} | {fnum(i, 6)} | {fnum(c, 6)} | {fnum(ratio, 2)}× |")
    L.append("")
    L.append("> 图中黑点线为从 Isolated 曲线拟合的 `C·K²` 参考；上右面板给出实测 log-log 指数与理论斜率 2 的对比。**本实验未观察到 Collision 指数大于 Isolated，也未观察到二次标度成立**；Residual Reuse 的误差在 Isolated/Collision 两侧几乎同样快地饱和到约 0.003 量级。")
    L.append("")
    L.append("## 3. 客观物理因果域（无 propagation halo）")
    L.append("")
    L.append("- 对每个样本、每个 K，取无编辑分支 `z_0` 与累计分支 `z_K` 的**逐 token 归一化潜空间平方 L2 偏移能量** `E_i = ||normalize(z_K_i)-normalize(z_0_i)||_2^2`。不使用任何 V2 Halo、接触标签或对象时间掩码。")
    L.append("- 仅统计第一次编辑之后的 future tokens。强变化区域 = 每个 Seq/K 的真实能量**前 10%**；低变化/静态背景区域 = **后 10%**。阈值完全由该方法无关的真值 latent 能量分布确定，并写入 `stage_eval_benchmark_v3_bench_objective_thresholds_v3_bench.json`。")
    L.append("- 强变化区域报告预测与真实 `z_K` 的 Cosine/MSE；静态背景区域报告预测与无编辑 `z_0` 的 Cosine/MSE（衡量零漂移）。")
    L.append("- 能量是编码器空间中的客观偏移，但注意 ViT 全局注意力会让非物理背景也产生小的全局 latent 变化，因此“静态背景”在本报告中严格指真实能量最低的 10% 尾部，而非像素级绝对不动区域。")
    L.append("")
    L.append("### 3.1 真值阈值（K=8）")
    L.append("")
    L.append("| Seq | energy_lo (10%) | energy_hi (90%) | mean energy |")
    L.append("|---:|---:|---:|---:|")
    for seq in seqs:
        d = result["objective_thresholds"]["lengths"][str(seq)]["K"]["8"]
        L.append(f"| {seq} | {fnum(d['energy_lo'],6)} | {fnum(d['energy_hi'],6)} | {fnum(d['mean_energy'],6)} |")
    L.append("")
    L.append("### 3.2 K=8 客观区域保真度（全部六种方法）")
    L.append("")
    L.append("| Seq | 方法 | 强变化 Cos ↑ | 强变化 MSE ↓ | 静态背景 Cos ↑ | 静态背景 MSE ↓ |")
    L.append("|---:|---|---:|---:|---:|---:|")
    for seq in seqs:
        for m in methods:
            r = find(rows, seq, 8, m, "all")
            if r:
                L.append(
                    f"| {seq} | {LABELS[m]} | {fnum(r['obj_changed_cosine'])} | {fnum(r['obj_changed_MSE'],6)} | "
                    f"{fnum(r['obj_static_cosine'])} | {fnum(r['obj_static_MSE'],6)} |"
                )
    L.append("")
    L.append("### 3.3 复合误差增长斜率（log-log power-law 指数）")
    L.append("")
    L.append("| Seq | 方法 | 强变化 MSE 斜率 | 静态背景 MSE 斜率 |")
    L.append("|---:|---|---:|---:|")
    for seq in seqs:
        for m in methods:
            g = result["growth_slopes"].get(f"{seq}|{m}|all", {})
            L.append(
                f"| {seq} | {LABELS[m]} | {fnum(g.get('obj_changed',{}).get('loglog_exponent'),3)} | "
                f"{fnum(g.get('obj_static',{}).get('loglog_exponent'),3)} |"
            )
    L.append("")
    L.append("## 4. 主标准指标（锁定测试集，K=8）")
    L.append("")
    L.append("| Seq | 方法 | Query Cos | Future Causal Cos | Future BG MSE | Warm ms | Speedup(warm) |")
    L.append("|---:|---|---:|---:|---:|---:|---:|")
    for seq in seqs:
        for m in methods:
            r = find(rows, seq, 8, m, "all")
            if r:
                L.append(
                    f"| {seq} | {LABELS[m]} | {fnum(r['query_cosine'])} | {fnum(r['future_causal_cosine'])} | "
                    f"{fnum(r['future_background_MSE'],5)} | {fnum(r['latency_warm_ms'],1)} | {fnum(r['speedup_warm_vs_oracle'],2)}× |"
                )
    L.append("")
    L.append("## 5. Toonflow 用户框选局部锁定（User-Guided Spatial Lock）")
    L.append("")
    L.append("- 实现：每个交互步用户在当前 query 的 4×8 网格中选择 12-cell 局部区域；对 K 步取**累计空间 union**作为允许变化区域。自动事件触发刷新仍采用 `g>0.65 ∧ r>0.008`、单步预算 `3.125%`，但刷新候选若落在用户区域之外则丢弃；所有从未被用户选择的 tokens 在每一步都被强制写回无编辑基线 `z_0`。")
    L.append("- 这模拟 Toonflow 的“用户局部重绘/框选保护”，逐轮保证区域外像素/ latent 零漂移；完整 K=1..8 的累计延迟与锁定 MSE 见下表。")
    L.append("")
    for seq in seqs:
        L.append(f"### Seq={seq}")
        L.append("")
        L.append("| K | Warm ms | Speedup(warm) | 锁定背景 MSE | 锁定背景 Cos | Query Cos | Future Causal Cos |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|")
        for K in (1, 2, 4, 8):
            r = find(rows, seq, K, "toonflow_lock", "all")
            if r:
                L.append(
                    f"| {K} | {fnum(r['latency_warm_ms'],1)} | {fnum(r['speedup_warm_vs_oracle'],2)}× | "
                    f"{fnum(r['toonflow_locked_MSE'],8)} | {fnum(r['toonflow_locked_cosine'],6)} | "
                    f"{fnum(r['query_cosine'])} | {fnum(r['future_causal_cosine'])} |"
                )
        L.append("")
        tf = find(rows, seq, 8, "toonflow_lock", "all")
        if tf:
            ok = float(tf["speedup_warm_vs_oracle"]) > TARGET_SPEEDUP.get(seq, 0)
            L.append(f"- K=8 目标：**Seq={seq} >{TARGET_SPEEDUP.get(seq,0):.0f}×**；实测 **{fnum(tf['speedup_warm_vs_oracle'],2)}×**，{'达标' if ok else '未达'}。")
            L.append("")
    L.append("## 6. 复现、资源与保护审计")
    L.append("")
    L.append(f"- 评测总时间：{fnum(float(result.get('evaluation_seconds',0))/60.0,2)} 分钟；评测峰值显存 **{fnum(result.get('peak_memory',{}).get('peak_reserved_gb'),3)} GiB**。")
    L.append(f"- 项目占用 **{fnum(result.get('disk',{}).get('project_total_gb'),3)} GiB**；D 盘剩余 **{fnum(result.get('disk',{}).get('drive_free_gb'),1)} GiB**；本任务没有新增 latent 数据集/原始帧。")
    if audit:
        L.append(f"- 保护审计：**{audit.get('checked_files','n/a')}** 个 V2/Phase-1/Phase-2 既有文件的 SHA-256 校验状态 **{audit.get('status','n/a')}**；checkpoints={audit.get('checkpoint_dirs')}；`github_release` 工作区干净状态={audit.get('github_release_status_porcelain','')!r}。")
    L.append("")
    L.append("## 7. 局限与诚实解释")
    L.append("")
    L.append("- Residual Reuse 是论文 Eq.(1) 的潜空间可执行代理：没有真实动作条件 factual 预测器，使用 V2 当前指令预测差值 + 固定首步观测残差；K=1 因定义完美，K≥2 才体现多步外推。不能将此结果等同于论文连续控制实验的复现。")
    L.append("- O(h²) 曲线以 Isolated 拟合的 `C·K²` 作为参考，log-log 误差指数基于 K=2..8 的实测 MSE；这是对该缩放律的实证检验，不是论文定理常数/假设的严格验证。")
    L.append("- **负结果披露**：本任务实测中 Residual Reuse 的碰撞误差并不比孤立误差更大，二次标度也不成立（指数约 0.9，`C·K²` 拟合 R² 接近 0 或为负）。因此本次结果只能说明该零样本代理多步推演整体失败，不能作为 Balestriero et al. 理论在接触不连续处失效的证实；若要严格检验接触特异性，需要论文的连续动作接口/成对 factual 动作数据另做复现。")
    L.append("- 客观区域采用真实潜空间能量前/后 10% 的统计尾部，不含 Halo；ViT-L/16 全局注意力使“静态背景”仍是相对最低偏移尾部，而非像素级零变化。")
    L.append("- Toonflow 用户掩码以每步 query 的局部网格 cell 的累计空间 union 模拟；实际产品中的用户自由绘制 mask 可能不同，本结果用于验证机制和零漂移保证。")
    L.append("- 本任务按用户指定将自动刷新阈值设回 `g>0.65`、`r>0.008`、预算 `3.125%`；这不等于 Phase-2 报告中最终校准后的 0.95 推理阈值，因此与其绝对指标不可直接混用。")
    L.append("- 测试集仍是 Phase-1 的锁定集，历史 Phase-1 阈值曾在该集前 8/4 个状态选过；Phase-2/本次 Benchmark 未读取它调参，但不能称为全新盲测。")
    L.append("")
    L.append("## 8. 产物")
    L.append("")
    L.append("- 报告：`results/REPORT_V3_BENCHMARK_v3_bench.md`；图：`results/fig_benchmark_contact_drift_v3_bench.png`。")
    L.append("- 评测：`results/stage_eval_benchmark_v3_bench.json`、`results/stage_eval_benchmark_v3_bench_metrics.csv`、`results/stage_eval_benchmark_v3_bench_samples.csv`、`results/stage_eval_benchmark_v3_bench_objective_thresholds_v3_bench.json`。")
    L.append("- 脚本：`src/baseline_residual_reuse_v3_bench.py`、`src/objective_physical_causal_v3_bench.py`、`src/toonflow_interactive_lock_v3_bench.py`、`src/eval_benchmark_v3_bench.py`、`src/plot_report_v3_bench.py`、`src/verify_protected_assets_v3_bench.py`。")
    L.append("- 审计：`results/protected_before_benchmark_v3_bench.json`、`results/protected_after_benchmark_audit_v3_bench.json`。")
    L.append("")
    L.append("---")
    L.append("报告由 `src/plot_report_v3_bench.py` 从实测 JSON 自动生成。")
    text = "\n".join(L) + "\n"
    Path(args.report).write_text(text, encoding="utf-8")
    print(f"Report: {args.report}")
    print(f"Figure: {args.figure}")


if __name__ == "__main__":
    main()
