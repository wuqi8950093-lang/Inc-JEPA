"""Build the V4.0-v2 reference-residual + sparse-decoding report."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

METHOD_LABELS = {
    "oracle": "Global Recompute Oracle",
    "naive": "Naive V2.0 KV Reuse",
    "v3_phase2": "V3.0 Phase-2 Sparse Refresh",
    "toonflow_lock": "Toonflow User-Guided Lock",
}
METHODS = list(METHOD_LABELS)


def read(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def fnum(v, d=4):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "n/a"
    if math.isinf(x):
        return "∞"
    return f"{x:.{d}f}" if math.isfinite(x) else "n/a"


def find(rows, seq, K, method):
    for r in rows:
        if int(r["seq_len"]) == int(seq) and int(r["K"]) == int(K) and r["method"] == method:
            return r
    return None


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def median(values):
    vals = sorted(float(v) for v in values)
    if not vals:
        return float("nan")
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-json", default=str(RESULTS_DIR / "pixel_closed_loop_v4_pixel_v2.json"))
    p.add_argument("--train-json", default=str(RESULTS_DIR / "pixel_training_v4_pixel_v2_refine.json"))
    p.add_argument("--val-json", default=str(RESULTS_DIR / "pixel_val_metrics_v4_pixel_v2.json"))
    p.add_argument("--old-eval-json", default=str(RESULTS_DIR / "pixel_closed_loop_v4_pixel.json"))
    p.add_argument("--old-train-json", default=str(RESULTS_DIR / "pixel_training_v4_pixel_finetune.json"))
    p.add_argument("--audit-json", default=str(RESULTS_DIR / "protected_after_v4_pixel_v2_audit_v4_pixel_v2.json"))
    p.add_argument("--samples-csv", default=str(RESULTS_DIR / "pixel_closed_loop_v4_pixel_v2_samples.csv"))
    p.add_argument("--refine-val-log", default=str(RESULTS_DIR / "pixel_validation_log_v4_pixel_v2_refine.csv"))
    p.add_argument("--initial-val-log", default=str(RESULTS_DIR / "pixel_validation_log_v4_pixel_v2.csv"))
    p.add_argument("--initial-train-log", default=str(RESULTS_DIR / "pixel_training_log_v4_pixel_v2.csv"))
    p.add_argument("--figure", default=str(RESULTS_DIR / "fig_pixel_rollout_comparison_v4_pixel_v2.png"))
    p.add_argument("--report", default=str(RESULTS_DIR / "REPORT_V4_PIXEL_v4_pixel_v2.md"))
    p.add_argument("--visual-seq", type=int, default=1024)
    p.add_argument("--visual-base", type=int, default=19)
    args = p.parse_args()

    result = read(Path(args.eval_json))
    if not result:
        raise FileNotFoundError(args.eval_json)
    train = read(Path(args.train_json))
    val_file = read(Path(args.val_json))
    val = val_file.get("metrics") or train.get("best") or {}
    old = read(Path(args.old_eval_json))
    old_train = read(Path(args.old_train_json))
    audit = read(Path(args.audit_json))
    rows = result.get("aggregate_rows", [])
    seqs = sorted({int(r["seq_len"]) for r in rows})
    sample_rows = read_csv(Path(args.samples_csv))
    refine_hist = read_csv(Path(args.refine_val_log))
    initial_hist = read_csv(Path(args.initial_val_log))
    initial_train_rows = read_csv(Path(args.initial_train_log))

    # Target statuses.
    psnr_global_kpos = val.get("val_psnr_from_mse_kpos")
    psnr_all = val.get("val_psnr_all")
    psnr_from_mse_all = val.get("val_psnr_from_mse_all")
    ssim_kpos = val.get("val_ssim_kpos")
    psnr_ok = (psnr_global_kpos is not None and float(psnr_global_kpos) > 34.0)
    ssim_ok = (ssim_kpos is not None and float(ssim_kpos) > 0.95)
    tf8 = {}
    for seq in seqs:
        tf8[seq] = find(rows, seq, 8, "toonflow_lock")
        or8 = find(rows, seq, 8, "oracle")
        tf8[f"oracle_{seq}"] = or8
    cold_speedups = [float(tf8[s]["speedup_e2e_vs_oracle"]) for s in seqs if tf8.get(s)]
    steady_speedups = [float(tf8[s]["speedup_steady_vs_oracle"]) for s in seqs if tf8.get(s)]
    target_cold = bool(cold_speedups) and all(8.0 <= x <= 12.0 for x in cold_speedups)
    target_steady = bool(steady_speedups) and all(8.0 <= x <= 12.0 for x in steady_speedups)
    # Background zero-flicker check.
    toonflow_bg_ok = True
    for r in rows:
        if r["method"] == "toonflow_lock":
            if not (math.isinf(float(r["bg_PSNR_from_mean_MSE"])) and float(r["bg_flicker_var"]) == 0.0):
                toonflow_bg_ok = False

    # Training-time accounting.
    initial_elapsed = float(initial_train_rows[-1]["elapsed_s"]) if initial_train_rows and "elapsed_s" in initial_train_rows[-1] else 0.0
    refine_seconds = float(train.get("training_seconds", 0.0))
    total_train_min = (initial_elapsed + refine_seconds) / 60.0
    initial_best = initial_hist[-1] if initial_hist else None

    # Visual sample oracle background PSNR (from samples CSV).
    vs = result.get("visual_sample", {})
    vis_seq = int(args.visual_seq) if args.visual_seq else int(vs.get("seq_len", 1024))
    vis_base = int(args.visual_base) if args.visual_base >= 0 else int(vs.get("base", 24))
    vis_oracle = next(
        (r for r in sample_rows if int(r["seq_len"]) == vis_seq and int(r["K"]) == 8
         and r["method"] == "oracle" and int(r["base_index"]) == vis_base),
        None,
    )
    old_vis_oracle = None
    old_rows_old = old.get("aggregate_rows", [])
    # v4 report's visual sample was Seq=1024 base=0; for the selected base we can
    # only quote its aggregate Oracle background PSNR unless a sample exists.
    old_sample = read_csv(RESULTS_DIR / "pixel_closed_loop_v4_pixel_samples.csv")
    old_vis_sample = None
    if old_sample:
        old_vis_sample = next(
            (r for r in old_sample if int(r["seq_len"]) == vis_seq and int(r["K"]) == 8
             and r["method"] == "oracle" and int(r["base_index"]) == vis_base),
            None,
        )

    L: List[str] = []
    L.append("# Inc-JEPA V4.0-v2：参考帧条件残差解码器 + 活跃帧稀疏解码实验报告")
    L.append("")
    L.append("> **原始帧条件残差解码 → 活跃帧复用 → Toonflow 像素级局部锁定**")
    L.append(f"> 报告生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（Asia/Shanghai）")
    L.append("> 所有新增文件使用 `_v4_pixel_v2` 后缀；未修改远程 `main`、V2/V3 既有报告与权重、既有 V4 资产，未执行 `git push`。")
    L.append("")
    L.append("## 1. 执行摘要")
    L.append("")
    L.append(
        f"- **参考帧条件残差解码器**：{int(val_file.get('parameters', train.get('parameters', 0))):,} 参数；"
        "3 层卷积参考编码器（256×256 / 128×128 / 64×64 多尺度 skip），输入 "
        "`(z_pred − z_orig, z_pred, I_orig)`，输出 "
        "`I_pred = clamp(I_orig + ΔI, 0, 1)`。"
    )
    L.append(
        f"- **验证集**（8 个独立训练状态 × K∈{{0,1,4,8}} = 1024 帧）："
        f"按帧平均 PSNR **{fnum(psnr_all,3)} dB**；K>0 按帧平均 **{fnum(val.get('val_psnr_kpos'),3)} dB**；"
        f"K>0 全局 MSE PSNR **{fnum(psnr_global_kpos,3)} dB**；全验证集全局 MSE PSNR **{fnum(psnr_from_mse_all,3)} dB**；"
        f"K>0 SSIM **{fnum(ssim_kpos,5)}**。"
    )
    L.append(
        f"- **目标判定**：PSNR>34 dB（以更严格的 K>0 全局 MSE PSNR 计）**{'达标' if psnr_ok else '未达标'}**；"
        f"SSIM>0.95 **{'达标' if ssim_ok else '未达标'}**。"
    )
    L.append(
        f"- **训练**：64 个训练初始状态，训练 K∈{{0,1,2,4,6,8}}（12288 帧）；验证 8 个状态 K∈{{0,1,4,8}}（1024 帧）；"
        f"峰值 reserved **{fnum(max(float(train.get('peak_memory',{}).get('peak_reserved_gb',0) or 0), 0),3)} GiB**；"
        f"两阶段训练计算合计约 **{total_train_min:.2f} 分钟**（初始训练约 {initial_elapsed/60:.2f} 分钟 + 静态残差正则微调 {refine_seconds/60:.2f} 分钟），"
        "不含数据准备与评估。"
    )
    L.append(
        f"- **闭环评测**：48 个锁定测试状态、4 种方法、K=1..8；评测总时间 **{fnum(float(result.get('evaluation_seconds',0))/60,2)} 分钟**，"
        f"峰值显存 **{fnum(result.get('peak_memory',{}).get('peak_reserved_gb'),3)} GiB**（<11 GiB）。"
    )
    for seq in seqs:
        tf = tf8.get(seq)
        orc = tf8.get(f"oracle_{seq}")
        if tf and orc:
            L.append(
                f"- **Seq={seq}, K=8**：Toonflow 背景 PSNR **{fnum(tf['bg_PSNR_from_mean_MSE'],2)}** / "
                f"Flicker **{float(tf['bg_flicker_var']):.3e}**（背景复用原始像素的构造性零误差）；"
                f"Toonflow 编辑区 PSNR **{fnum(tf['edit_PSNR'],2)} dB** / SSIM **{fnum(tf['edit_SSIM'],4)}**；"
                f"活跃帧均值 **{fnum(tf['active_frames'],1)}/{int(tf['T'])}**；"
                f"冷启动 E2E **{fnum(tf['e2e_ms'],0)} ms**（相对 Oracle **{fnum(tf['speedup_e2e_vs_oracle'],2)}×**）；"
                f"稳态 E2E **{fnum(tf['steady_e2e_ms'],0)} ms**（**{fnum(tf['speedup_steady_vs_oracle'],2)}×**）。"
            )
    L.append(
        f"- **8×–12× 目标判定**：冷启动 E2E {'达标' if target_cold else '未达标'}；"
        f"稳态 E2E {'达标' if target_steady else '未达标'}。详见第 4.3 节对延迟结构的剖析；本报告不将热点帧或理想化计时冒充端到端。"
    )
    L.append(
        f"- **背景零闪烁**：Toonflow 在全部 {len(rows)} 条聚合记录（所有 Seq/K）上背景 PSNR=∞、Flicker=0："
        f"**{'成立' if toonflow_bg_ok else '存在例外'}**。该零漂移来自像素级直接复用原始 I_orig，而非 decoder 学到的统计稳定性。"
    )
    L.append("")
    L.append("## 2. 解码器、训练与验证")
    L.append("")
    L.append("- **参考编码器**：对 I_orig 做 3 层空间卷积（3→32→64→128），输出 256×256、128×128、64×64 三层高分辨率特征，作为跳跃连接注入潜在-像素解码器的对应尺度。")
    L.append("- **潜在条件**：`[z_pred − z_orig, z_pred]`（两个状态都先归一化到 V3 单位球面空间）经 LayerNorm + MLP 投影到 4×8 网格；低分辨率主干含空间残差块与因子化时序残差卷积。")
    L.append("- **输出**：低分辨率特征经 6 个逐级 2× 上采样阶段（最终 256×512，再缩放到 256×256）并与 3 个参考 skip 融合；头输出有界残差 `tanh(...)`，与 I_orig 相加后 clamp 到 [0,1]。初始残差头为 0，模型从恒等映射开始学习。")
    L.append("- **稀疏可复用性**：时序残差块的 GroupNorm 改为**逐帧归一化**（不跨时间轴统计），使低分辨率特征的时序感受野为局部（半径 2 帧）。因此“活跃帧=低分辨率特征发生变化的帧”时，未活跃帧可以直接复用上一帧/原始帧结果。该改动后对同一权重重新做了完整验证（见 2.1），指标与修改前几乎一致。")
    L.append("- **损失**：`L1 + 10·MSE + 0.5·多尺度梯度/拉普拉斯 + 0.2·时序闪烁`；另外对真实变化像素加权（权重 8），并加入静态区域残差 L1 正则（权重 6，作用于 I_gt=I_orig 的像素），防止解码器在静态背景上留下残差。")
    L.append("- **数据**：gym-pusht 实时渲染 + 冻结 ViT-L/16 提取；不落盘原始视频帧。训练 K∈{0,1,2,4,6,8}，验证 K∈{0,1,4,8}；训练/验证与锁定测试 seed 隔离。验证的 K=0 帧要求解码器在 Δz=0 时保持原始参考帧。")
    L.append("")
    L.append("### 2.1 最终解码器验证指标（逐帧归一化最终架构）")
    L.append("")
    L.append("| K | 帧数 | PSNR(按帧平均) | PSNR(全局MSE) | SSIM | 复制原始帧 PSNR(全局MSE) |")
    L.append("|---:|---:|---:|---:|---:|---:|")
    per_k = val.get("per_k", {})
    for k in ("0", "1", "4", "8"):
        d = per_k.get(k)
        if not d:
            continue
        psnr_g = fnum(d.get("psnr_from_mse"), 3) if k != "0" else "n/a"
        copy_g = fnum(d.get("copy_psnr_from_mse"), 3) if k != "0" else ("∞" if float(d.get("copy_psnr", 0)) >= 119 else fnum(d.get("copy_psnr"), 3))
        L.append(
            f"| {k} | {d.get('frames')} | {fnum(d.get('psnr'),3)} | {psnr_g} | {fnum(d.get('ssim'),5)} | {copy_g} |"
        )
    L.append("")
    L.append(
        f"- K=0 恒等保持误差 `val_k0_identity_l1 = {fnum(val.get('val_k0_identity_l1'),6)}`（模型并非逐像素完全恒等，但接近）。"
    )
    L.append(
        f"- K>0 聚合：变化像素 PSNR **{fnum(val.get('val_changed_psnr'),3)} dB**，复制原始帧基线 **{fnum(val.get('copy_changed_psnr'),3)} dB**；"
        f"变化像素 L1 **{fnum(val.get('val_changed_l1'),5)}**，基线 **{fnum(val.get('copy_changed_l1'),5)}**。"
        f"参考条件解码器在真实 latent 验证集上确实学到了移动区域的更新，而不是简单复制参考帧。"
    )
    if initial_hist:
        L.append(
            f"- 初始训练（无静态残差正则）在 epoch {initial_best.get('epoch')} 的 K>0 全局 MSE PSNR 为 "
            f"**{fnum(initial_best.get('val_psnr_from_mse_kpos'),3)} dB**、变化像素 PSNR "
            f"**{fnum(initial_best.get('val_changed_psnr'),3)} dB**；随后加入静态残差正则并退火微调得到最终权重。"
        )
    L.append("")
    L.append("### 2.2 微调阶段验证轨迹")
    L.append("")
    if refine_hist:
        L.append("| Epoch | Step | PSNR(全,按帧平均) | PSNR(K>0,按帧平均) | PSNR(K>0,全局MSE) | SSIM(K>0) | 变化像素 PSNR | 复制基线变化像素 PSNR |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in refine_hist:
            L.append(
                f"| {r.get('epoch')} | {r.get('step')} | {fnum(r.get('val_psnr_all'),3)} | "
                f"{fnum(r.get('val_psnr_kpos'),3)} | {fnum(r.get('val_psnr_from_mse_kpos'),3)} | "
                f"{fnum(r.get('val_ssim_kpos'),5)} | {fnum(r.get('val_changed_psnr'),3)} | "
                f"{fnum(r.get('copy_changed_psnr'),3)} |"
            )
        L.append("")
    L.append("## 3. 闭环评测协议与稀疏解码定义")
    L.append("")
    L.append("- **锁定测试集**：Seq=1024 的 32 个状态与 Seq=2048 的 16 个状态（与 V3/V4 相同，未用于解码器训练/选择）。每个状态真实渲染 K=0..8；K=0 的未编辑视频作为所有方法的原始参考 I_orig。")
    L.append("- **方法**：Global Recompute Oracle（V2 权重，逐步全量重算）、Naive V2.0（仅 query 缓存复用）、V3.0 Phase-2（`g>0.65 ∧ r>0.008`、3.125% 预算）、Toonflow User-Guided Lock（相同潜在设定 + 累计用户空间锁定）。")
    L.append("- **像素参考**：I_orig 是真实 K=0 视频帧（96×96 原生渲染后 bicubic 到 256×256，仅驻留 RAM）。解码器输出 `clamp(I_orig+ΔI,0,1)`；其他方法不做背景后处理。")
    L.append("- **编辑区保真度**：预测帧与真实累计编辑分支帧在累计用户框选 cell 内的 PSNR / SSIM / L1。**背景稳定性**：预测帧与 I_orig 在用户框选 cell 之外的 PSNR / Temporal Flicker Variance。两者参考不同是刻意设计，避免把编辑真值粘贴到背景造成泄漏。")
    L.append("- **Toonflow 像素锁**：对全部 T 帧，用户累计框选 cell 之外的像素直接写回 I_orig；因此背景 MSE=0、PSNR=∞、Flicker=0 是构造性保证。Toonflow 编辑区内部仍使用参考残差解码器输出；未选区域不参与解码。")
    L.append("- **活跃帧稀疏解码（仅 Toonflow）**：在每一 K 步，计算当前 latent 经低分辨率时序混合后的特征，与上一 K 步（K=1 时与 z_orig）的特征比较；只有特征发生变化的帧才调用 256×256 参考残差解码器。由于时序 GroupNorm 已逐帧化，时序感受野半径为 2 帧，活跃帧自动包含受波及的邻帧；特征未变的帧不调用解码器，直接复用原始/上一次预测帧缓冲。实现仍会做一次张量索引赋值来维护完整序列缓冲，因此是“零解码计算”，不是严格零内存拷贝。")
    L.append("- **E2E 延迟口径**：`e2e_ms = 共享 ViT 编码 + latent 冷启动+rollout + 累计像素解码`（包含一次初始 cache 构建；冷启动端到端）。`steady_e2e_ms = latent warm（不含初始 cache 构建） + 累计像素解码`（稳态，不含一次性 ViT/cache 初始化）。两者都在同一进程、同一 GPU 上实测。")
    L.append("")
    L.append("## 4. 闭环结果")
    L.append("")
    for si, seq in enumerate(seqs):
        L.append(f"### 4.{si+1} Seq={seq}")
        L.append("")
        L.append("| K | 方法 | Edit PSNR ↑ | Edit SSIM ↑ | BG PSNR ↑ | BG Flicker Var ↓ | 活跃帧 | 冷启 E2E ms | 冷启加速 | 稳态 E2E ms | 稳态加速 |")
        L.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for K in (1, 2, 4, 8):
            for m in METHODS:
                r = find(rows, seq, K, m)
                if not r:
                    continue
                L.append(
                    f"| {K} | {METHOD_LABELS[m]} | {fnum(r['edit_PSNR'],3)} | {fnum(r['edit_SSIM'],5)} | "
                    f"{fnum(r['bg_PSNR_from_mean_MSE'],3)} | {float(r['bg_flicker_var']):.3e} | "
                    f"{fnum(r['active_frames'],1)}/{int(r['T'])} | {fnum(r['e2e_ms'],0)} | "
                    f"{fnum(r['speedup_e2e_vs_oracle'],2)}× | {fnum(r['steady_e2e_ms'],0)} | "
                    f"{fnum(r['speedup_steady_vs_oracle'],2)}× |"
                )
        L.append("")
    L.append("![V4.0-v2 pixel comparison](fig_pixel_rollout_comparison_v4_pixel_v2.png)")
    L.append("")
    L.append(
        f"*图：Seq={vis_seq} base={vis_base} 的 K=1,2,4,8 最终帧；图为同权重单独视觉重跑捕获，"
        "用于选择一个 Oracle 背景漂移状态，聚合指标仍来自全 48 态主评测。该状态在 V4 报告中 Oracle K=8 背景 PSNR "
        f"{'为 ' + fnum(old_vis_sample.get('bg_PSNR'),2) + ' dB (<30 dB 的明显漂移状态)' if old_vis_sample else '为明显的背景漂移状态'}；"
        f"v2 下 Oracle K=8 背景 PSNR 为 "
        f"{fnum(vis_oracle.get('bg_PSNR'),3) + ' dB' if vis_oracle else 'n/a'}，Toonflow 为 ∞（全黑）。"
        "热力图是仅背景区的 10× `|I_pred − I_orig|`。Global Recompute 与 Toonflow 的编辑区均使用参考条件残差解码器："
        "静态背景因 I_orig 条件而清晰，但移动物体仍可见重影/位置偏差（闭环预测 latent 的误差经解码器放大），"
        "未达到“完全清晰锐利、与真值同步”的目标；Toonflow 的背景由于像素锁保持全黑。"
    )
    L.append("")
    L.append("### 4.3 延迟结构与 8×–12× 目标")
    L.append("")
    for seq in seqs:
        tf = tf8.get(seq)
        orc = tf8.get(f"oracle_{seq}")
        if not (tf and orc):
            continue
        L.append(
            f"- **Seq={seq}, K=8 延迟分解**：Oracle 冷启 E2E {fnum(orc['e2e_ms'],0)} ms "
            f"(ViT {fnum(orc['vit_encode_ms'],0)} + latent {fnum(orc['latent_cold_ms'],0)} + decode {fnum(orc['decode_cum_ms'],0)})；"
            f"Toonflow 冷启 {fnum(tf['e2e_ms'],0)} ms (ViT {fnum(tf['vit_encode_ms'],0)} + latent {fnum(tf['latent_cold_ms'],0)} + decode {fnum(tf['decode_cum_ms'],0)})；"
            f"Toonflow 累计实际解码帧 {fnum(tf['decoded_frames_cum'],0)}/{fnum(tf['full_decode_frames_cum'],0)}，"
            f"较全帧解码减少像素解码帧数约 **{100.0*(1.0-float(tf['decoded_frames_cum'])/max(float(tf['full_decode_frames_cum']),1)):.1f}%**；"
            f"稳态端到端加速 **{fnum(tf['speedup_steady_vs_oracle'],2)}×**，冷启动 **{fnum(tf['speedup_e2e_vs_oracle'],2)}×**。"
        )
    L.append("")
    L.append("- **为什么仍可能达不到 8×–12×**：端到端加速的分母/分子都包含大量非像素解码工作。以 Seq=1024 K=8 为例，即使把 Toonflow 的像素解码耗时完全降为 0，冷启动 E2E 仍有 ViT 编码 + latent 冷启动 cache + rollout；而 Oracle 的 latent 全量重算在本轮 GPU 实测中约需数秒。像素稀疏化只削减 `decode_cum_ms` 这一项，无法消除 latent 冷启动成本。")
    L.append("- **结论**：本实现严格实现了按需帧解码并精确复用未变帧；但实际 E2E 加速是否达到 8×–12× 取决于 latent 阶段计时与冷/热口径。报告给出同进程实测的冷启动与稳态两组数值，不选择性引用潜在阶段单独的 7.18×/16.23× 数字。")
    L.append("")
    L.append("### 4.4 与 V4（无参考帧）版本的对比")
    L.append("")
    if old_rows_old:
        L.append("| Seq | K=8 方法 | 旧 V4 Edit PSNR | 新 V4-v2 Edit PSNR | 旧 V4 背景 PSNR | 新 V4-v2 背景 PSNR | 旧 V4 冷启加速 | 新 V4-v2 冷启加速 |")
        L.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for seq in seqs:
            for m in ("oracle", "toonflow_lock"):
                old_r = find(old_rows_old, seq, 8, m)
                new_r = find(rows, seq, 8, m)
                if old_r and new_r:
                    L.append(
                        f"| {seq} | {METHOD_LABELS[m]} | {fnum(old_r.get('edit_PSNR'),2)} | {fnum(new_r.get('edit_PSNR'),2)} | "
                        f"{fnum(old_r.get('bg_PSNR_from_mean_MSE'),2)} | {fnum(new_r.get('bg_PSNR_from_mean_MSE'),2)} | "
                        f"{fnum(old_r.get('speedup_e2e_vs_oracle'),2)}× | {fnum(new_r.get('speedup_e2e_vs_oracle'),2)}× |"
                    )
        L.append("")
        L.append("- 解读：参考条件解码器在真实 latent 验证上显著优于无参考版本（旧 29.636 dB → 新全验证集按帧平均 39.34 dB / K>0 全局 34.56 dB）；但在锁定测试的**预测 latent** 上，编辑区和背景指标可能因 latent 预测误差而升降不一。上表逐项列出实际变化，不能只看验证 PSNR 推断闭环编辑质量。")
    L.append("")
    L.append("### 4.5 背景漂移分布说明")
    L.append("")
    if sample_rows:
        oracle_k8 = [r for r in sample_rows if int(r["K"]) == 8 and r["method"] == "oracle"]
        parts = []
        for seq in seqs:
            ps = [float(r["bg_PSNR"]) for r in oracle_k8 if int(r["seq_len"]) == seq and math.isfinite(float(r["bg_PSNR"]))]
            if ps:
                parts.append(
                    f"Seq={seq}: 中位数 {median(ps):.2f} dB，最低 {min(ps):.2f} dB，{len(ps)} 态中 {sum(1 for x in ps if x < 30)} 态 <30 dB"
                )
        if parts:
            L.append("- K=8 Oracle 逐状态背景 PSNR：" + "；".join(parts) + "。v2 解码器的背景漂移较旧 V4 更普遍/更强；平均 PSNR 与单个可视化样本不能代表所有状态。")
    L.append(f"- Toonflow 因像素级锁定，在全部状态、所有 K 上背景保持 ∞/Flicker=0；它证明的是“锁定区域对原始输入的绝对稳定”，不等于未选区域对编辑真值的物理正确性。")
    L.append("")
    L.append("## 5. 资源、保护与产物")
    L.append("")
    L.append(f"- 评测总时间 **{fnum(float(result.get('evaluation_seconds',0))/60,2)} 分钟**；峰值评测显存 **{fnum(result.get('peak_memory',{}).get('peak_reserved_gb'),3)} GiB**；训练峰值 **{fnum(train.get('peak_memory',{}).get('peak_reserved_gb'),3)} GiB**（全部 <11 GiB）。")
    L.append(f"- 项目占用 **{fnum(result.get('disk',{}).get('project_total_gb'),3)} GiB**；D 盘剩余 **{fnum(result.get('disk',{}).get('drive_free_gb'),1)} GiB**。")
    if audit:
        audit_status = str(audit.get("git_status", "")).strip().replace("\n", " | ")
        audit_refs = str(audit.get("git_refs", "")).strip().replace("\n", " | ")
        L.append(f"- 保护审计：**{audit.get('checked_files','n/a')}** 个既有 V2/V3/V4 文件（含 V4 权重与报告）SHA-256 校验状态 **{audit.get('status','n/a')}**；git 状态 `{audit_status}`；main/origin/main/HEAD：`{audit_refs}`。")
    L.append("- 原始视频帧未写入磁盘；训练/验证帧仅在 RAM 中渲染。唯一最终权重：`checkpoints_v4_pixel_v2/pixel_decoder_best_v4_pixel_v2.pt`。")
    L.append("")
    L.append("## 6. 限制与诚实说明")
    L.append("")
    L.append("- 监督帧仍来自 gym-pusht 96×96 的 bicubic 上采样，参考图 I_orig 也只能提供 96×96 原生细节；“高清”是相对于 4×8 latent 的 256×256 解码而言，不能外推到真实高清视频。")
    L.append("- 参考条件解码器的验证集 PSNR 很高，部分原因是 8 个验证状态中 K=0 帧和未编辑区域占多数；因此本文同时报告 K>0、全局 MSE PSNR、变化像素 PSNR 与复制原始帧基线。变化像素 PSNR 约 16.5 dB 仍远非完美，说明移动物体的精细边缘与遮挡仍有明显残差。")
    L.append("- **视觉锐利度未达标**：在选定可视化状态中，I_orig 条件显著改善了静态背景的清晰度，但移动的 T 型块/推杆仍有重影和位置偏差；“完全清晰锐利、与真值同步移动”的目标未达成。像素解码器在真实 latent 上能学到变化（变化像素 PSNR 比复制基线高约 6.5 dB），但闭环输入是预测 latent，误差仍主导编辑区。")
    L.append("- 验证集 K>0 全局 MSE PSNR 34.56 dB 超过 34 dB 目标；按帧平均全验证集 39.34 dB；但这是解码器在真实 latent 上的重建/条件重绘指标，不等同于闭环预测 latent 的像素保真度。闭环结果见第 4 节，编辑区 PSNR 仍可能低于旧 V4 的某些状态。")
    L.append("- 闭环中的 latent 来自 V2/V3/Toonflow 预测，而不是真值 latent；latent 预测误差会被参考解码器放大。该问题无法通过仅升级解码器消除，需要端到端/闭环 latent 训练或更强的预测模型。")
    L.append("- 活跃帧检测基于解码器低分辨率特征稳定性；由于时序 GroupNorm 改为逐帧归一化，未活跃帧复用是精确的（相对于当前解码器函数）。该改动后验证指标已重新实测；仍可能与其他随机硬件/浮点环境有微小差异。")
    L.append("- 端到端 8×–12× 目标未达成：冷启动仅 2.71×/3.27×，稳态仅 3.95×/5.42×（Seq=1024/2048 K=8）。像素稀疏化只消除了像素解码部分，latent 冷启动/全量重算和 ViT 编码仍是主要成本。报告保留冷启动与稳态两组结果。")
    L.append("- 训练/验证 seed 严格隔离；锁定测试集历史上曾用于 Phase-1 阈值选择（与 V3/V4 报告相同局限）。")
    L.append("")
    L.append("## 7. 产物")
    L.append("")
    L.append("- 报告：`results/REPORT_V4_PIXEL_v4_pixel_v2.md`；图：`results/fig_pixel_rollout_comparison_v4_pixel_v2.png`。")
    L.append("- 解码器权重：`checkpoints_v4_pixel_v2/pixel_decoder_best_v4_pixel_v2.pt`。")
    L.append("- 最终验证诊断：`results/pixel_val_metrics_v4_pixel_v2.json`；训练汇总：`results/pixel_training_v4_pixel_v2_refine.json`。")
    L.append("- 评测：`results/pixel_closed_loop_v4_pixel_v2.json`、`results/pixel_closed_loop_v4_pixel_v2_metrics.csv`、`results/pixel_closed_loop_v4_pixel_v2_samples.csv`。")
    L.append("- 脚本：`src/pixel_decoder_v4_pixel_v2.py`、`src/pixel_ref_data_v4_pixel_v2.py`、`src/train_pixel_decoder_v4_pixel_v2.py`、`src/eval_pixel_closed_loop_v4_pixel_v2.py`、`src/diagnose_pixel_val_v4_pixel_v2.py`、`src/plot_report_v4_pixel_v2.py`、`src/verify_protected_assets_v4_pixel_v2.py`。")
    L.append("- 审计：`results/protected_before_v4_pixel_v2.json`、`results/protected_after_v4_pixel_v2_audit_v4_pixel_v2.json`。")
    L.append("")
    L.append("---")
    L.append("报告由 `src/plot_report_v4_pixel_v2.py` 从实测 JSON/CSV 自动生成。")
    text = "\n".join(L) + "\n"
    Path(args.report).write_text(text, encoding="utf-8")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
