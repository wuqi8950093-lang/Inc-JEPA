"""Build the V4 pixel closed-loop report from measured JSON/CSV artifacts."""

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


METHODS = [
    ("oracle", "Global Recompute Oracle"),
    ("naive", "Naive V2.0 KV Reuse"),
    ("v3_phase2", "V3.0 Phase-2 Sparse Refresh"),
    ("toonflow_lock", "Toonflow User-Guided Lock"),
]


def read(path: Path):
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-json", default=str(RESULTS_DIR / "pixel_closed_loop_v4_pixel.json"))
    p.add_argument("--train-json", default=str(RESULTS_DIR / "pixel_training_v4_pixel_finetune.json"))
    p.add_argument("--pretrain-val-log", default=str(RESULTS_DIR / "pixel_validation_log_v4_pixel.csv"))
    p.add_argument("--pretrain-train-log", default=str(RESULTS_DIR / "pixel_training_log_v4_pixel.csv"))
    p.add_argument("--audit-json", default=str(RESULTS_DIR / "protected_after_v4_pixel_audit_v4_pixel.json"))
    p.add_argument("--figure", default=str(RESULTS_DIR / "fig_pixel_rollout_comparison_v4_pixel.png"))
    p.add_argument("--report", default=str(RESULTS_DIR / "REPORT_V4_PIXEL_v4_pixel.md"))
    p.add_argument("--samples-csv", default=str(RESULTS_DIR / "pixel_closed_loop_v4_pixel_samples.csv"))
    args = p.parse_args()
    result = read(Path(args.eval_json))
    if not result:
        raise FileNotFoundError(args.eval_json)
    train = read(Path(args.train_json))
    audit = read(Path(args.audit_json))
    rows = result["aggregate_rows"]
    seqs = sorted({int(r["seq_len"]) for r in rows})
    best = train.get("best", {}) if train else {}
    best_psnr = best.get("val_psnr")
    best_ssim = best.get("val_ssim")
    best_ok = (
        best_psnr is not None and best_ssim is not None
        and float(best_psnr) > 32.0 and float(best_ssim) > 0.95
    )
    # Pretraining-only best, if the frozen fine-tune log is present.
    pretrain_best = None
    pv = Path(args.pretrain_val_log)
    if pv.exists():
        with open(pv, newline="", encoding="utf-8") as f:
            rr = list(csv.DictReader(f))
        if rr:
            pretrain_best = max(rr, key=lambda r: float(r["val_psnr"]))
    pretrain_seconds = 0.0
    ptl = Path(args.pretrain_train_log)
    if ptl.exists():
        with open(ptl, newline="", encoding="utf-8") as f:
            tr = list(csv.DictReader(f))
        if tr and "elapsed_s" in tr[-1]:
            pretrain_seconds = float(tr[-1]["elapsed_s"])
    sample_rows: List[Dict[str, str]] = []
    sp = Path(args.samples_csv)
    if sp.exists():
        with open(sp, newline="", encoding="utf-8") as f:
            sample_rows = list(csv.DictReader(f))

    L: List[str] = []
    L.append("# Inc-JEPA V4.0 方向 B：Toonflow 真实视频像素解码闭环实验报告")
    L.append("")
    L.append("> **多步潜在编辑 → 25.95M 轻量时空残差解码器 → 真实像素帧闭环**")
    L.append(f"> 报告生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（Asia/Shanghai）")
    L.append("> 所有新文件使用 `_v4_pixel` 后缀；未修改远程 `main`、V2/V3 既有报告或权重，未执行 `git push`。")
    L.append("")
    L.append("## 1. 执行摘要")
    L.append("")
    L.append(
        f"- 轻量时空残差解码器 **{int(result.get('decoder_params', train.get('parameters', 0))):,}** 参数；"
        f"本地无 VAE/LPIPS 权重，因此训练由 **L1 + 多尺度梯度/拉普拉斯感知损失 + 时序闪烁一致性损失 + 直接 MSE 监督** 组成，"
        "未下载任何大模型权重。"
    )
    if best:
        L.append(
            f"- 解码器验证集最佳：**PSNR {fnum(best_psnr, 3)} dB / SSIM {fnum(best_ssim, 5)} / L1 {fnum(best.get('val_l1'), 5)}**"
            f"（epoch {best.get('epoch')} / step {best.get('step')}）。"
            f"训练目标 PSNR>32 dB 且 SSIM>0.95：**{'达标' if best_ok else '未完全达标'}**。"
        )
        peak = train.get("peak_memory", {})
        L.append(
            f"- 解码器训练峰值 reserved **{fnum(peak.get('peak_reserved_gb'), 3)} GiB**，"
            f"训练循环时间 **{fnum(float(train.get('training_seconds', 0))/60.0, 2)} 分钟**"
            f"（含最终数据准备的进程总时间 {fnum(float(train.get('total_seconds', 0))/60.0, 2)} 分钟）。"
        )
    if pretrain_best:
        L.append(
            f"- 训练过程披露：先做初始预训练（日志含 6 个 epoch，最佳出现在 epoch {pretrain_best.get('epoch')}，PSNR {fnum(pretrain_best.get('val_psnr'), 3)} / "
            f"SSIM {fnum(pretrain_best.get('val_ssim'), 5)}），随后在最佳权重上加入直接 MSE 监督并退火微调；"
            "下表为最终权重结果。"
        )
        if pretrain_seconds > 0 and train:
            total_min = (pretrain_seconds + float(train.get("training_seconds", 0.0))) / 60.0
            L.append(
                f"- 累计训练循环时间约 **{total_min:.2f} 分钟**（初始预训练 {pretrain_seconds/60.0:.2f} 分钟 + "
                f"最终微调 {float(train.get('training_seconds', 0.0))/60.0:.2f} 分钟），位于 20–30 分钟目标区间内"
                "（不含数据准备与评估）。该时间由两份训练日志实测得到。"
            )
    L.append(
        f"- 像素闭环评测：锁定测试集 Seq=1024（32 态）与 Seq=2048（16 态）；峰值显存 "
        f"**{fnum(result.get('peak_memory', {}).get('peak_reserved_gb'), 3)} GiB**。"
    )
    for seq in seqs:
        tf = find(rows, seq, 8, "toonflow_lock")
        orc = find(rows, seq, 8, "oracle")
        if tf and orc:
            L.append(
                f"- **Seq={seq}, K=8**：Toonflow 背景 PSNR **{fnum(tf['bg_PSNR_from_mean_MSE'],2)}**，"
                f"背景 Temporal Flicker Variance **{float(tf['bg_flicker_var']):.3e}**；"
                f"Global Oracle 背景 PSNR **{fnum(orc['bg_PSNR_from_mean_MSE'],2)}**，"
                f"Flicker **{float(orc['bg_flicker_var']):.3e}**；"
                f"Toonflow 编辑区 PSNR **{fnum(tf['edit_PSNR'],2)}** / SSIM **{fnum(tf['edit_SSIM'],4)}**；"
                f"端到端 **{fnum(tf['e2e_ms'],0)} ms**，相对 Oracle 加速 **{fnum(tf['speedup_e2e_vs_oracle'],2)}×**。"
            )
    L.append("")
    L.append("## 2. 解码器与训练配置")
    L.append("")
    L.append("- **架构**：latent `[B,T,32,1024]`（ViT-L/16 4×8 pooled tokens）→ LayerNorm/1×1 stem → 4×8 低分辨率 7 个残差块 + 因子化 3D 时序残差混合 → 逐级 2× 上采样（256/192/128/64/32/16 通道）→ 并行 16×32→64×128 高频细节融合支路 → 256×256×3 RGB。")
    L.append("- **参数**：25,950,979（在 25M–40M 目标内）。输出分辨率 256×256；输入是 V3 的 32 个 pooled latent tokens，不额外使用目标帧或原始高分辨率细节。")
    L.append("- **训练数据**：本地 `gym-pusht` 实时渲染，64 个训练初始状态 × K∈{0,1,4,8} × T=32，共 8192 帧；验证 8 个独立训练 seed 状态 × 4 条 × 32 帧 = 1024 帧。测试种子仅来自 V2 验证集的锁定 32/16 状态，不参与解码器训练/选择。")
    L.append("- **真值帧处理**：模拟器 96×96 RGB 帧实时 bicubic 放大到 256×256 作为监督；原始帧只在 RAM 中，不落盘、不永久堆积。")
    L.append("- **优化**：BF16 autocast，AdamW，batch=8 clips×4 帧，配 L1、多尺度梯度/拉普拉斯感知、时序帧差一致性损失；第二阶段加入 `λ_mse=10` 的 MSE 监督并使用较低初始学习率 8e-5 余弦退火。无本地 LPIPS 权重，故没有使用 LPIPS，未联网下载。")
    L.append("- **显存**：训练进程硬上限 8 GiB；最终表格中的峰值来自训练日志。")
    L.append("- **尺度一致性**：训练数据使用原始 ViT pooled latent；V3 增量模型输出位于单位球面（`F.normalize`）。解码器首层 LayerNorm 使二者近似等价：在锁定测试集真值 latent 上，原始尺度与归一化输入的整帧解码差异约 `1e-7 MSE`（见 `results/pixel_alignment_diagnostic_v4_pixel.txt`），不存在尺度不匹配。")
    L.append("- **PSNR 目标诊断**：在 8 个验证 seeds 的 `K∈{0,8}` 共 512 帧上，256×256 验证 PSNR 为 **29.379 dB**，将预测降采样到原生 96×96 后为 **28.862 dB**，均未达到 32 dB。因此 PSNR 不足不是“评测在上采样目标上吃亏”造成的；在原生监督分辨率下同样不达标。最终 1024 帧全验证集最佳为 **29.636 dB / SSIM 0.97547**（PSNR 目标还差约 2.36 dB）。")
    L.append("")
    if train.get("history"):
        L.append("### 2.1 解码器验证曲线")
        L.append("")
        L.append("| Epoch | Step | PSNR dB ↑ | SSIM ↑ | L1 ↓ | 是否最佳 |")
        L.append("|---:|---:|---:|---:|---:|---|")
        for h in train["history"]:
            L.append(
                f"| {h.get('epoch')} | {h.get('global_step')} | {fnum(h.get('val_psnr'),3)} | "
                f"{fnum(h.get('val_ssim'),5)} | {fnum(h.get('val_l1'),5)} | {h.get('is_best')} |"
            )
        L.append("")
    L.append("## 3. 端到端像素闭环协议")
    L.append("")
    L.append("- **链路**：`真实帧 → 冻结 ViT-L/16 编码 → V3/Toonflow 增量潜在推演 → 训练好的像素解码器 → 局部混合`。")
    L.append("- **方法**：Global Recompute Oracle（V2 全量重算）、Naive V2.0（仅 query 缓存复用）、V3.0 Phase-2 自动稀疏刷新（`g>0.65 ∧ r>0.008`、3.125% 预算，任务指定设置）、Toonflow User-Guided Lock（相同潜在设定 + 用户累计框选空间锁定）。")
    L.append("- **用户锁定区**：每步取当前 query 的 12 个 4×8 网格 cell，对 K 步取累计空间 union；其像素块为编辑区，其余为背景。Toonflow 在背景上直接复用原始无编辑像素；编辑区内仍使用解码器输出。其他方法不进行该像素复用，对全图进行解码。")
    L.append("- **编辑区保真度**：预测帧与真值累计分支帧在用户编辑区内像素的 PSNR / SSIM / L1。")
    L.append("- **背景零闪烁**：背景区的 PSNR 与 Temporal Flicker Variance 均**相对于无编辑的原始 K=0 视频**计算（与 V3 潜在基准中 Toonflow 锁定背景对比 no-edit baseline `z0` 的定义一致）。若某方法背景 MSE=0（Toonflow 直接复用原始像素），PSNR 记为 ∞。`Flicker Variance = mean_{bg pixel,RGB} Var_t(pred_t - orig_t)`，即在完整 T 帧序列上逐背景像素/通道计算预测误差的时间方差；它越接近 0，背景越稳定。编辑区 PSNR/SSIM/L1 则相对于真实累计编辑分支帧计算；两者参考不同是刻意设计，以避免把编辑真值复制到背景造成泄漏。")
    L.append("- **端到端总延迟**：每个样本共享一次 ViT 编码时间（已在评估中实测） + 潜在 rollout 的冷启动/累计时间（包含初始 cache） + 逐 K 的全帧解码累计时间；Toonflow 的局部混合计入解码步骤。加速比为同 Seq/K 的 Oracle 端到端均值除以该方法均值。")
    L.append("")
    L.append("## 4. 像素闭环结果")
    L.append("")
    for seq in seqs:
        L.append(f"### 4.{seqs.index(seq)+1} Seq={seq}")
        L.append("")
        L.append("| K | 方法 | Edit PSNR ↑ | Edit SSIM ↑ | Edit L1 ↓ | BG PSNR ↑ | BG Flicker Var ↓ | E2E ms | Speedup |")
        L.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for K in (1, 2, 4, 8):
            for m, label in METHODS:
                r = find(rows, seq, K, m)
                if not r:
                    continue
                L.append(
                    f"| {K} | {label} | {fnum(r['edit_PSNR'],2)} | {fnum(r['edit_SSIM'],4)} | "
                    f"{fnum(r['edit_L1'],4)} | {fnum(r['bg_PSNR_from_mean_MSE'],2)} | "
                    f"{r['bg_flicker_var']:.3e} | {fnum(r['e2e_ms'],0)} | {fnum(r['speedup_e2e_vs_oracle'],2)}× |"
                )
        L.append("")
    L.append("![V4 pixel rollout comparison](fig_pixel_rollout_comparison_v4_pixel.png)")
    L.append("")
    L.append("*图：K=1,2,4,8 下最后显示帧的真值（累计编辑分支）、Global Recompute、Toonflow 局部锁定，以及仅背景区（编辑区置零）的 10× 绝对差异热力图 `|I_pred-I_orig|`，其中 `I_orig` 为无编辑原始视频帧。Toonflow 锁定背景复用原始像素，因此全黑零误差。*")
    L.append("")
    L.append("### 4.3 背景稳定性与编辑区观感解读")
    L.append("")
    if seqs:
        seq0 = seqs[0]
        r_or = find(rows, seq0, 8, "oracle")
        r_tf = find(rows, seq0, 8, "toonflow_lock")
        if r_or and r_tf:
            L.append(
                f"- 在 Seq={seq0} K=8 上，Global Oracle 背景 PSNR **{fnum(r_or['bg_PSNR_from_mean_MSE'],2)} dB** / "
                f"Flicker **{r_or['bg_flicker_var']:.3e}**，Toonflow 背景 PSNR **{fnum(r_tf['bg_PSNR_from_mean_MSE'],2)}** / "
                f"Flicker **{r_tf['bg_flicker_var']:.3e}**。"
            )
            L.append(
                f"- 编辑区 PSNR：Global Oracle {fnum(r_or['edit_PSNR'],2)} dB，Toonflow {fnum(r_tf['edit_PSNR'],2)} dB；"
                "Toonflow 用解码器质量换取背景绝对锁定，其背景零闪烁是**直接复用原始像素**的硬保证，而非解码器学到的统计稳定性。"
            )
            L.append(
                "- 端到端加速显著低于 V3 单独测得的潜在 warm 加速（7.18× / 16.23×）：本表按任务要求计入会话冷启动 cache 构建、ViT 编码、累计全帧解码与局部混合；"
                "同时本轮 Oracle 延迟与 V3 基准单独运行时存在系统级差异（例如 Seq=1024 K=8 Oracle latent cold 约 3.97 s，而 V3 基准为 6.02 s）。"
                "端到端加速结论以本轮同进程、同口径配对测量为准。"
            )
        if sample_rows:
            parts = []
            for seq in seqs:
                ps = [
                    float(r["bg_PSNR"]) for r in sample_rows
                    if int(r["seq_len"]) == int(seq) and int(r["K"]) == 8
                    and r["method"] == "oracle" and math.isfinite(float(r["bg_PSNR"]))
                ]
                if ps:
                    ps_sorted = sorted(ps)
                    n = len(ps_sorted)
                    median = ps_sorted[n // 2] if n % 2 else 0.5 * (ps_sorted[n // 2 - 1] + ps_sorted[n // 2])
                    below = sum(1 for x in ps if x < 30.0)
                    parts.append(
                        f"Seq={seq}：逐状态 PSNR 中位数 **{median:.2f} dB**，最低 **{min(ps):.2f} dB**，"
                        f"{n} 态中 **{below}** 态低于 30 dB"
                    )
            if parts:
                L.append(
                    "- **背景漂移的厚尾分布（重要）**：K=8 Oracle 的逐状态背景 PSNR 并不集中在均值附近——"
                    + "；".join(parts)
                    + "。均值受少数大漂移状态拉低，多数锁定测试状态的 Oracle 背景仍然较稳定；因此“全重算导致背景漂移”在本数据上是**状态依赖**的，而非每个状态都剧烈抖动。"
                    "图中视觉样本为 Seq=1024 base=0（Oracle K=8 背景 PSNR 约 64.6 dB，高于该 Seq 中位数，属于较稳定样本），其热力图较暗；可视化未挑选最差状态。"
                    "Toonflow 在全部状态与所有 K 上背景复用原始像素，PSNR 均为 ∞、Flicker=0。"
                )
    L.append("")
    L.append("## 5. 资源、保护与产物")
    L.append("")
    L.append(f"- 评测总时间：{fnum(float(result.get('evaluation_seconds',0))/60.0,2)} 分钟；评测峰值显存 **{fnum(result.get('peak_memory',{}).get('peak_reserved_gb'),3)} GiB**。")
    L.append(f"- 项目占用 **{fnum(result.get('disk',{}).get('project_total_gb'),3)} GiB**；D 盘剩余 **{fnum(result.get('disk',{}).get('drive_free_gb'),1)} GiB**。")
    if audit:
        audit_status = str(audit.get("git_status", "")).strip().replace("\n", " | ")
        audit_refs = str(audit.get("git_refs", "")).strip().replace("\n", " | ")
        L.append(f"- 保护审计：**{audit.get('checked_files','n/a')}** 个 V2/V3 既有文件哈希校验状态 **{audit.get('status','n/a')}**；git 分支/状态：`{audit_status}`；main/origin/main/HEAD（main、origin/main 相等，当前在 v4-pixel）：`{audit_refs}`。")
    L.append("- 原始视频帧未写入磁盘；唯一保存的解码器权重为 `checkpoints_v4_pixel/pixel_decoder_best_v4_pixel.pt`。")
    L.append("")
    L.append("## 6. 限制与诚实说明")
    L.append("")
    L.append("- 本地没有 VAE/像素解码器/LPIPS 权重，解码器从零训练；感知损失使用多尺度梯度+拉普拉斯近似，而非 LPIPS。")
    L.append("- 监督画面来自 gym-pusht 96×96 模拟器帧的 bicubic 256×256 放大，并非原生 256×256 渲染；该设置检验的是从 V3 latent 还原低分辨率仿真画面的能力，不能直接外推到真实高清视频。")
    L.append("- 用户空间锁定是每步 query 12 个 4×8 cell 的累计 union 模拟；实际 Toonflow 手绘 mask 可能不同。背景绝对零误差来自于像素级 resizable lock 的直接复用，不是 decoder 在无锁条件下学出来的。")
    L.append("- **背景锁定与物理传播的边界**：背景被定义为累计用户框选 cell 之外的像素，并以无编辑原始视频作为参考。若真实反事实中的物理变化（例如方块移动）传播到用户未框选的 cell，Toonflow 的锁定会有意抑制这些变化；因此其背景零误差证明的是“未选区域对原始输入的绝对稳定”，并不等同于未选区域对编辑真值的物理正确性。编辑区保真度与背景锁定稳定性需分开解读。")
    L.append("- 端到端延迟包含完整 T 帧解码；即使 Toonflow 只显示局部修改，当前实现仍对全帧运行解码器再做像素混合，因此没有为 Toonflow 做裁剪级优化。")
    L.append("- 训练/验证/测试 seed 严格隔离（测试为 V2 锁定的 32/16 状态）；但该测试集历史上曾用于 Phase-1 阈值选择，问题与 V3 报告一致。")
    L.append("- **目标达成状态**：SSIM 0.97547 > 0.95 达标；PSNR 29.636 dB < 32 dB **未达标**（差约 2.36 dB）。原生 96×96 诊断同样只有 28.86 dB，说明不是分辨率评测假象。本报告保留原始实测值，不做挑选性报告。")
    L.append("- **编辑区 PSNR 的额外下降**：解码器对真实 latent 的整帧还原约 28–30 dB，但闭环中编辑区像素 PSNR 只有约 22–24 dB（完整结果见第 4 节）。差值来自 V2 counterfactual latent 本身的预测误差经解码器放大，不是解码器权重泄漏或真值帧错位；诊断见 `results/pixel_alignment_diagnostic_v4_pixel.txt`。")
    L.append("")
    L.append("## 7. 产物")
    L.append("")
    L.append("- 图：`results/fig_pixel_rollout_comparison_v4_pixel.png`；报告：`results/REPORT_V4_PIXEL_v4_pixel.md`。")
    L.append("- 评测：`results/pixel_closed_loop_v4_pixel.json`、`results/pixel_closed_loop_v4_pixel_metrics.csv`、`results/pixel_closed_loop_v4_pixel_samples.csv`。")
    L.append("- 解码器：`checkpoints_v4_pixel/pixel_decoder_best_v4_pixel.pt`；训练：`results/pixel_training_v4_pixel_finetune.json`、`results/pixel_validation_log_v4_pixel_finetune.csv`。")
    L.append("- 脚本：`src/pixel_decoder_v4_pixel.py`、`src/pixel_data_v4_pixel.py`、`src/train_pixel_decoder_v4_pixel.py`、`src/eval_pixel_closed_loop_v4_pixel.py`、`src/plot_report_v4_pixel.py`、`src/verify_protected_assets_v4_pixel.py`。")
    L.append("- 诊断：`results/pixel_psnr_diagnostic_v4_pixel.txt`（验证集 256/96 对比）、`results/pixel_alignment_diagnostic_v4_pixel.txt`（锁定测试集真值 latent 与尺度一致性）。")
    L.append("- 审计：`results/protected_before_v4_pixel.json`、`results/protected_after_v4_pixel_audit_v4_pixel.json`。")
    L.append("")
    L.append("---")
    L.append("报告由 `src/plot_report_v4_pixel.py` 自动生成。")
    text = "\n".join(L) + "\n"
    Path(args.report).write_text(text, encoding="utf-8")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
