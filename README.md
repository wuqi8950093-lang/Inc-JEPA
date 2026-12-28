# Inc-JEPA

**Incremental Counterfactual World Modeling with LLM-Guided Causal Routing and Bidirectional Latent Anchoring**

![status](https://img.shields.io/badge/status-V2.0%20complete-brightgreen)
![paper](https://img.shields.io/badge/arXiv-coming%20soon-lightgrey)
![python](https://img.shields.io/badge/Python-3.13-blue)
![gpu](https://img.shields.io/badge/GPU-RTX%203080%20Laptop%2016GB-76b900)
![license](https://img.shields.io/badge/license-MIT-green)

📄 [Read the Paper (PDF)](results/paper_inc_jepa.pdf) | 📊 [Full Experiment Report](results/EXPERIMENT_REPORT_V2.md)

> This is the bilingual project README for the public release by **Qi Wu** (Independent Researcher, 784859276@qq.com). The manuscript is currently configured for arXiv with its real-name author block (`\arxivversiontrue`); set `\arxivversionfalse` for double-blind review. Add the arXiv identifier when it is assigned.

---

## English

### Overview

**Inc-JEPA** is an incremental, editable latent world model. Instead of rerolling a whole video after a local change, it predicts *which object-time tokens are causally affected* and decodes only a small query suffix while reusing a cached anchor prefix. The current release is the V2.0 counterfactual study: a 6,000-sample physics-grounded Push-T dataset, a Qwen2.5-3B causal router, bidirectional Latent-FIM anchoring, gated residual dynamics, full-domain supervision, zero-drift regularization, and multi-length evaluation at Seq=256/512/1024.

The manuscript is prepared for arXiv and conference submission. The compiled PDF uses the real-name arXiv author block, while the LaTeX source retains an anonymity switch for double-blind review. See the compiled [`results/paper_inc_jepa.pdf`](results/paper_inc_jepa.pdf), its LaTeX source [`results/paper_inc_jepa.tex`](results/paper_inc_jepa.tex), [`results/references.bib`](results/references.bib), and [`results/EXPERIMENT_REPORT_V2.md`](results/EXPERIMENT_REPORT_V2.md).

**Author:** Qi Wu, Independent Researcher — 784859276@qq.com

### Headline results

All numbers below are from 900 held-out counterfactual samples (300 per sequence length), batch size 1, BF16, one RTX 3080 Laptop 16GB GPU. Latency is CUDA-event mean. **Warm-cache latency assumes anchors are already encoded; cold-cache latency includes the one-time anchor prefill.**

| Seq | Global Rollout | Ours warm-cache | Speedup | Mask IoU / F1 | Query Cos | Future causal Cos | Future BG MSE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 179.19 ms | 105.99 ms | 1.69× | 0.8194 / 0.9007 | 0.9426 | 0.8351 | 0.00019 |
| 512 | 331.93 ms | 105.91 ms | 3.13× | 0.7360 / 0.8479 | 0.9331 | 0.8160 | 0.00023 |
| 1024 | 706.42 ms | **106.19 ms** | **6.65×** | 0.6294 / 0.7725 | **0.9288** | **0.8067** | 0.00024 |

At Seq=1024, removing the causal-router gate increases future non-causal background drift MSE from 0.00024 to 0.03861 (about **160×** using the rounded numbers; 163.5× with unrounded values) while leaving query latency almost unchanged (106.19 ms vs. 106.31 ms). A full-future/no-cache ablation runs in 706.71 ms. These results support two separate claims: the causal gate is essential for background fidelity, and anchor-cache reuse is essential for latency.

Training: 5,100 samples, 2 epochs, 2,550 optimizer steps, 110.53 min, best validation loss 0.225519. Peak training memory is 8.953 GiB reserved / 8.345 GiB allocated; evaluation peak is 3.191 GiB reserved. Only `checkpoint-best` and `checkpoint-last` are retained.

### What is new in V2.0

- **Counterfactual Forking dataset.** For each initial Push-T state, a no-edit baseline, an isolated perturbation, and a collision branch are simulated from a shared prefix. The model receives the **no-edit baseline** as anchors and the branch as the training target, so future anchors do not leak the branch outcome. The dataset contains 3,000 pairs / 6,000 samples: 5,100 train and 900 val, split pair-disjoint.
- **Non-trivial causal domains.** Overall positive rate: isolated 5.97%, collision 32.37%; per length: (7.36%, 34.37%) at Seq=256, (5.21%, 31.56%) at Seq=512, (4.06%, 29.24%) at Seq=1024. Collision labels start at the simulator's first contact frame and include a one-cell spatial propagation halo around the struck block. This halo is a structural prior, explicitly documented as such.
- **Gated residual dynamics.** `pred_z = baseline_z + sigmoid(pred_mask) * latent_predictor(hidden)`. Smooth-L1 is applied to every causal token, while zero-drift regularization locks non-causal tokens to the baseline.
- **Bidirectional Latent-FIM + immutable KV cache.** A bidirectional anchor encoder sees prefix and suffix anchors; a query decoder cross-attends to that context. Anchors are prefetched once and reused through an immutable cache snapshot. A fresh cache view is constructed per warm query, because the underlying transformers cache object can append entries in place.
- **Multi-length evaluation and ablation.** Seq=256/512/1024 comparison against Global Rollout and Unidirectional, per-branch diagnostics, and two no-router ablations (`full-future` and `gate-off warm-cache`).

![Counterfactual forking example](results/counterfactual_pair_preview_v2.png)

*A counterfactual pair: top row isolated, bottom row collision. The prefix is shared; the collision branch pushes the block.*

### Repository layout

```text
.
├── Incremental_JEPA_Proposal.md
├── README.md
├── src/
│   ├── model_inc_jepa.py
│   ├── stage1_smoke_test.py
│   ├── stage2_extract_latents.py
│   ├── stage3_train.py
│   └── stage4_evaluate.py
├── latent_data/          # V2 manifest, splits, FP16 orig/target latents, masks
├── checkpoints/          # checkpoint-best / checkpoint-last only
├── models_cache/         # Qwen2.5-3B-Instruct, ViT-L/16
└── results/
    ├── EXPERIMENT_REPORT_V2.md
    ├── evaluation_metrics_v2.csv
    ├── paper_inc_jepa.tex
    ├── paper_inc_jepa.pdf
    ├── references.bib
    ├── loss_curves_v2.png
    ├── latency_scaling_v2.png
    ├── mask_metrics_v2.png
    ├── ablation_v2.png
    ├── causal_mask_heatmap_v2.png
    └── counterfactual_pair_preview_v2.png
```

### Installation

Tested environment: Python 3.13.16, CUDA 12.8, one RTX 3080 Laptop GPU (16GB). The reference environment uses:

```bash
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.20.1 peft==0.21.2 bitsandbytes==0.50.2 accelerate==1.15.0 \
    timm==1.0.31 einops==0.8.2 safetensors==0.8.0 pyarrow==27.0.0 \
    av==19.1.0 matplotlib==3.11.2 gym-pusht==0.1.8
```

Model weights are loaded from `models_cache/`; scripts set `HF_HOME` automatically. The project was developed under a strict local budget: peak process VRAM below 11 GiB, total project disk usage below 35 GiB, and at most two retained LoRA+Projector checkpoints.

### Reproducing V2.0

```bash
cd Inc_JEPA_Project

# 1. Model / cache smoke test (no checkpoint overwrite)
python src/stage1_smoke_test.py --result-prefix stage1_smoke_v2

# 2. Regenerate the 6,000-sample counterfactual dataset (gym-pusht + ViT-L/16)
python src/stage2_extract_latents.py --force

# 3. V2 QLoRA training (2 epochs, batch=1, gradient accumulation=4, paged AdamW 8-bit)
python src/stage3_train.py --epochs 2 --grad-accum 4 --log-every 20

# 4. Multi-length evaluation, ablations, plots, and EXPERIMENT_REPORT_V2.md
python src/stage4_evaluate.py
```

The V1 artifacts (real Push-T latent data/results) are retained for historical comparison; V2 scripts read/write V2 manifests and the current two checkpoints. Stage 2 uses local `gym-pusht` simulation, so no raw video is downloaded.

### Results artifacts

- [`results/EXPERIMENT_REPORT_V2.md`](results/EXPERIMENT_REPORT_V2.md) — complete experiment report with full tables and limitations.
- [`results/evaluation_metrics_v2.csv`](results/evaluation_metrics_v2.csv) — long-form metrics for six model variants at three sequence lengths.
- [`results/latency_scaling_v2.png`](results/latency_scaling_v2.png), [`results/mask_metrics_v2.png`](results/mask_metrics_v2.png), [`results/ablation_v2.png`](results/ablation_v2.png), [`results/causal_mask_heatmap_v2.png`](results/causal_mask_heatmap_v2.png), [`results/loss_curves_v2.png`](results/loss_curves_v2.png).
- [`results/paper_inc_jepa.pdf`](results/paper_inc_jepa.pdf), [`results/paper_inc_jepa.tex`](results/paper_inc_jepa.tex), and [`results/references.bib`](results/references.bib) — compiled manuscript and source.

### Scope and limitations

This release is a controlled study, not a general-purpose robot foundation model.

- Collision labels include a one-cell propagation halo around the struck block after real contact. This is a structural prior chosen for the intended diffusion regime (20%–35%), not a minimal causal set extracted from latent differences. IoU/F1 should be read as agreement with this structured proxy.
- All V2 data come from `gym-pusht` (96×96 frames, Push-T dynamics). Transfer to real robot video and realistic manipulation remains open.
- Latent MSE/Cosine are measured in a normalized latent space, not in pixels or physical units. Predictions are gated residuals from a no-edit baseline.
- The model is trained for only 2 epochs with one seed because of the local 3080 Laptop budget. Validation loss is still decreasing at the end of training.
- Headline latency is warm-cache query-only latency. Cold-cache Inc-JEPA is slower than Global Rollout because it pays for anchor prefill. The cache is valid only while anchors stay unchanged.
- We compare internal rollout variants on the same latent representation, not Sora, Seed-World 1.0, Atlas, or other large pixel-space systems. Those systems are discussed as motivation and related work, not as controlled baselines.

### Citation

```bibtex
@misc{incjepa2026,
  title  = {Inc-JEPA: Incremental Counterfactual World Modeling via
            LLM-Guided Causal Routing and Bidirectional Latent Anchoring},
  author = {Wu, Qi},
  year   = {2026},
  note   = {Preprint}
}
```

The arXiv version is enabled by default in the LaTeX preamble (`\arxivversiontrue`) and lists Qi Wu, Independent Researcher, and 784859276@qq.com. For a double-blind conference submission, set `\arxivversionfalse` so the PDF renders as Anonymous Authors. Add the arXiv identifier when it is assigned. The repository is released under the MIT License.

---

## 中文

### 项目简介

**Inc-JEPA** 是一个可增量编辑的潜在世界模型。面对局部状态修改，它不重算完整视频，而是先预测**哪些对象-时刻 token 会被因果波及**，再只解码长度很小的 query 后缀，并复用已缓存的 anchor 前缀。当前版本为 V2.0 反事实研究：包含 6,000 条基于物理仿真的 Push-T 反事实样本、Qwen2.5-3B 因果路由主干、双向 Latent-FIM 锚定、门控残差动力学、全因果域监督、零漂移正则，以及 Seq=256/512/1024 多长度评测。

论文已按 arXiv 与会议投稿准备：编译后的 PDF 使用实名 arXiv 作者信息，LaTeX 源码保留双盲审稿切换开关。编译后的论文、源码、BibTeX 与完整报告见 [`results/paper_inc_jepa.pdf`](results/paper_inc_jepa.pdf)、[`results/paper_inc_jepa.tex`](results/paper_inc_jepa.tex)、[`results/references.bib`](results/references.bib) 和 [`results/EXPERIMENT_REPORT_V2.md`](results/EXPERIMENT_REPORT_V2.md)。

**作者：** Qi Wu，Independent Researcher — 784859276@qq.com

### 核心结果

以下数值均在 900 条留出反事实验证样本（每个长度 300 条）、Batch=1、BF16、单张 RTX 3080 Laptop 16GB 上测得。延迟为 CUDA Event 平均值。**warm-cache 延迟假设锚点已完成编码；cold-cache 包含一次锚点预填充。**

| Seq | Global Rollout | Ours warm-cache | 加速比 | 掩码 IoU / F1 | Query Cos | Future 因果 Cos | Future 背景 MSE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 179.19 ms | 105.99 ms | 1.69× | 0.8194 / 0.9007 | 0.9426 | 0.8351 | 0.00019 |
| 512 | 331.93 ms | 105.91 ms | 3.13× | 0.7360 / 0.8479 | 0.9331 | 0.8160 | 0.00023 |
| 1024 | 706.42 ms | **106.19 ms** | **6.65×** | 0.6294 / 0.7725 | **0.9288** | **0.8067** | 0.00024 |

Seq=1024 时，去掉因果路由门控会把非波及未来背景的漂移 MSE 从 0.00024 提高到 0.03861（按四舍五入后数值约 **160 倍**；未舍入比值 163.5 倍），而 query 延迟基本不变（106.19 vs. 106.31 ms）；full-future/no-cache 消融延迟为 706.71 ms。这说明两件事相互独立：因果门控保障背景保真度，锚点缓存复用带来加速。

训练：5,100 条训练样本，2 个 Epoch、2,550 个优化步、110.53 分钟，最佳验证 Loss 0.225519。训练峰值显存 8.953 GiB reserved / 8.345 GiB allocated，评测峰值 3.191 GiB reserved。检查点只保留 `checkpoint-best` 与 `checkpoint-last`。

### V2.0 改动

- **反事实分叉数据（Counterfactual Forking）**：同一初始状态、共享前缀生成 no-edit baseline、isolated perturbation、collision 三条分支。训练输入锚点是 **no-edit baseline**，目标是分支未来，因此未来 anchors 不会泄露碰撞结局。共 3,000 对 / 6,000 条样本，5,100 训练 / 900 验证，按 pair 分组划分。
- **非平凡因果域**：整体正例率 isolated 5.97%、collision 32.37%；各长度分别为 Seq=256：7.36% / 34.37%，Seq=512：5.21% / 31.56%，Seq=1024：4.06% / 29.24%。碰撞标签从仿真器首次真实接触帧开始，并在物块未来轨迹上使用一格空间“传播晕”。该 halo 是按目标扩散率构造的结构先验，文中已明确声明。
- **门控残差动力学**：`pred_z = baseline_z + sigmoid(pred_mask) * latent_predictor(hidden)`。Smooth-L1 覆盖所有因果 token，零漂移约束把非因果 token 锁在 baseline。
- **双向 Latent-FIM + 不可变 KV 缓存**：双向 anchor encoder 同时看到前缀和后缀 anchors；query decoder 通过 cross-attention 读取该上下文。锚点只预填充一次，之后通过不可变缓存快照复用。每次 warm query 会构建新的 cache view，因为 transformers 的缓存对象可能原地追加 query 条目。
- **多长度评测与消融**：对比 Global Rollout、Unidirectional 与 Ours，给出 Seq=256/512/1024 的延迟、IoU/F1、Query/Future causal/Future background 的 MSE 与 Cosine；并提供 full-future 与 gate-off warm-cache 两组 no-router 消融。

![反事实分叉示例](results/counterfactual_pair_preview_v2.png)

*反事实分叉示例：上排 isolated，下排 collision；两分支共享前缀，collision 分支推动物块。*

### 目录结构

```text
.
├── Incremental_JEPA_Proposal.md
├── README.md
├── src/
│   ├── model_inc_jepa.py
│   ├── stage1_smoke_test.py
│   ├── stage2_extract_latents.py
│   ├── stage3_train.py
│   └── stage4_evaluate.py
├── latent_data/          # V2 manifest、splits、FP16 orig/target latents、masks
├── checkpoints/          # 仅保留 checkpoint-best / checkpoint-last
├── models_cache/         # Qwen2.5-3B-Instruct、ViT-L/16
└── results/
    ├── EXPERIMENT_REPORT_V2.md
    ├── evaluation_metrics_v2.csv
    ├── paper_inc_jepa.tex
    ├── paper_inc_jepa.pdf
    ├── references.bib
    ├── loss_curves_v2.png
    ├── latency_scaling_v2.png
    ├── mask_metrics_v2.png
    ├── ablation_v2.png
    ├── causal_mask_heatmap_v2.png
    └── counterfactual_pair_preview_v2.png
```

### 环境安装

验证环境：Python 3.13.16、CUDA 12.8、单张 RTX 3080 Laptop GPU（16GB）。参考环境。

```bash
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.20.1 peft==0.21.2 bitsandbytes==0.50.2 accelerate==1.15.0 \
    timm==1.0.31 einops==0.8.2 safetensors==0.8.0 pyarrow==27.0.0 \
    av==19.1.0 matplotlib==3.11.2 gym-pusht==0.1.8
```

模型权重从 `models_cache/` 加载，脚本会自动设置 `HF_HOME`。项目遵循本地资源红线：单进程峰值显存 <11 GiB，项目总占用 <35 GiB，最多保留两个 LoRA+Projector 检查点。

### 复现 V2.0

```bash
cd Inc_JEPA_Project

# 1. 模型 / 缓存冒烟测试（不覆盖已有 checkpoint）
python src/stage1_smoke_test.py --result-prefix stage1_smoke_v2

# 2. 重新生成 6,000 条反事实样本（gym-pusht + ViT-L/16）
python src/stage2_extract_latents.py --force

# 3. V2 QLoRA 训练（2 Epochs、Batch=1、梯度累积 4、paged AdamW 8-bit）
python src/stage3_train.py --epochs 2 --grad-accum 4 --log-every 20

# 4. 多长度评测、消融、绘图与 EXPERIMENT_REPORT_V2.md
python src/stage4_evaluate.py
```

V1 的真实 Push-T 潜在数据与结果保留作历史对照；V2 脚本读取 V2 manifest，并更新当前两个检查点。Stage 2 使用本地 `gym-pusht` 仿真，不下载原始视频。

### 结果产物

- [`results/EXPERIMENT_REPORT_V2.md`](results/EXPERIMENT_REPORT_V2.md)：完整实验报告与限制说明。
- [`results/evaluation_metrics_v2.csv`](results/evaluation_metrics_v2.csv)：三种序列长度 × 六个模型变体的完整指标。
- [`results/latency_scaling_v2.png`](results/latency_scaling_v2.png)、[`results/mask_metrics_v2.png`](results/mask_metrics_v2.png)、[`results/ablation_v2.png`](results/ablation_v2.png)、[`results/causal_mask_heatmap_v2.png`](results/causal_mask_heatmap_v2.png)、[`results/loss_curves_v2.png`](results/loss_curves_v2.png)。
- [`results/paper_inc_jepa.pdf`](results/paper_inc_jepa.pdf)、[`results/paper_inc_jepa.tex`](results/paper_inc_jepa.tex)、[`results/references.bib`](results/references.bib)：编译后的论文、源码与参考文献。

### 适用范围与限制

- collision 标签在真实接触后对物块未来轨迹做一格空间膨胀；这是为达到 20%–35% 扩散率而设计的结构先验，不是从 latent 差异严格反演的最小因果集。
- V2 数据全部来自 `gym-pusht`（96×96、Push-T 动力学），迁移到真实机器人视频与复杂操作仍是开放问题。
- 潜在 MSE/Cosine 在归一化 latent 空间计算，不是像素误差或物理单位。模型预测的是相对 no-edit baseline 的门控残差。
- 受本地 3080 Laptop 预算限制，仅训练 2 个 Epoch、使用单一随机种子；训练结束时验证 Loss 仍在下降。
- headline 延迟是 warm-cache query-only；cold-cache 因锚点预填充而慢于 Global Rollout。只有 anchors 未改变时缓存才有效。
- 只比较同一 latent 表示下的内部 rollout 变体，不与 Sora、Seed-World 1.0、Atlas 等大型像素空间系统做同算力对照；这些系统仅作为动机与相关工作讨论。

### 引用

```bibtex
@misc{incjepa2026,
  title  = {Inc-JEPA: Incremental Counterfactual World Modeling via
            LLM-Guided Causal Routing and Bidirectional Latent Anchoring},
  author = {Wu, Qi},
  year   = {2026},
  note   = {Preprint}
}
```

LaTeX 导言区默认启用 arXiv 实名版本（`\arxivversiontrue`），作者信息为 Qi Wu、Independent Researcher 和 784859276@qq.com。双盲投稿时请改为 `\arxivversionfalse`，PDF 将显示为 Anonymous Authors；获得 arXiv 编号后请补入。仓库采用 MIT License 发布。
