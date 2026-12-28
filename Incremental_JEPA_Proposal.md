# Incremental JEPA：局部因果路由与双向时序锚定的世界模型

> 说明：本文件由执行代理根据用户口述的课题要求整理重建，作为项目内部技术方案与实验契约使用。原始提案文件此前不存在，因此本文不声称是原文逐字副本。

## 1. 研究问题

面向视频/物理操作序列的世界模型需要在**局部状态被修改**后快速推演未来，并回答“这次修改会传播到哪些对象、哪些时刻”。全序列重算既昂贵，又把大量与修改无关的上下文重复计算；普通单向自回归模型只能利用前缀，缺少修改点之后的未来锚点。本文提出 **Incremental JEPA（Inc-JEPA）**：

1. **LLM 因果路由头**：以 4-bit QLoRA 微调的 Qwen2.5-3B-Instruct 作为时序推理主干，在潜在 token 上预测局部修改的因果影响域（object-time mask）。
2. **潜在空间双向时序锚定 FIM**：把局部修改区域替换为可学习 mask token，以前缀锚点与后缀未来锚点共同作为上下文，在潜在空间完成 fill-in-the-middle 重建与动力学预测。
3. **缓存复用与局部推演**：锚点只编码一次；发生新的局部修改时，复用锚点编码器的双向上下文与 LLM 的 KV cache，只推演被修改的局部 query token，从而避免全序列重算。

## 2. 核心假设

- H1：对象级掩码与显式 time/role/object embedding 能帮助 LLM 主干把局部扰动路由到正确的对象-时刻区域。
- H2：同时提供前缀与后缀锚点，比只提供前缀更能约束被修改区域的潜在表示和未来动力学。
- H3：在锚点未变化的连续局部编辑中，缓存锚点的编码结果能显著降低单次推演延迟，而不改变模型参数与输出语义。

## 3. 方法

### 3.1 输入表示

- 一个样本包含 `T` 个视频时刻，每个时刻由 ViT-L 的图像 patch 特征在 `4×8` 对象-空间网格上池化得到 `K=32` 个 token；每个 token 维度为 `D_latent=1024`。
- 每个 token 携带：潜在特征 `z[t,k]`、时间索引、角色（前缀/编辑间隙/后缀）、对象归属（背景/推子/物块，由分割掩码得到）。
- 默认冒烟序列长度 `T×K=16×32=512`；正式 5,000 条数据使用 `T=8,K=32`（256 token）以控制训练时间，模型结构与缓存接口不变。所有上下文张量以 FP16 保存。

### 3.2 局部修改与双侧损失

1. 在一个时间窗内选取真实的推子或物块作为编辑种子，在 `1–2` 个连续时刻、种子周围的 `16` 个局部 token 上进行替换/遮蔽，得到 query 集合 `Q`；其余 token 为锚点集合 `A`。
2. 锚点先经过双向轻量 Transformer 编码器，得到上下文 `C_A`；query token 通过一个带 cross-attention 的 query decoder 读取 `C_A`，得到 `C_Q`。query 的输入潜在表示被可学习 mask token 替换，前缀与后缀锚点均保留，构成 FIM。
3. 融合后的 token 嵌入送入 Qwen2.5-3B-Instruct。主干以 4-bit NF4 加载，LoRA 适配器、投影器、锚点编码器、query decoder、路由头与动力学头可训练；计算使用 BF16。
4. **因果掩码 BCE Loss**：路由头输出每个 token 属于因果影响域的概率，以对象归属与接触关系构造的 object-time 代理标签监督：

   `L_mask = BCEWithLogits(router_logits, causal_mask_target)`

5. **潜在动力学 Smooth-L1 Loss**：动力学头从主干隐状态预测被修改 query token 的干净潜在特征：

   `L_dyn = SmoothL1(pred_latent_Q, clean_latent_Q)`

   总损失 `L = L_mask + λ_dyn L_dyn`（默认 `λ_dyn=1`）。这两项即“双边 Loss”。

### 3.3 缓存与增量推理

- 锚点的双向上下文 `C_A`、主干对锚点的 last hidden state、KV cache 与锚点的路由/动力学输出只计算一次并缓存。
- 新的局部修改只对 query token 运行 query decoder 与 LLM 的 query 段，并与缓存中的锚点输出合并。由于训练时采用 `[anchors, queries]` 顺序，query 在因果注意力中可以读取全部锚点；锚点分布不会读取 query，因此缓存语义与全量前向一致。
- 基线 1（Global Rollout）不使用局部裁剪与缓存，全量 token 通过锚点编码器和主干；基线 2（Unidirectional）只保留前缀锚点，不使用后缀未来锚点。Ours 同时使用前后缀锚点并复用缓存。

## 4. 数据与特征

- 数据集：LeRobot **Push-T**（`lerobot/pusht`，本环境可获得版本原始 MP4 约 6.6MB，远低于 10GB 上限）。
- 特征提取器：`timm` 的 **ViT-L/16** ImageNet 预训练权重，输入帧缩放至 224×224；取 patch token 后在 `4×8` 网格上自适应池化。
- 对象掩码：对 Push-T 的 RGB 帧按颜色分割推子（绿）与物块（蓝），并池化到 token 网格；用掩码膨胀与重叠检测接触。
- 因果掩码代理标签：编辑种子所属对象一定受影响；若窗口内该时刻之后发生接触，则另一对象也受影响。未来时刻属于受影响对象的 token 记为正，前缀与背景为负，编辑 query 记为正。该标签是基于物体接触结构的代理监督，不等同于真实物理反事实 ground truth，报告中明确说明。
- 样本构建：从真实轨迹滑动窗口采样 5,000 条局部编辑实例；每条形如“局部修改 query + 前后文锚点 + 因果影响域掩码”。按 episode 分组划分 4,500 训练 / 500 验证，避免同一轨迹窗泄漏。
- 磁盘策略：下载的原始数据解压/读取完成后立即删除（代码内 `shutil.rmtree`，单文件用 `os.remove`），仅保留 FP16 潜在特征。总项目预算 <35GB。

## 5. 训练与评测协议

### 5.1 硬件红线

- 单卡 RTX 3080 Laptop 16GB；本进程峰值显存必须 **<11GB**，并设置 CUDA 进程显存上限保护。
- 4-bit NF4 QLoRA + 双量化，BF16 计算，Batch Size=1，梯度累积。Stage 1 冒烟测试使用梯度检查点；Stage 3 在实测无检查点峰值约 5.6GB、仍远低于 11GB 红线的条件下关闭梯度检查点以换取吞吐，4-bit QLoRA 协议本身不变。
- 64GB RAM，离线潜在张量全量载入内存训练。
- 优化器 `paged_adamw_8bit`，训练 5 个 Epoch；仅保留 `checkpoint-best` 与 `checkpoint-last` 两个 LoRA+Projector 检查点（save_total_limit=2 语义）。

### 5.2 对比模型

| 模型 | 局部因果路由/裁剪 | 后缀未来锚点 | 锚点缓存复用 |
|---|---|---|---|
| Baseline 1: Global Rollout | 否（全序列） | 是（全序列重算） | 否 |
| Baseline 2: Unidirectional | 是 | 否 | 否 |
| Ours: Inc-JEPA | 是 | 是 | 是 |

Ours 报告 warm-cache 单次推演延迟，同时报告 cold-cache 延迟以避免夸大；所有延迟使用真实 GPU 计时、Batch=1、BF16、同一验证集。

### 5.3 指标

- 单次推演平均延迟（ms）与 FPS（`1000/ms`）。
- 推理加速比（Baseline1 latency / Ours latency；另列相对 Baseline2）。
- 因果掩码预测准确率：IoU、F1（阈值 0.5，验证集全 token 累计混淆矩阵）。
- 局部修改后的潜在轨迹误差：编辑 query 区域的 MSE 与 Cosine Similarity；在可用的未来锚点区域另列参考值。
- 训练/验证总损失与两项分量曲线、因果掩码热力图（真实域、预测概率、误差）。

## 6. 预期产物

```
D:\Inc_JEPA_Project
├─ Incremental_JEPA_Proposal.md
├─ src/
│  ├─ model_inc_jepa.py
│  ├─ stage1_smoke_test.py
│  ├─ stage2_extract_latents.py
│  ├─ stage3_train.py
│  └─ stage4_evaluate.py
├─ latent_data/          # FP16 潜在张量 + masks + manifest
├─ checkpoints/          # checkpoint-best / checkpoint-last（仅 2 个）
├─ results/
│  ├─ training_log.csv
│  ├─ loss_curves.png
│  ├─ causal_mask_heatmap.png
│  ├─ evaluation_metrics.{json,csv}
│  └─ EXPERIMENT_REPORT.md
└─ models_cache/         # HF_HOME，Qwen2.5-3B 与 ViT-L 权重
```

## 7. 风险与诚实性约束

- 小规模 Push-T 上的因果掩码标签是结构代理标签；实验结论仅在该代理任务与当前数据划分上成立。
- 3B LLM + 4-bit 的吞吐受笔记本 3080 限制；若 5 Epoch 全量训练不可在合理时间完成，将在报告中如实记录实际完成情况，不能伪造训练或评测数字。
- 特征提取完成后删除原始数据，因此复现需要重新下载；确定性随机种子、metadata 与 manifest 会保存以尽量保证可复现。
