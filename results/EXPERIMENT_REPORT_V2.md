# Incremental JEPA V2.0 实验总结报告

> 生成时间：2026-12-28 11:33:04（Asia/Shanghai）
> 本报告的所有数值来自本次自动运行的 V2 JSON/CSV 与真实 CUDA 计时；V1 报告 `EXPERIMENT_REPORT.md` 及其图表保留作历史对照。

## 1. 结论摘要

- **反事实数据**：用官方 `gym-pusht` 物理仿真生成 3,000 个反事实对（每个对含 no-edit baseline、isolated、collision 三条分支），共整理 **6000** 条样本（5100 训练 / 900 验证），覆盖 Seq=256/512/1024。
- **打破掩码捷径**：整体因果正例率 isolated **0.0597**、collision **0.3237**（目标分别约 5%–8% 与 20%–35%）。输入锚点是 **no-edit baseline**，不再包含目标分支的未来结果；模型必须结合分支指令与空间动力学推断碰撞及其扩散。
- **掩码结果**：Ours 的 IoU/F1 在 Seq=256 为 **0.8194 / 0.9007**、Seq=512 为 **0.7360 / 0.8479**、Seq=1024 为 **0.6294 / 0.7725**，均高于 Global Rollout，且不再出现 V1 的 IoU=1.0 天花板。Seq=256 分分支 IoU：isolated Ours 0.7886 vs Global 0.3735；collision Ours 0.8262 vs Global 0.7818。
- **长序列加速**：Seq=1024 下 Ours warm-cache 平均 **106.19 ms**（9.42 FPS），Global Rollout 706.42 ms，加速 **6.65×**（V2 目标 4×–8×）。
- **全因果域动力学**：Seq=1024 下 Ours 在 Future 因果波及区 MSE **0.00037** / Cosine **0.8067**；Query 区 MSE **0.00014** / Cosine **0.9288**；非因果未来背景 Cosine **0.8786**。
- **消融**：Seq=1024 下无因果路由的 gate-off warm-cache 未来背景 MSE 为 **0.03861**，Ours 为 **0.00024**；full-future/no-cache 消融延迟 **706.71 ms**。
- **训练/资源**：V2 训练 2/2 Epoch，最佳验证损失 **0.225519**（Epoch 2），耗时 **110.53 分钟**。V2 训练峰值 reserved **8.953 GiB**，评测峰值 **3.191 GiB**。项目总占用 **18.112 GiB**（<35 GiB）。

## 2. 相对 V1 的三个升级

1. **反事实分叉任务**：同一个初始状态和共享前缀生成两条分支。Isolated 分支把推子移开（不接触物块），因果域只含推子后续轨迹；Collision 分支驱动推子穿过物块，因果域从真实首次接触帧开始扩散到物块后续轨迹。Baseline 分支不施加编辑，作为预测残差基准。
2. **全因果域残差门控动力学**：`pred_z = baseline_z + sigmoid(pred_mask) * latent_predictor(hidden)`。动力学 Smooth-L1 监督所有 `M_causal=1` token（含 12 个编辑 query、未来推子轨迹、碰撞后物块轨迹及其一格传播晕），并在 `M_causal=0` token 上施加零漂移约束，使背景锁定在 baseline。
3. **多长度评测与消融**：在相同 checkpoint 上评测 Seq=256/512/1024，分别报告 Query 区、Future 因果区、Future 背景区的 MSE/Cosine、因果 IoU/F1 与延迟；加入去掉因果路由门控的 full-future 与 gate-off warm-cache 消融。

与 V1 的关键对照（V1 为 Seq=256、旧代理标签、仅 query 监督）：

| 指标 | V1（Seq=256） | V2（Seq=256） |
|---|---:|---:|
| Ours 因果 IoU / F1 | 1.0000 / 1.0000 | 0.8194 / 0.9007 |
| Ours warm 延迟 | 96.62 ms | 105.99 ms |
| Ours 编辑/Query MSE | 0.00021 | 0.00011 |
| 未来受影响区 Cosine（V1 仅参考） | -0.0016 | 0.8351 |

## 3. 数据生成与标签

- 仿真器：`gym_pusht/PushT-v0`（PyMunk 物理、96×96 RGB）；每个初始状态共享前缀帧 0..P−1，分支动作从第 P−1 步开始产生差异，第一个差异帧为 P。生成了 3,000 对（每对含 baseline/isolated/collision 三条轨迹）。
- 特征：timm ViT-L/16（`timm/vit_large_patch16_224.augreg_in21k_ft_in1k`），224×224、4×8 空间池化、每帧 32 token、1024 维 FP16。
- 标签：Query 区（12 个局部 token）恒为正；推子未来轨迹恒为正；只有 Collision 分支在真实首次接触帧之后标记物块未来轨迹，并对物块做 3×3 一格空间膨胀作为“传播晕”。该 halo 是为达到 20%–35% 扩散率而显式定义的结构代理，并非反事实 latent 差异的严格阈值。
- 实际正例率：整体 isolated **0.0597**、collision **0.3237**；目标检查 {'isolated_in_5_8pct': True, 'collision_in_20_35pct': True}。
- 各长度分支率：Seq=256 isolated=0.0736 collision=0.3437；Seq=512 isolated=0.0521 collision=0.3156；Seq=1024 isolated=0.0406 collision=0.2924
- 输入/目标划分：anchors 是 no-edit baseline 的 latents，query 位置使用可学习 mask token，instruction id 0=isolated / 1=collision 同时条件化 anchor encoder 与 LLM。目标 latents 是反事实分支的 latents。因此未来 anchors 不再泄露目标分支结果。

![Counterfactual branch preview](counterfactual_pair_preview_v2.png)

上图为某个 collision 样本的代表帧（上排 isolated，下排 collision）；两分支共享前缀，collision 中推子确实撞击并推动物块。

## 4. 训练

- 优化器 `paged_adamw_8bit (PagedAdamW8bit)`，batch=1，梯度累积 4，lr=0.0002，zero-drift 权重 0.5，GC 模式 `auto`（仅 Seq>512 自动开启）。
- 训练集 5100 条、验证集 900 条；训练正例率 0.1959，pos_weight 4.103；共 2550 个优化步，耗时 110.53 分钟。

| Epoch | Train Total | Train BCE | Train Dyn | Train Zero | Val Total | Val BCE | Val Dyn | Val Zero | 最佳 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 0.47943 | 0.47747 | 0.00177 | 0.00037 | 0.28896 | 0.28763 | 0.00132 | 0.00003 | 是 |
| 2 | 0.19506 | 0.19391 | 0.00114 | 0.00002 | 0.22552 | 0.22425 | 0.00126 | 0.00003 | 是 |

![V2 loss curves](loss_curves_v2.png)

## 5. 多长度对比评测

- 验证集共 900 条（每长度 300 条；本报告实际评测 900 条），Batch=1、BF16、4bit QLoRA 固定 checkpoint。warm-cache 延迟为 2 次 query-only 前向 CUDA Event 计时的中位数。
- Ablation（主）：去掉因果路由门控，`force_gate=1`，所有未来 token 都应用残差，且不做本地 query 裁剪/缓存（full-future, non-incremental）。另一行 gate-off warm-cache 只用于分离“门控保真度”和“缓存延迟”。

### 5.1 Seq=256（T=8）

| 模型 | 延迟 ms | FPS | 加速 vs Global | 因果 IoU | 因果 F1 | 因果 Acc | Query MSE / Cos | Future 因果 MSE / Cos | Future 背景 MSE / Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Global Rollout | 179.19 | 5.58 | 1.00× | 0.7082 | 0.8291 | 0.9269 | 0.00013 / 0.9346 | 0.00032 / 0.8350 | 0.00019 / 0.9004 |
| Baseline 2: Unidirectional | 126.05 | 7.93 | 1.42× | 0.2227 | 0.3642 | 0.8364 | 0.00012 / 0.9371 | 0.00038 / 0.8031 | 0.00020 / 0.8975 |
| Ours: Inc-JEPA (cold cache) | 235.43 | 4.25 | 0.76× | 0.8194 | 0.9007 | 0.9549 | 0.00011 / 0.9426 | 0.00032 / 0.8351 | 0.00019 / 0.9004 |
| Ours: Inc-JEPA (warm cache) | 105.99 | 9.44 | 1.69× | 0.8194 | 0.9007 | 0.9549 | 0.00011 / 0.9426 | 0.00032 / 0.8351 | 0.00019 / 0.9004 |
| Ablation: w/o Causal Router (full future, no cache) | 180.64 | 5.54 | 0.99× | 0.8194 | 0.9007 | 0.9549 | 0.00011 / 0.9426 | 0.00032 / 0.8351 | 0.03174 / 0.4649 |
| Ablation: w/o Causal Router (gate-off warm cache) | 105.57 | 9.47 | 1.70× | 0.8194 | 0.9007 | 0.9549 | 0.00011 / 0.9426 | 0.00032 / 0.8351 | 0.03174 / 0.4649 |

分分支诊断（检验掩码捷径是否被打破）：

| 模型 | Isolated IoU | Isolated F1 | Collision IoU | Collision F1 | Collision Future MSE / Cos |
|---|---:|---:|---:|---:|---:|
| Global Rollout | 0.3735 | 0.5439 | 0.7818 | 0.8775 | 0.00033 / 0.8291 |
| Unidirectional | 0.6345 | 0.7764 | 0.1350 | 0.2379 | 0.00039 / 0.8027 |
| Ours warm | 0.7886 | 0.8818 | 0.8262 | 0.9048 | 0.00033 / 0.8291 |
| Ablation gate-off warm | 0.7886 | 0.8818 | 0.8262 | 0.9048 | 0.00033 / 0.8293 |

### 5.2 Seq=512（T=16）

| 模型 | 延迟 ms | FPS | 加速 vs Global | 因果 IoU | 因果 F1 | 因果 Acc | Query MSE / Cos | Future 因果 MSE / Cos | Future 背景 MSE / Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Global Rollout | 331.93 | 3.01 | 1.00× | 0.6891 | 0.8159 | 0.9255 | 0.00015 / 0.9244 | 0.00036 / 0.8160 | 0.00023 / 0.8812 |
| Baseline 2: Unidirectional | 143.25 | 6.98 | 2.32× | 0.1278 | 0.2267 | 0.8401 | 0.00016 / 0.9194 | 0.00044 / 0.7769 | 0.00024 / 0.8770 |
| Ours: Inc-JEPA (cold cache) | 385.29 | 2.60 | 0.86× | 0.7360 | 0.8479 | 0.9368 | 0.00013 / 0.9331 | 0.00036 / 0.8160 | 0.00023 / 0.8812 |
| Ours: Inc-JEPA (warm cache) | 105.91 | 9.44 | 3.13× | 0.7360 | 0.8479 | 0.9368 | 0.00013 / 0.9331 | 0.00036 / 0.8160 | 0.00023 / 0.8812 |
| Ablation: w/o Causal Router (full future, no cache) | 333.77 | 3.00 | 0.99× | 0.7360 | 0.8479 | 0.9368 | 0.00013 / 0.9331 | 0.00036 / 0.8163 | 0.03901 / 0.4518 |
| Ablation: w/o Causal Router (gate-off warm cache) | 105.83 | 9.45 | 3.14× | 0.7360 | 0.8479 | 0.9368 | 0.00013 / 0.9331 | 0.00036 / 0.8163 | 0.03901 / 0.4518 |

分分支诊断（检验掩码捷径是否被打破）：

| 模型 | Isolated IoU | Isolated F1 | Collision IoU | Collision F1 | Collision Future MSE / Cos |
|---|---:|---:|---:|---:|---:|
| Global Rollout | 0.4815 | 0.6500 | 0.7243 | 0.8401 | 0.00037 / 0.8082 |
| Unidirectional | 0.4479 | 0.6187 | 0.0746 | 0.1388 | 0.00044 / 0.7748 |
| Ours warm | 0.7106 | 0.8308 | 0.7403 | 0.8508 | 0.00037 / 0.8081 |
| Ablation gate-off warm | 0.7106 | 0.8308 | 0.7403 | 0.8508 | 0.00037 / 0.8087 |

### 5.3 Seq=1024（T=32）

| 模型 | 延迟 ms | FPS | 加速 vs Global | 因果 IoU | 因果 F1 | 因果 Acc | Query MSE / Cos | Future 因果 MSE / Cos | Future 背景 MSE / Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Global Rollout | 706.42 | 1.42 | 1.00× | 0.6139 | 0.7607 | 0.9046 | 0.00015 / 0.9212 | 0.00037 / 0.8067 | 0.00024 / 0.8786 |
| Baseline 2: Unidirectional | 198.83 | 5.03 | 3.55× | 0.0699 | 0.1306 | 0.8440 | 0.00018 / 0.9101 | 0.00045 / 0.7713 | 0.00025 / 0.8737 |
| Ours: Inc-JEPA (cold cache) | 767.09 | 1.30 | 0.92× | 0.6294 | 0.7725 | 0.9083 | 0.00014 / 0.9288 | 0.00037 / 0.8067 | 0.00024 / 0.8786 |
| Ours: Inc-JEPA (warm cache) | 106.19 | 9.42 | 6.65× | 0.6294 | 0.7725 | 0.9083 | 0.00014 / 0.9288 | 0.00037 / 0.8067 | 0.00024 / 0.8786 |
| Ablation: w/o Causal Router (full future, no cache) | 706.71 | 1.42 | 1.00× | 0.6294 | 0.7725 | 0.9083 | 0.00014 / 0.9288 | 0.00038 / 0.8075 | 0.03861 / 0.4742 |
| Ablation: w/o Causal Router (gate-off warm cache) | 106.31 | 9.41 | 6.64× | 0.6294 | 0.7725 | 0.9083 | 0.00014 / 0.9288 | 0.00038 / 0.8075 | 0.03861 / 0.4742 |

分分支诊断（检验掩码捷径是否被打破）：

| 模型 | Isolated IoU | Isolated F1 | Collision IoU | Collision F1 | Collision Future MSE / Cos |
|---|---:|---:|---:|---:|---:|
| Global Rollout | 0.4902 | 0.6579 | 0.6313 | 0.7740 | 0.00039 / 0.7989 |
| Unidirectional | 0.2910 | 0.4508 | 0.0397 | 0.0764 | 0.00045 / 0.7690 |
| Ours warm | 0.5926 | 0.7442 | 0.6346 | 0.7764 | 0.00039 / 0.7988 |
| Ablation gate-off warm | 0.5926 | 0.7442 | 0.6346 | 0.7764 | 0.00039 / 0.7999 |

![Latency scaling](latency_scaling_v2.png)

![Mask metrics vs length](mask_metrics_v2.png)

## 6. 消融实验（因果路由门控与全未来更新）

| Seq | 模型 | 延迟 ms | 加速 vs Global | Future 背景 MSE | Future 背景 Cos | Query MSE | Future 因果 MSE |
|---:|---|---:|---:|---:|---:|---:|---:|
| 256 | Ours: Inc-JEPA (warm cache) | 105.99 | 1.69× | 0.00019 | 0.9004 | 0.00011 | 0.00032 |
| 256 | Ablation: w/o Causal Router (gate-off warm cache) | 105.57 | 1.70× | 0.03174 | 0.4649 | 0.00011 | 0.00032 |
| 256 | Ablation: w/o Causal Router (full future, no cache) | 180.64 | 0.99× | 0.03174 | 0.4649 | 0.00011 | 0.00032 |
| 512 | Ours: Inc-JEPA (warm cache) | 105.91 | 3.13× | 0.00023 | 0.8812 | 0.00013 | 0.00036 |
| 512 | Ablation: w/o Causal Router (gate-off warm cache) | 105.83 | 3.14× | 0.03901 | 0.4518 | 0.00013 | 0.00036 |
| 512 | Ablation: w/o Causal Router (full future, no cache) | 333.77 | 0.99× | 0.03901 | 0.4518 | 0.00013 | 0.00036 |
| 1024 | Ours: Inc-JEPA (warm cache) | 106.19 | 6.65× | 0.00024 | 0.8786 | 0.00014 | 0.00037 |
| 1024 | Ablation: w/o Causal Router (gate-off warm cache) | 106.31 | 6.64× | 0.03861 | 0.4742 | 0.00014 | 0.00038 |
| 1024 | Ablation: w/o Causal Router (full future, no cache) | 706.71 | 1.00× | 0.03861 | 0.4742 | 0.00014 | 0.00038 |

![Ablation background fidelity and latency](ablation_v2.png)

## 7. 因果掩码可视化

选取 isolated/collision 在 Seq=256 与 Seq=1024 的验证样本。每行分别为 Ground truth、Ours 预测概率、Baseline 1 Global Rollout 预测概率；虚线标出编辑帧 P。Ours 的隔离任务只在推子路径上激活，碰撞任务在接触后扩散到物块及其传播晕。消融的“去门控”不改变 router logits，其差异体现在背景残差被全量应用；对应背景保真度与延迟对比见第 6 节与 ablation_v2.png。

![V2 causal mask heatmap](causal_mask_heatmap_v2.png)

## 8. 讨论与限制

1. **标签仍是结构代理**：collision 物块的“一格传播晕”是为匹配扩散率而显式设计的结构先验，不是从反事实 latent 差异中严格反演出的最小因果集；因此 IoU/F1 的绝对值不能直接等同于真实物理因果推理精度。
2. **数据来自仿真器**：V2 数据由 `gym-pusht` 生成，其渲染/动力学与 V1 的真实 Push-T 数据存在分布差异；V1 结果不能直接与 V2 作为同分布对照，只能对照方法与指标。
3. **预测的是残差**：模型以 baseline latent 为基底预测分支残差；背景零漂移可能使未被标签覆盖的边界像素差异被忽略。Query/Future 指标在归一化 latent 空间计算，不能直接外推为像素级物理预测精度。
4. **训练预算**：受 3080 Laptop 耗时限制，V2 只训练 2 个 Epoch；验证损失从 Epoch 1 的 0.28896 降到 Epoch 2 的 0.22552，尚未完全收敛，更多 Epoch 可能进一步提升。长序列 Seq=1024 使用梯度检查点、短序列关闭，峰值显存仍 <11 GiB。未做多随机种子显著性检验。
5. **延迟定义**：headline 加速为 warm-cache（锚点已编码）。Ours cold-cache 包含一次性 anchor prefill，会在表中单列；Ablation full 不做缓存。延迟受 Windows WDDM、GPU 时钟和后台进程影响。

## 9. 产物与复现

- `src/model_inc_jepa.py`：V2 指令条件、双向 FIM、因果路由、残差门控 latent_predictor、零漂移损失、缓存与消融前向。
- `src/stage2_extract_latents.py`：gym-pusht 反事实分支生成、ViT-L 特征提取、V2 masks/labels。
- `src/stage3_train.py`：混合长度 QLoRA 训练、逐样本 GC 切换、`paged_adamw_8bit`。
- `src/stage4_evaluate.py`：多长度评测、消融、V2 图表与报告。
- `latent_data/`：V2 `manifest_v2.json`、`splits_v2.json`、`orig_t*_fp16.pt`、`target_t*_fp16.pt`、`masks_t*.pt`、`pairs_v2.jsonl`、`samples_v2.jsonl`。
- `results/evaluation_metrics_v2.csv`、`results/loss_curves_v2.png`、`results/causal_mask_heatmap_v2.png`、`results/latency_scaling_v2.png`、`results/ablation_v2.png`、`results/mask_metrics_v2.png`、`results/counterfactual_pair_preview_v2.png`。
- 旧 V1 报告、CSV 与原始日志保留；`checkpoints/` 仅保留最近的两个 LoRA+Projector 目录（checkpoint-best / checkpoint-last），当前内容为 V2。

---
报告自动生成；原始数值来源：stage4_evaluation_v2.json、stage1_smoke_v2.json、stage2_extraction_v2.json、stage3_training_v2.json。
