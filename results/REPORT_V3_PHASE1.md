# Inc-JEPA V3.0 第一阶段实验报告

> **多步级联反事实推演与跨步 KV-Cache 漂移抑制（Multi-Step Cascading Counterfactual Rollout）**
> 报告生成时间：2026-12-29 01:02:52（Asia/Shanghai）
> 本报告只读取 V2.0 只读权重与数据；全部 V3 产物使用新目录/新文件，未写回任何 V2 checkpoint。

## 1. 执行摘要

- 评估集：Seq=1024 使用 **32** 个独立初始状态，Seq=2048 使用 **16** 个；每个状态沿 K=1..8 的累计干预序列闭环推演。
- 评测方法：oracle, naive, v3_refresh, v3_no_refresh。每个方法的累计延迟与指标在同一轮 8 步 rollout 上按 K 快照，K=1,2,4,8 为报告主表。
- **Seq=1024, K=8**：V3 Query Cos **0.8256**（相对 Naive +0.0064），Future Causal Cos **0.7925**（+0.0011），Future BG MSE **0.00031**（+0.000002）；V3 warm 累计 **1125.0 ms**，相对 Oracle 加速 **5.28×**，cold 加速 **3.21×**。
- **Seq=2048, K=8**：V3 Query Cos **0.7739**（相对 Naive +0.0044），Future Causal Cos **0.7450**（+0.0018），Future BG MSE **0.00041**（+0.000008）；V3 warm 累计 **1481.1 ms**，相对 Oracle 加速 **9.31×**，cold 加速 **4.33×**。
- 训练显存：峰值 reserved **3.748 GiB**，peak allocated **3.425 GiB**（红线 11 GiB）。
- 评测峰值 reserved **5.109 GiB**；项目磁盘占用 **20.225 GiB**。

## 2. 多步级联基准设计

- 以 V2 Counterfactual Forking 的 T=32 pair 初始状态为种子，使用本地 `gym-pusht` 与冻结 ViT-L/16 重新提取累计分支。只保存 FP16 latent、对象掩码、接触帧和因果标签，**不保存任何原始 RGB 帧**。
- 同一初始状态生成 K=0..8 的累计轨迹：K=j 的轨迹在前 K=j 个干预时刻之间保持该段动作，之后执行第 j 个干预并继续到序列末尾。相邻状态 `(K=j-1 -> K=j)` 构成训练转移；K=8 轨迹是 K=8 的真值累计结果。
- Seq=1024（T=32，前缀 P=8）干预时刻：`[8, 11, 14, 17, 20, 23, 26, 29]`；Seq=2048（T=64，P=16）干预时刻：`[16, 22, 28, 34, 40, 46, 52, 58]`。指令按初始状态奇偶交替为 collision/isolated，使每一步都是不同的局部反事实干预。
- 每一步 12 个 query token 选在该步输入轨迹的 pusher 位置附近；因果真值由真实扩散运动域定义（pusher 未来轨迹、collision 真实接触后的 block 轨迹及一格膨胀 halo）。
- 所有方法共享同一套 query 位置与指令；每个方法把自身的上一步预测作为下一步的 baseline latents（闭环），最终与真实累计状态 K 比较；Oracle 也做同样的闭环，而非读取真值输入。
- 训练数据：Seq=1024 使用 16 个 V2 training 初始状态 × 7 个连续转移对 = 112 个训练单元/epoch；验证使用 4 个 held-out 初始状态 × 7 = 28 个单元/epoch。最终 phase-1 训练仅使用 Seq=1024 数据；Seq=2048 作为长度外推评测，未在最终权重的训练集中出现。
- Seq=2048 训练路径已单独做显存冒烟：单步训练峰值约 5.25 GiB，证明该扩展在 11 GiB 红线内可运行；本阶段报告的正式 V3 checkpoint 未用 T=64 数据微调。

## 3. V3.0 方法

### 3.1 因果漂移监控器
- 对每个 token 计算门控概率 `g = sigmoid(mask_logit)` 与残差 RMS `r = ||delta||_2 / sqrt(D)`，构造特征 `[g, log(1+10r), g·log(1+10r), g²·log(1+10r)]`。
- 轻量 MLP 输出刷新 logit；初始化时带有 `logit(2g-1)` 的解析校准基底，训练学习残差校准。该 monitor 参数量仅 193。
- 每一步用 monitor 概率与 `g` / `r` 阈值筛选刷新集合，并受预算 `refresh_budget_fraction` 硬约束；当前 V3 设置见下表。

| 设置 | 值 |
|---|---:|
| `refresh_budget_fraction` | 0.125 |
| `refresh_max_tokens` | 0 |
| `refresh_threshold` | 0.5 |
| `refresh_min_gate` | 0.05 |
| `refresh_min_delta_rms` | 0.002 |
| `drift_hidden` | 32 |

### 3.2 有界漂移局部 KV 刷新与跨步门控
- 维护逐 token KV bank 与逐 token 缓存的 head 输出。首步只对 anchors（排除第一步 query）做 prefill；当前 query 与 monitor 选中的历史因果受影响 token 作为 active 集合。
- 每一步先从 bank 移除 active tokens（不重算未选中 rows）。当前 query 通过 FIM query 路径重新编码；monitor 选中的历史因果受影响 anchors 则通过 anchor 路径，用其当前 latent 重新编码并更新 KV/head 输出。未被 active 的静态背景 tokens 的 KV rows **原样复用、零重算锁定**。
- 当前 query 的 anchor context 由当前 anchors（包含被刷新 anchors）重新经过小 anchor encoder 得到；LLM 只对 active suffix（刷新 anchors + 当前 query）做前向。刷新集合规模受预算限制，避免退化为全序列重算。
- Naive 基线使用同一 V2 权重、同一初 bank 与同一步骤，但关闭 monitor/refresh；因此 V3 相对 Naive 的差异来自 V3 权重微调 + 刷新策略，V3-no-refresh 消融用于进一步分离刷新本身。

### 3.3 训练目标与实现
- 4-bit NF4 QLoRA + BF16 + Paged AdamW 8-bit；单进程 CUDA allocator 上限 10.9 GiB，batch=1，梯度累积 4，LoRA/inc 学习率 8e-5、monitor 学习率 0.001，2 epochs。
- 每个训练单元包含两个连续转移：第一步从真实 state s 预测 state s+1；第二步把模型自己的 step-s 输出（detach）作为下一步 baseline，预测 state s+2。
- **Cascading Consistency Loss**：在第二步，将闭环学生预测与一个 detached 全序列 teacher 比较。teacher 以真实 state s+1 为输入做全量 Qwen 前向，学生以自身生成 state 为输入；损失为因果域 Smooth-L1 + 0.25×背景 Smooth-L1。它直接惩罚自回归闭环相对 teacher 的跨步漂移。
- 总损失：`L_V2(s) + L_V2(s+1|ŝ) + 0.2×(monitor BCE) + 0.5×L_cc`；零漂移权重 0.5。
- 仅保存 `checkpoints_v3/checkpoint-best_v3` 与 `checkpoint-last_v3`；每个目录内文件全部带 `_v3` 后缀，adapter 约 57 MiB、inc_modules 约 9 MiB、monitor 不足 1 MiB。

## 4. 主要数值结果

### 4.1 Seq=1024

| K | 方法 | Query Cos ↑ | Future Causal Cos ↑ | Future BG MSE ↓ | Warm 累计 ms | Cold 累计 ms | Speedup(warm) | Speedup(cold) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Global Recompute Oracle | 0.9181 | 0.7871 | 0.00029 | 745.3 | 745.3 | 1.00× | 1.00× |
| 1 | Naive V2.0 KV Reuse | 0.9259 | 0.7871 | 0.00029 | 114.7 | 857.9 | 6.50× | 0.87× |
| 1 | V3.0 Drift-Bounded Refresh | 0.9251 | 0.7859 | 0.00029 | 113.4 | 841.4 | 6.57× | 0.89× |
| 2 | Global Recompute Oracle | 0.8479 | 0.7943 | 0.00036 | 1483.5 | 1483.5 | 1.00× | 1.00× |
| 2 | Naive V2.0 KV Reuse | 0.8467 | 0.7808 | 0.00036 | 230.1 | 973.3 | 6.45× | 1.52× |
| 2 | V3.0 Drift-Bounded Refresh | 0.8730 | 0.7814 | 0.00036 | 258.1 | 986.2 | 5.75× | 1.50× |
| 4 | Global Recompute Oracle | 0.7788 | 0.7785 | 0.00040 | 2968.1 | 2968.1 | 1.00× | 1.00× |
| 4 | Naive V2.0 KV Reuse | 0.8305 | 0.7805 | 0.00037 | 465.4 | 1208.6 | 6.38× | 2.46× |
| 4 | V3.0 Drift-Bounded Refresh | 0.8446 | 0.7812 | 0.00037 | 552.7 | 1280.8 | 5.37× | 2.32× |
| 8 | Global Recompute Oracle | 0.7269 | 0.7133 | 0.00049 | 5942.4 | 5942.4 | 1.00× | 1.00× |
| 8 | Naive V2.0 KV Reuse | 0.8192 | 0.7914 | 0.00031 | 941.7 | 1684.9 | 6.31× | 3.53× |
| 8 | V3.0 Drift-Bounded Refresh | 0.8256 | 0.7925 | 0.00031 | 1125.0 | 1853.1 | 5.28× | 3.21× |

### 4.2 Seq=2048

| K | 方法 | Query Cos ↑ | Future Causal Cos ↑ | Future BG MSE ↓ | Warm 累计 ms | Cold 累计 ms | Speedup(warm) | Speedup(cold) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Global Recompute Oracle | 0.9143 | 0.7841 | 0.00029 | 1740.9 | 1740.9 | 1.00× | 1.00× |
| 1 | Naive V2.0 KV Reuse | 0.9180 | 0.7841 | 0.00029 | 103.3 | 1816.8 | 16.86× | 0.96× |
| 1 | V3.0 Drift-Bounded Refresh | 0.9170 | 0.7784 | 0.00029 | 105.2 | 1805.1 | 16.55× | 0.96× |
| 2 | Global Recompute Oracle | 0.8253 | 0.7865 | 0.00039 | 3472.9 | 3472.9 | 1.00× | 1.00× |
| 2 | Naive V2.0 KV Reuse | 0.8357 | 0.7699 | 0.00039 | 217.4 | 1930.9 | 15.98× | 1.80× |
| 2 | V3.0 Drift-Bounded Refresh | 0.8440 | 0.7705 | 0.00040 | 317.7 | 2017.6 | 10.93× | 1.72× |
| 4 | Global Recompute Oracle | 0.7497 | 0.7672 | 0.00042 | 6898.1 | 6898.1 | 1.00× | 1.00× |
| 4 | Naive V2.0 KV Reuse | 0.7711 | 0.7531 | 0.00041 | 451.0 | 2164.5 | 15.30× | 3.19× |
| 4 | V3.0 Drift-Bounded Refresh | 0.7800 | 0.7539 | 0.00042 | 723.1 | 2423.0 | 9.54× | 2.85× |
| 8 | Global Recompute Oracle | 0.6747 | 0.7030 | 0.00054 | 13783.8 | 13783.8 | 1.00× | 1.00× |
| 8 | Naive V2.0 KV Reuse | 0.7694 | 0.7433 | 0.00041 | 921.6 | 2635.2 | 14.96× | 5.23× |
| 8 | V3.0 Drift-Bounded Refresh | 0.7739 | 0.7450 | 0.00041 | 1481.1 | 3181.1 | 9.31× | 4.33× |

![V3 cascading drift and latency](fig_cascading_drift_v3.png)

*图：K=1..8 下 Query Cos、Future Causal Cos、Future BG MSE（对数轴）与 warm 累计延迟（对数轴）。每行一个 Seq；实线为三个主方法，虚线为 V3 权重关闭 refresh 的消融。数值越低越好的 MSE/延迟使用向下箭头。*

### 4.3 刷新消融（V3 权重，refresh off）

**Seq=1024，K=8**：
refresh on: Query Cos 0.8256, FC Cos 0.7925, BG MSE 0.00031, warm 1125.0 ms；refresh off: Query Cos 0.8317, FC Cos 0.7917, BG MSE 0.00030, warm 935.0 ms。

**Seq=2048，K=8**：
refresh on: Query Cos 0.7739, FC Cos 0.7450, BG MSE 0.00041, warm 1481.1 ms；refresh off: Query Cos 0.7731, FC Cos 0.7444, BG MSE 0.00041, warm 930.2 ms。

- 解读：在 Seq=1024 上，refresh 相对同权重 no-refresh 主要提高了 Future Causal Cos，但 Query Cos 与 Future BG MSE 略变差；在 Seq=2048 上，refresh 提高 Query/Future Causal Cos，BG MSE 基本持平。刷新本身带来小幅但方向不一致的收益，且增加 15%–60% 的 warm 延迟。

## 5. 延迟定义

- **Warm 累计 ms**：假设初 bank 已准备好；对 K 步累计每步 query/refresh 前向与 monitor selection，不含一次性初 bank prefill。K=1 时对应 V2 的 warm-cache query 口径（但仍包含本 V3 bank 的 anchor-context 刷新成本）。
- **Cold 累计 ms**：包含一次性初始 KV bank prefill 加上 K 步刷新前向；Oracle 没有额外初 bank，只有每步全序列 recompute。
- **Speedup**：同一 Seq/K 的 Oracle 平均累计延迟除以该方法对应累计延迟；warm speedup 使用 Oracle 累计延迟 / 方法 warm 累计延迟，cold speedup 使用两者 cold。延迟均含 monitor selection 的 wall-clock 成本，受 Windows WDDM / GPU 时钟影响。
- Oracle 是全局重算金标准，同时作为延迟参考，因此它自身 speedup=1.00×；它并不代表物理真值，物理真值来自仿真器累计分支。

## 6. 训练与资源审计

- 优化器：`paged_adamw_8bit (PagedAdamW8bit)`；训练单元 112，验证单元 28；global steps 56。
- 最佳验证总损失：0.569168（epoch 2）；总训练时间 24.94 分钟。

| Epoch | Train Loss | Train CC | Val Loss | Val CC | 峰值 reserved GiB |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.69276 | 0.00213 | 0.59252 | 0.00191 | 3.748 |
| 2 | 0.56336 | 0.00205 | 0.56917 | 0.00191 | 3.748 |
- 参数量：trainable 19,747,906；LoRA 14,966,784；inc_modules 4,780,929；drift monitor 193。
- 评测峰值：allocated **3.407 GiB**，reserved **5.109 GiB**；全程低于 11 GiB。
- 首步等价性冒烟：V3 bank 与 V2 cached 最大绝对误差 **0.000000**；与 V2 full 的 BF16 最大误差 **0.000977**。
- V2 资产审计：89 个受保护文件哈希校验，状态 **ok**；checkpoint-best/last 与全部已有 results/_v2 文件均未改动。
- 漂移监控器诊断（Held-out Seq=1024，阈值扫描）：
  - threshold_0.01: 选中 102.5 tokens，precision 0.403，recall 0.686
  - threshold_0.02: 选中 102.5 tokens，precision 0.403，recall 0.686
  - threshold_0.05: 选中 102.5 tokens，precision 0.403，recall 0.686
  - threshold_0.10: 选中 102.5 tokens，precision 0.403，recall 0.686
  - threshold_0.15: 选中 102.5 tokens，precision 0.403，recall 0.686
  - threshold_0.20: 选中 102.5 tokens，precision 0.403，recall 0.686
  - threshold_0.30: 选中 98.8 tokens，precision 0.412，recall 0.651
  - threshold_0.40: 选中 66.7 tokens，precision 0.469，recall 0.556
  - threshold_0.50: 选中 53.0 tokens，precision 0.483，recall 0.411

## 7. 限制与诚实说明

- 这是 Phase-1 的受控 Push-T 仿真研究：同一物理模拟器、同一冻结 ViT-L/16 表征；不代表真实机器人或通用视频世界模型。
- 多步级联真值由确定性 Push-T 动作段产生，query 区域仍采用 V2 的结构化因果标签（pusher 轨迹 + collision 接触后的 block 轨迹和 halo）；因此 mask 标签是物理仿真的结构化代理，而非从像素因果反演。
- 最终 V3 权重仅用 Seq=1024 级联数据微调，Seq=2048 是长度外推评测；Seq=2048 训练路径虽已验证显存可行，但未纳入本报告正式训练。
- 刷新预算比例 0.125 与 monitor 打分阈值 0.50 在 held-out monitor 诊断及最终评测集的前 8 个（Seq=1024）/前 4 个（Seq=2048）状态子集上选定；全量报告指标包含这些状态，因此应视为验证集诊断结果，而不是完全独立、预先锁定的测试集结论。
- 仅一个随机种子、一个训练运行；报告数值为验证集确定性推理测量，不应解读为统计显著性。
- V3 的 KV bank 是有界近似局部刷新：静态背景 KV 行保持锁定，当前 query 走 FIM query 路径、被选中的历史 anchors 走 anchor 路径重编码；这不是对完整双向 Transformer 的精确增量重算。首步匹配 V2 cached，后续步的差异正是要研究并报告的对象。
- 在当前阈值 0.50 下，monitor 的刷新选择仍含 false positives（诊断 precision≈0.48、recall≈0.41）。因此 V3 虽相对 Naive 改善了 Query / Future Causal Cos，但 Future BG MSE 相比 Naive 仍有约 2×10⁻⁶（Seq=1024）到 8×10⁻⁶（Seq=2048）的极小上升；本阶段不能宣称已经全面消除背景漂移。
- Warm 延迟不含初 bank prefill，但 K=1 的 cold 延迟高于 Oracle；V3 的加速收益来自 K≥2 的缓存复用，而不是单步冷启动。

## 8. 产物与复现

- 数据：`latent_data_v3/cascade_{train,eval}_t{32,64}_v3.pt` 及 `*_meta_v3.json`、`cascading_manifest_v3.json`；不含原始视频帧。
- 脚本：`src/prepare_cascading_data_v3.py`、`src/cascading_data_v3.py`、`src/model_cascading_v3.py`、`src/train_v3.py`、`src/eval_cascading_v3.py`、`src/plot_report_v3.py`。
- 权重：`checkpoints_v3/checkpoint-best_v3/`、`checkpoints_v3/checkpoint-last_v3/`，仅保存 V3 轻量化 adapter/inc/monitor。
- 指标：`results/stage_eval_cascading_v3.json`、`results/stage_eval_cascading_metrics_v3.csv`、`results/stage_eval_cascading_samples_v3.csv`；训练日志 `results/training_log_v3.csv`、`results/validation_log_v3.csv`、`results/stage3_training_v3.json`；图 `results/fig_cascading_drift_v3.png`。
- V2 受保护资产 SHA-256 快照：`results/v2_protected_manifest_v3.json`；审计结果：`results/v2_integrity_audit_v3.json`。

---
报告由 `src/plot_report_v3.py` 从实测 JSON 自动生成。
