# Inc-JEPA V3.0 Phase-2 终极对比实验报告

> **精准事件触发高置信稀疏刷新（Event-Triggered High-Precision Refresh）**
> 报告生成时间：2026-12-29 09:43:33（Asia/Shanghai）
> 仅读取 V2.0 与 Phase-1 只读资产；所有 Phase-2 新文件使用 `_v3_p2` 后缀。

## 1. 执行摘要

- 评估集：Seq=1024 **32** 个状态，Seq=2048 **16** 个状态；所有方法闭环 8 步，同一轮 rollout 内按 K 快照。
- 测试集：沿用 Phase-1 锁定的 V2 validation seeds（Seq=1024 32 态、Seq=2048 16 态）；Phase-2 的训练、开发校准、排序选择均不读取该测试集。
- **Seq=1024, K=8 Phase-2**：Query Cos **0.8280**（Naive 0.8192，+0.0088；Phase-1 0.8256）；Future Causal Cos **0.7920**（Naive 0.7914，+0.0005）；Future BG MSE **0.00031**（Naive 0.00031，-0.000002）；warm **936.2 ms**，warm speedup **6.36×**（目标 >6×），cold speedup **3.54×**。
- **Seq=2048, K=8 Phase-2**：Query Cos **0.7625**（Naive 0.7694，-0.0070；Phase-1 0.7739）；Future Causal Cos **0.7441**（Naive 0.7433，+0.0009）；Future BG MSE **0.00041**（Naive 0.00041，+0.000007）；warm **927.7 ms**，warm speedup **14.88×**（目标 >13×），cold speedup **5.21×**。

### 1.1 K=8 验收目标

| Seq | Query Cos vs Naive | Future Causal Cos vs Naive | BG MSE ≤ Naive | Warm Speedup | 目标 |
|---:|---|---|---|---:|---:|
| 1024 | 改善 (+0.0088) | 改善 (+0.0005) | 通过 (-0.000002) | 6.36× (通过) | >6× |
| 2048 | 未达 (-0.0070) | 改善 (+0.0009) | 未达 (+0.000007) | 14.88× (通过) | >13× |

## 2. 数据隔离与锁定测试集

- Phase-2 训练数据仅来自 V2 **training split** 的 t32 pair 初始状态：Seq=1024 共 64 个状态（V2 train seeds 0..63，448 个连续转移单元），Seq=2048 共 24 个状态（V2 train seeds 64..87，168 个连续转移单元）。
- Phase-2 开发/校准集仅来自同一 V2 training split 的剩余初始状态：Seq=1024 8 态（train seeds 88..95，56 单元），Seq=2048 4 态（train seeds 96..99，28 单元）。未使用任何 V2 validation seed 进行 Phase-2 训练或调参。
- 锁定测试集为 Phase-1 的 V2 validation seeds（Seq=1024 32 态、Seq=2048 16 态），未参与 Phase-2 数据生成、训练、阈值/预算/排序选择或 checkpoint 选择。

| 锁定测试文件 | SHA-256 |
|---|---|
| `latent_data_v3/cascade_eval_t32_v3.pt` | `6d88d438e2ddc85207a98da3e9e550e6c769bae45e1a0bb453482f0c9d06816e` |
| `latent_data_v3/cascade_eval_t64_v3.pt` | `7febff948e821315a308a162fcc8ac6560ea6c9385320f4dd6036380b7b3414c` |

> 诚实披露：该测试集与 Phase-1 相同；Phase-1 报告已披露其刷新阈值 0.50 曾在该测试集的前 8/4 个状态上选定。因此对 V2/Naive 而言该测试集从未用于训练，但对 Phase-1 的历史阈值选择并非“从未参与任何调参”。Phase-2 的阈值、预算和排序完全在独立 dev 上锁定，没有再读取测试集调参。

## 3. Phase-2 方法

- **双重物理门控**：起始设计为 `g = sigmoid(mask) > 0.65` **且** 残差 RMS `r = ||delta||_2/sqrt(D) > 0.008`。但在独立 dev 上用既有 Phase-1 权重校准时，该起始规则的 Precision 仅 **0.580**，未达到 >0.80；保持 `r > 0.008` 与预算 `0.03125` 不变，先用 Phase-1 权重在 dev 上把 gate 阈值收紧到 **0.80**（Precision 0.860，作为训练期设置）。Phase-2 训练后重新在 dev 上复核发现 gate 校准漂移：0.80 的 Seq=2048 Precision 降到 0.739；因此在**不接触锁定测试集**的前提下将最终推理门控进一步收紧为 **`g > 0.95`**，dev Precision 回到 **0.901**（Seq=1024 0.940 / Seq=2048 0.826）。
- **稀疏 Top-K 预算**：`refresh_budget_fraction = 0.03125`，Seq=1024 每步最多 32 tokens，Seq=2048 每步最多 64 tokens；在双门控候选中按 gate 置信度排序后截断。实际校准结果显示候选中位数远低于预算，因此预算约束为硬上限。
- **事件触发**：若当前步无 token 同时通过双门控，刷新集合为空，该步只做当前 query 更新，刷新开销为 0；这对应 isolated 轻扰动场景的自动跳过。
- **替换 Phase-1 监控器**：Phase-2 推理不再使用弱监督 MLP 的刷新概率；`drift_monitor` 在 Phase-2 训练中冻结，仅作为向后兼容的状态随 checkpoint 保存。
- **局部 KV 语义继承 Phase-1**：当前 query 走 FIM query 路径；被选中的历史因果受影响 anchors 走 anchor 路径，用当前 latent 重编码并更新 KV/head 输出；未选中静态背景 KV rows 原样复用、零重算锁定。

| Phase-2 设置 | 值 |
|---|---:|
| `refresh_budget_fraction` | 0.03125 |
| `gate_threshold` | 0.95 |
| `delta_rms_threshold` | 0.008 |
| `rank` | gate_probability |
| `refresh_max_tokens` | 0 |

## 4. 校准集 Precision / Recall（仅 dev，不读锁定测试集）

### 4.1 用既有 Phase-1 权重预扫描（含起始 0.65/0.008 规则）（权重：phase1；仅 Phase-2 dev 集）

- 测试样本：`96` 个 dev 转移；固定规则 `g>0.65 ∧ r>0.008`，预算 `0.03125`（Seq=1024 最多 32 / Seq=2048 最多 64 tokens/step）。

| Top-K 排序 | Precision | Recall | 选中 tokens/step | 零刷新步比例 |
|---|---:|---:|---:|---:|
| `gate_probability` | 0.5798 | 0.0127 | 2.68 | 0.417 |
| `residual_rms` | 0.5798 | 0.0127 | 2.68 | 0.417 |
| `gate_times_rms` | 0.5798 | 0.0127 | 2.68 | 0.417 |
| `gate_squared_times_rms` | 0.5798 | 0.0127 | 2.68 | 0.417 |
| `gate_over_rms` | 0.5798 | 0.0127 | 2.68 | 0.417 |
| `gate_squared_over_rms` | 0.5798 | 0.0127 | 2.68 | 0.417 |

按序列长度拆分（`gate_probability` 排序）：
- T=32：Precision 0.6418，Recall 0.0150，selected/step 2.09，零刷新步比例 0.469
- T=64：Precision 0.5122，Recall 0.0104，selected/step 3.84，零刷新步比例 0.312

- **dev 选定的收紧规则**：`g > 0.80`、`r > 0.008`、预算 `0.03125`、排序 `gate_probability`；Precision **0.8596**（T=32 0.9138，T=64 0.8036），Recall 0.0083，selected/step 1.19，零刷新步比例 0.688。

### 4.2 训练后 Phase-2 权重复核（权重：phase2；仅 Phase-2 dev 集）

- 测试样本：`96` 个 dev 转移；固定规则 `g>0.95 ∧ r>0.008`，预算 `0.03125`（Seq=1024 最多 32 / Seq=2048 最多 64 tokens/step）。

| Top-K 排序 | Precision | Recall | 选中 tokens/step | 零刷新步比例 |
|---|---:|---:|---:|---:|
| `gate_probability` | 0.9009 | 0.0347 | 4.73 | 0.562 |
| `residual_rms` | 0.9009 | 0.0347 | 4.73 | 0.562 |
| `gate_times_rms` | 0.9009 | 0.0347 | 4.73 | 0.562 |
| `gate_squared_times_rms` | 0.9009 | 0.0347 | 4.73 | 0.562 |
| `gate_over_rms` | 0.9009 | 0.0347 | 4.73 | 0.562 |
| `gate_squared_over_rms` | 0.9009 | 0.0347 | 4.73 | 0.562 |

按序列长度拆分（`gate_probability` 排序）：
- T=32：Precision 0.9398，Recall 0.0489，selected/step 4.67，零刷新步比例 0.578
- T=64：Precision 0.8258，Recall 0.0212，selected/step 4.84，零刷新步比例 0.531


## 5. 主要数值结果（锁定测试集）

### 5.1 Seq=1024

| K | 方法 | Query Cos ↑ | Future Causal Cos ↑ | Future BG MSE ↓ | Warm 累计 ms | Cold 累计 ms | Speedup(warm) | Speedup(cold) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Global Recompute Oracle | 0.9181 | 0.7871 | 0.00029 | 746.9 | 746.9 | 1.00× | 1.00× |
| 1 | Naive V2.0 KV Reuse | 0.9259 | 0.7871 | 0.00029 | 113.8 | 869.2 | 6.57× | 0.86× |
| 1 | V3.0 Phase-1 (MLP Refresh) | 0.9251 | 0.7859 | 0.00029 | 116.8 | 860.1 | 6.40× | 0.87× |
| 1 | V3.0 Phase-2 (Event-Triggered Sparse) | 0.9246 | 0.7881 | 0.00029 | 114.7 | 861.1 | 6.51× | 0.87× |
| 2 | Global Recompute Oracle | 0.8479 | 0.7943 | 0.00036 | 1489.9 | 1489.9 | 1.00× | 1.00× |
| 2 | Naive V2.0 KV Reuse | 0.8467 | 0.7808 | 0.00036 | 228.0 | 983.4 | 6.54× | 1.52× |
| 2 | V3.0 Phase-1 (MLP Refresh) | 0.8730 | 0.7814 | 0.00036 | 263.7 | 1007.0 | 5.65× | 1.48× |
| 2 | V3.0 Phase-2 (Event-Triggered Sparse) | 0.8653 | 0.7815 | 0.00037 | 232.5 | 978.9 | 6.41× | 1.52× |
| 4 | Global Recompute Oracle | 0.7788 | 0.7785 | 0.00040 | 2978.8 | 2978.8 | 1.00× | 1.00× |
| 4 | Naive V2.0 KV Reuse | 0.8305 | 0.7805 | 0.00037 | 461.7 | 1217.2 | 6.45× | 2.45× |
| 4 | V3.0 Phase-1 (MLP Refresh) | 0.8446 | 0.7812 | 0.00037 | 564.4 | 1307.8 | 5.28× | 2.28× |
| 4 | V3.0 Phase-2 (Event-Triggered Sparse) | 0.8384 | 0.7811 | 0.00038 | 467.6 | 1214.0 | 6.37× | 2.45× |
| 8 | Global Recompute Oracle | 0.7269 | 0.7133 | 0.00049 | 5951.9 | 5951.9 | 1.00× | 1.00× |
| 8 | Naive V2.0 KV Reuse | 0.8192 | 0.7914 | 0.00031 | 931.0 | 1686.4 | 6.39× | 3.53× |
| 8 | V3.0 Phase-1 (MLP Refresh) | 0.8256 | 0.7925 | 0.00031 | 1134.8 | 1878.2 | 5.24× | 3.17× |
| 8 | V3.0 Phase-2 (Event-Triggered Sparse) | 0.8280 | 0.7920 | 0.00031 | 936.2 | 1682.6 | 6.36× | 3.54× |

### 5.2 Seq=2048

| K | 方法 | Query Cos ↑ | Future Causal Cos ↑ | Future BG MSE ↓ | Warm 累计 ms | Cold 累计 ms | Speedup(warm) | Speedup(cold) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Global Recompute Oracle | 0.9143 | 0.7841 | 0.00029 | 1746.7 | 1746.7 | 1.00× | 1.00× |
| 1 | Naive V2.0 KV Reuse | 0.9180 | 0.7841 | 0.00029 | 102.6 | 1841.4 | 17.03× | 0.95× |
| 1 | V3.0 Phase-1 (MLP Refresh) | 0.9170 | 0.7784 | 0.00029 | 106.0 | 1851.6 | 16.47× | 0.94× |
| 1 | V3.0 Phase-2 (Event-Triggered Sparse) | 0.9169 | 0.7823 | 0.00029 | 102.5 | 1822.5 | 17.04× | 0.96× |
| 2 | Global Recompute Oracle | 0.8253 | 0.7865 | 0.00039 | 3462.4 | 3462.4 | 1.00× | 1.00× |
| 2 | Naive V2.0 KV Reuse | 0.8357 | 0.7699 | 0.00039 | 214.2 | 1953.1 | 16.16× | 1.77× |
| 2 | V3.0 Phase-1 (MLP Refresh) | 0.8440 | 0.7705 | 0.00040 | 316.8 | 2062.4 | 10.93× | 1.68× |
| 2 | V3.0 Phase-2 (Event-Triggered Sparse) | 0.8385 | 0.7703 | 0.00041 | 218.2 | 1938.2 | 15.86× | 1.79× |
| 4 | Global Recompute Oracle | 0.7497 | 0.7672 | 0.00042 | 6920.6 | 6920.6 | 1.00× | 1.00× |
| 4 | Naive V2.0 KV Reuse | 0.7711 | 0.7531 | 0.00041 | 447.0 | 2185.8 | 15.48× | 3.17× |
| 4 | V3.0 Phase-1 (MLP Refresh) | 0.7800 | 0.7539 | 0.00042 | 723.9 | 2469.5 | 9.56× | 2.80× |
| 4 | V3.0 Phase-2 (Event-Triggered Sparse) | 0.7737 | 0.7536 | 0.00043 | 453.1 | 2173.1 | 15.27× | 3.18× |
| 8 | Global Recompute Oracle | 0.6747 | 0.7030 | 0.00054 | 13803.8 | 13803.8 | 1.00× | 1.00× |
| 8 | Naive V2.0 KV Reuse | 0.7694 | 0.7433 | 0.00041 | 917.5 | 2656.3 | 15.05× | 5.20× |
| 8 | V3.0 Phase-1 (MLP Refresh) | 0.7739 | 0.7450 | 0.00041 | 1474.8 | 3220.4 | 9.36× | 4.29× |
| 8 | V3.0 Phase-2 (Event-Triggered Sparse) | 0.7625 | 0.7441 | 0.00041 | 927.7 | 2647.7 | 14.88× | 5.21× |

![V3 Phase-2 cascading drift and latency](fig_cascading_drift_v3_p2.png)

*图：K=1..8，Seq=1024 与 Seq=2048；Query Cos、Future Causal Cos、Future BG MSE（对数轴）和 warm 累计延迟（对数轴）。*

## 6. Phase-2 训练与资源审计

- 初始化：只读 Phase-1 checkpoint `D:\Inc_JEPA_Project\checkpoints_v3\checkpoint-best_v3`；训练仅写 `checkpoints_v3_p2`。
- 数据：Seq=1024 训练单元 448，Seq=2048 训练单元 168；验证 dev 单元 84。
- 训练：2 epochs，batch=1，grad_accum=8，optimizer `paged_adamw_8bit (PagedAdamW8bit)`，LoRA/inc lr=5e-05。
- 最佳 dev loss：0.224819（epoch 2）；训练总时间 68.11 分钟。
- 训练峰值显存：reserved **5.273 GiB** / allocated **4.422 GiB**。
- 评测峰值显存：reserved **5.109 GiB** / allocated **3.407 GiB**。
- 评测结束时项目总占用：**22.613 GiB**；D 盘剩余 **142.3 GiB**。
- 受保护资产审计：检查 **196** 个文件，状态 **ok**；V2 checkpoints=True，Phase-1 checkpoints=True，github_release 工作区 `git status --porcelain`=''。

## 7. 限制与结论边界

- 仍是 Push-T / 冻结 ViT-L/16 的受控仿真研究；不代表真实机器人或通用视频世界模型。
- Phase-2 Phase-1 权重为初始化，Phase-2 的收益同时包含“扩大 64/24 态多尺度级联数据再训练”和“事件触发稀疏刷新”两部分的贡献；本报告主要评估最终系统相对 Naive/Phase-1 的差异，没有单独拆分两者的因果贡献。
- 阈值、预算、Top-K 排序在独立 dev 上选定后固定；锁定测试集未参与 Phase-2 调参。由于测试集与 Phase-1 相同且 Phase-1 曾使用其中子集选阈值，不应将本报告解释为全新盲测。
- 校准 Precision 是在 dev 上用与推理相同的 full-forward logits/残差统计得到的离线选择精确率；真实闭环缓存中部分 cache rows 来自更早步骤，分布可能偏移。
- 双门控依赖预校准的 router 概率与残差尺度。起始 0.65/0.008 规则在 dev 上 Precision 不达标；训练期先用 0.80，Phase-2 权重在 dev 复核后又因校准漂移收紧至最终推理阈值 0.95（保持残差阈值 0.008 与预算 0.03125）。该阈值偏离了最初指定的 0.65，但与指定条件的关系是“更严格子集”，不是放宽；后续若权重继续变化仍需重校准。
- 延迟受 Windows WDDM、GPU 时钟和后台进程影响；warm 不含一次性初始 bank prefill，cold 包含该 prefill；Speedup 以同 Seq/K 的 Oracle 累计均值为分母。

## 8. 产物

- 数据：`latent_data_v3_p2/` 下 `cascade_train_t32_v3_p2.pt`、`cascade_train_t64_v3_p2.pt`、`cascade_dev_t32_v3_p2.pt`、`cascade_dev_t64_v3_p2.pt` 及元数据。
- 脚本：`src/prepare_cascading_data_v3_p2.py`、`src/model_cascading_v3_p2.py`、`src/diagnose_refresh_v3_p2.py`、`src/train_v3_p2.py`、`src/eval_cascading_v3_p2.py`、`src/plot_report_v3_p2.py`、`src/verify_protected_assets_v3_p2.py`。
- 权重：`checkpoints_v3_p2/checkpoint-best_v3_p2/`、`checkpoint-last_v3_p2/`。
- 指标：`results/stage_eval_cascading_v3_p2.json`、`stage_eval_cascading_v3_p2_metrics.csv`、`stage_eval_cascading_v3_p2_samples.csv`；校准：`results/refresh_scan_v3_p2.json`、`results/refresh_scan_phase2_v3_p2.json`；审计：`results/protected_after_phase2_audit_v3_p2.json`。

---
报告由 `src/plot_report_v3_p2.py` 从实测 JSON 自动生成。
