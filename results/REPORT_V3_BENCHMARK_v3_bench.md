# Inc-JEPA V3.0 双栖验证战报：外部 Residual Reuse 基准 + Toonflow 用户锁定

> **学术外部基准对比 + 客观物理因果域 + 交互式局部锁定编辑**
> 报告生成时间：2026-12-29 16:39:07（Asia/Shanghai）
> 所有新文件使用 `_v3_bench` 后缀；V2.0、Phase-1、Phase-2 既有资产只读加载。

## 1. 摘要

- **Seq=1024, K=8 Residual Reuse**：Query Cos **-0.0385**（Naive 0.8192），Future Causal Cos **0.0015**（Naive 0.7914），标准 Future BG MSE **0.00359**；客观强变化区 MSE **0.00324** / Cosine 0.1491，客观低变化背景 MSE **0.00338** / Cosine -0.0944。
- **Seq=2048, K=8 Residual Reuse**：Query Cos **0.0401**（Naive 0.7694），Future Causal Cos **0.0793**（Naive 0.7433），标准 Future BG MSE **0.00333**；客观强变化区 MSE **0.00324** / Cosine 0.1080，客观低变化背景 MSE **0.00341** / Cosine -0.1082。
- **Residual Reuse 复合误差标度 · Seq=1024**：log-log 误差指数 Isolated **0.90**，Collision **0.91**；孤立模式拟合二次参考 `C·K²` 的 R²=0.010，K=8 碰撞实测误差 / 该二次参考 = **0.76×**。
- **Residual Reuse 复合误差标度 · Seq=2048**：log-log 误差指数 Isolated **0.86**，Collision **0.88**；孤立模式拟合二次参考 `C·K²` 的 R²=-0.161，K=8 碰撞实测误差 / 该二次参考 = **0.76×**。
- **关键负结果**：在上面的 Eq.(1) 潜空间适配中，Collision 误差并没有高于 Isolated；两者 K=8 的 objective all-future MSE 比值约 0.98–0.99，且拟合的 log-log 指数约 0.86–0.91、孤立模式 `C·K²` 拟合 R²≈0.01 / −0.16。实测数据**不支持**“碰撞模式相对孤立模式出现更强 O(h²) 失效”的预期；该代理基线在两种模式下都很快整体崩溃（多步固定残差累积主导），因此不能宣称复现了论文的接触特异性失效。
- **Toonflow Lock · Seq=1024, K=8**：warm **838.4 ms**，warm speedup **7.18×**（目标 >6×），锁定背景 MSE **0.00000000** / Cosine **1.000000**，Query Cos 0.8288，Future Causal Cos 0.7920。
- **Toonflow Lock · Seq=2048, K=8**：warm **850.9 ms**，warm speedup **16.23×**（目标 >13×），锁定背景 MSE **0.00000000** / Cosine **1.000000**，Query Cos 0.7628，Future Causal Cos 0.7435。
- 评测峰值显存 **5.109 GiB**；项目占用 **22.615 GiB**。

## 2. 外部基线：Residual Reuse 的零样本潜空间适配

论文 Balestriero, LeCun & Varaku, *Counterfactual World Models: JEPAs That Reason About “What If”* (arXiv:2611.24778) 的 Eq.(1) 为：
```
z_hat_{t+1}(a') = z_{t+1}^{obs} + mu(z_t,a') - mu(z_t,a_fact)
```
- 论文指出：当动作与隐藏扰动为可加/分离通道、系统短时平滑时，残差复用误差是 `O(h^2)`；接触不连续、坐标折叠、扰动作用于动作幅值时会失效。
- **本数据集的适配**：锁定测试数据是纯 latent 多步级联，没有论文使用的连续动作接口/独立 factual 动作预测器。本实验用冻结 V2 全量模型在当前指令下的预测相对输入的差值作为 `Delta mu`，并把 `mu_fact` 取为无动作恒等预测；从第一步真实分支观测得到一次残差 `R_obs = z_1^true - mu(z_0,a_1)`，后续多步不再获取新观测，固定复用 `R_obs`：`z_hat_K = z_hat_{K-1} + Delta mu_K + R_obs`（模型输入归一化）。
- 因此 K=1 时因观测残差定义而精确等于第一步真值（这是 Observed-Outcome 方法的性质）；从 K=2 起才是真正的零样本外推。该代理基线使用了第一步真实分支观测，但后续不再使用任何真值；它是 Eq.(1) 在潜空间级联上的可执行代理，而非论文连续控制设置的逐字复现。
- Isolated / Collision 分组按当前步 `instruction` 定义（`instruction=0` 为平滑非接触，`instruction=1` 为强不连续接触）。

### 2.1 Residual Reuse 分模式退化曲线（Objective All-Future MSE）

| Seq | K | Isolated MSE | Collision MSE | Collision / Isolated |
|---:|---:|---:|---:|---:|
| 1024 | 2 | 0.001036 | 0.000909 | 0.88× |
| 1024 | 4 | 0.002420 | 0.002189 | 0.90× |
| 1024 | 6 | 0.003051 | 0.002905 | 0.95× |
| 1024 | 8 | 0.003302 | 0.003249 | 0.98× |
| 2048 | 2 | 0.001018 | 0.000907 | 0.89× |
| 2048 | 4 | 0.002324 | 0.002176 | 0.94× |
| 2048 | 6 | 0.002913 | 0.002801 | 0.96× |
| 2048 | 8 | 0.003135 | 0.003103 | 0.99× |

> 图中黑点线为从 Isolated 曲线拟合的 `C·K²` 参考；上右面板给出实测 log-log 指数与理论斜率 2 的对比。**本实验未观察到 Collision 指数大于 Isolated，也未观察到二次标度成立**；Residual Reuse 的误差在 Isolated/Collision 两侧几乎同样快地饱和到约 0.003 量级。

## 3. 客观物理因果域（无 propagation halo）

- 对每个样本、每个 K，取无编辑分支 `z_0` 与累计分支 `z_K` 的**逐 token 归一化潜空间平方 L2 偏移能量** `E_i = ||normalize(z_K_i)-normalize(z_0_i)||_2^2`。不使用任何 V2 Halo、接触标签或对象时间掩码。
- 仅统计第一次编辑之后的 future tokens。强变化区域 = 每个 Seq/K 的真实能量**前 10%**；低变化/静态背景区域 = **后 10%**。阈值完全由该方法无关的真值 latent 能量分布确定，并写入 `stage_eval_benchmark_v3_bench_objective_thresholds_v3_bench.json`。
- 强变化区域报告预测与真实 `z_K` 的 Cosine/MSE；静态背景区域报告预测与无编辑 `z_0` 的 Cosine/MSE（衡量零漂移）。
- 能量是编码器空间中的客观偏移，但注意 ViT 全局注意力会让非物理背景也产生小的全局 latent 变化，因此“静态背景”在本报告中严格指真实能量最低的 10% 尾部，而非像素级绝对不动区域。

### 3.1 真值阈值（K=8）

| Seq | energy_lo (10%) | energy_hi (90%) | mean energy |
|---:|---:|---:|---:|
| 1024 | 0.084633 | 0.510966 | 0.280931 |
| 2048 | 0.179680 | 0.644214 | 0.396228 |

### 3.2 K=8 客观区域保真度（全部六种方法）

| Seq | 方法 | 强变化 Cos ↑ | 强变化 MSE ↓ | 静态背景 Cos ↑ | 静态背景 MSE ↓ |
|---:|---|---:|---:|---:|---:|
| 1024 | Global Recompute Oracle | 0.6516 | 0.000683 | 0.9458 | 0.000106 |
| 1024 | Naive V2.0 KV Reuse | 0.6913 | 0.000605 | 0.9931 | 0.000013 |
| 1024 | Residual Reuse (Balestriero et al.) | 0.1491 | 0.003245 | -0.0944 | 0.003376 |
| 1024 | V3.0 Phase-1 | 0.6957 | 0.000594 | 0.9959 | 0.000008 |
| 1024 | V3.0 Phase-2 (Event-Triggered) | 0.6962 | 0.000595 | 0.9897 | 0.000020 |
| 1024 | Toonflow User-Guided Lock | 0.6958 | 0.000596 | 0.9966 | 0.000007 |
| 2048 | Global Recompute Oracle | 0.6416 | 0.000703 | 0.9797 | 0.000040 |
| 2048 | Naive V2.0 KV Reuse | 0.6443 | 0.000691 | 0.9941 | 0.000011 |
| 2048 | Residual Reuse (Balestriero et al.) | 0.1080 | 0.003241 | -0.1082 | 0.003413 |
| 2048 | V3.0 Phase-1 | 0.6415 | 0.000698 | 0.9962 | 0.000007 |
| 2048 | V3.0 Phase-2 (Event-Triggered) | 0.6400 | 0.000702 | 0.9888 | 0.000022 |
| 2048 | Toonflow User-Guided Lock | 0.6388 | 0.000705 | 0.9959 | 0.000008 |

### 3.3 复合误差增长斜率（log-log power-law 指数）

| Seq | 方法 | 强变化 MSE 斜率 | 静态背景 MSE 斜率 |
|---:|---|---:|---:|
| 1024 | Global Recompute Oracle | 0.050 | 1.385 |
| 1024 | Naive V2.0 KV Reuse | -0.017 | 0.365 |
| 1024 | Residual Reuse (Balestriero et al.) | 14.343 | 1.533 |
| 1024 | V3.0 Phase-1 | -0.025 | 0.291 |
| 1024 | V3.0 Phase-2 (Event-Triggered) | -0.027 | 0.363 |
| 1024 | Toonflow User-Guided Lock | -0.038 | 0.652 |
| 2048 | Global Recompute Oracle | 0.079 | 0.810 |
| 2048 | Naive V2.0 KV Reuse | 0.069 | 0.211 |
| 2048 | Residual Reuse (Balestriero et al.) | 14.316 | 1.471 |
| 2048 | V3.0 Phase-1 | 0.063 | 0.296 |
| 2048 | V3.0 Phase-2 (Event-Triggered) | 0.062 | 0.369 |
| 2048 | Toonflow User-Guided Lock | 0.053 | 1.202 |

## 4. 主标准指标（锁定测试集，K=8）

| Seq | 方法 | Query Cos | Future Causal Cos | Future BG MSE | Warm ms | Speedup(warm) |
|---:|---|---:|---:|---:|---:|---:|
| 1024 | Global Recompute Oracle | 0.7269 | 0.7133 | 0.00049 | 6018.2 | 1.00× |
| 1024 | Naive V2.0 KV Reuse | 0.8192 | 0.7914 | 0.00031 | 933.1 | 6.45× |
| 1024 | Residual Reuse (Balestriero et al.) | -0.0385 | 0.0015 | 0.00359 | 6064.6 | 0.99× |
| 1024 | V3.0 Phase-1 | 0.8256 | 0.7925 | 0.00031 | 1125.2 | 5.35× |
| 1024 | V3.0 Phase-2 (Event-Triggered) | 0.8280 | 0.7920 | 0.00031 | 943.9 | 6.38× |
| 1024 | Toonflow User-Guided Lock | 0.8288 | 0.7920 | 0.00030 | 838.4 | 7.18× |
| 2048 | Global Recompute Oracle | 0.6747 | 0.7030 | 0.00054 | 13811.6 | 1.00× |
| 2048 | Naive V2.0 KV Reuse | 0.7694 | 0.7433 | 0.00041 | 918.1 | 15.04× |
| 2048 | Residual Reuse (Balestriero et al.) | 0.0401 | 0.0793 | 0.00333 | 13719.3 | 1.01× |
| 2048 | V3.0 Phase-1 | 0.7739 | 0.7450 | 0.00041 | 1473.9 | 9.37× |
| 2048 | V3.0 Phase-2 (Event-Triggered) | 0.7626 | 0.7441 | 0.00041 | 946.5 | 14.59× |
| 2048 | Toonflow User-Guided Lock | 0.7628 | 0.7435 | 0.00041 | 850.9 | 16.23× |

## 5. Toonflow 用户框选局部锁定（User-Guided Spatial Lock）

- 实现：每个交互步用户在当前 query 的 4×8 网格中选择 12-cell 局部区域；对 K 步取**累计空间 union**作为允许变化区域。自动事件触发刷新仍采用 `g>0.65 ∧ r>0.008`、单步预算 `3.125%`，但刷新候选若落在用户区域之外则丢弃；所有从未被用户选择的 tokens 在每一步都被强制写回无编辑基线 `z_0`。
- 这模拟 Toonflow 的“用户局部重绘/框选保护”，逐轮保证区域外像素/ latent 零漂移；完整 K=1..8 的累计延迟与锁定 MSE 见下表。

### Seq=1024

| K | Warm ms | Speedup(warm) | 锁定背景 MSE | 锁定背景 Cos | Query Cos | Future Causal Cos |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 114.0 | 6.63× | 0.00000000 | 1.000000 | 0.9246 | 0.7768 |
| 2 | 223.0 | 6.76× | 0.00000000 | 1.000000 | 0.8703 | 0.7807 |
| 4 | 429.0 | 7.03× | 0.00000000 | 1.000000 | 0.8403 | 0.7805 |
| 8 | 838.4 | 7.18× | 0.00000000 | 1.000000 | 0.8288 | 0.7920 |

- K=8 目标：**Seq=1024 >6×**；实测 **7.18×**，达标。

### Seq=2048

| K | Warm ms | Speedup(warm) | 锁定背景 MSE | 锁定背景 Cos | Query Cos | Future Causal Cos |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100.7 | 17.27× | 0.00000000 | 1.000000 | 0.9169 | 0.7723 |
| 2 | 215.2 | 16.09× | 0.00000000 | 1.000000 | 0.8369 | 0.7694 |
| 4 | 431.4 | 16.03× | 0.00000000 | 1.000000 | 0.7733 | 0.7526 |
| 8 | 850.9 | 16.23× | 0.00000000 | 1.000000 | 0.7628 | 0.7435 |

- K=8 目标：**Seq=2048 >13×**；实测 **16.23×**，达标。

## 6. 复现、资源与保护审计

- 评测总时间：22.01 分钟；评测峰值显存 **5.109 GiB**。
- 项目占用 **22.615 GiB**；D 盘剩余 **142.3 GiB**；本任务没有新增 latent 数据集/原始帧。
- 保护审计：**261** 个 V2/Phase-1/Phase-2 既有文件的 SHA-256 校验状态 **ok**；checkpoints={'checkpoints': ['checkpoint-best', 'checkpoint-last'], 'checkpoints_v3': ['checkpoint-best_v3', 'checkpoint-last_v3'], 'checkpoints_v3_p2': ['checkpoint-best_v3_p2', 'checkpoint-last_v3_p2']}；`github_release` 工作区干净状态=''。

## 7. 局限与诚实解释

- Residual Reuse 是论文 Eq.(1) 的潜空间可执行代理：没有真实动作条件 factual 预测器，使用 V2 当前指令预测差值 + 固定首步观测残差；K=1 因定义完美，K≥2 才体现多步外推。不能将此结果等同于论文连续控制实验的复现。
- O(h²) 曲线以 Isolated 拟合的 `C·K²` 作为参考，log-log 误差指数基于 K=2..8 的实测 MSE；这是对该缩放律的实证检验，不是论文定理常数/假设的严格验证。
- **负结果披露**：本任务实测中 Residual Reuse 的碰撞误差并不比孤立误差更大，二次标度也不成立（指数约 0.9，`C·K²` 拟合 R² 接近 0 或为负）。因此本次结果只能说明该零样本代理多步推演整体失败，不能作为 Balestriero et al. 理论在接触不连续处失效的证实；若要严格检验接触特异性，需要论文的连续动作接口/成对 factual 动作数据另做复现。
- 客观区域采用真实潜空间能量前/后 10% 的统计尾部，不含 Halo；ViT-L/16 全局注意力使“静态背景”仍是相对最低偏移尾部，而非像素级零变化。
- Toonflow 用户掩码以每步 query 的局部网格 cell 的累计空间 union 模拟；实际产品中的用户自由绘制 mask 可能不同，本结果用于验证机制和零漂移保证。
- 本任务按用户指定将自动刷新阈值设回 `g>0.65`、`r>0.008`、预算 `3.125%`；这不等于 Phase-2 报告中最终校准后的 0.95 推理阈值，因此与其绝对指标不可直接混用。
- 测试集仍是 Phase-1 的锁定集，历史 Phase-1 阈值曾在该集前 8/4 个状态选过；Phase-2/本次 Benchmark 未读取它调参，但不能称为全新盲测。

## 8. 产物

- 报告：`results/REPORT_V3_BENCHMARK_v3_bench.md`；图：`results/fig_benchmark_contact_drift_v3_bench.png`。
- 评测：`results/stage_eval_benchmark_v3_bench.json`、`results/stage_eval_benchmark_v3_bench_metrics.csv`、`results/stage_eval_benchmark_v3_bench_samples.csv`、`results/stage_eval_benchmark_v3_bench_objective_thresholds_v3_bench.json`。
- 脚本：`src/baseline_residual_reuse_v3_bench.py`、`src/objective_physical_causal_v3_bench.py`、`src/toonflow_interactive_lock_v3_bench.py`、`src/eval_benchmark_v3_bench.py`、`src/plot_report_v3_bench.py`、`src/verify_protected_assets_v3_bench.py`。
- 审计：`results/protected_before_benchmark_v3_bench.json`、`results/protected_after_benchmark_audit_v3_bench.json`。

---
报告由 `src/plot_report_v3_bench.py` 从实测 JSON 自动生成。
