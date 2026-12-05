# FR-SVD · COLING rebuttal 补充实验记录

2026 年 11 月 28–29 日，A40 服务器。本文汇总针对 uXrn、khDv 的 **13 项正式补测**。每项均有最终指标，末次监控记录中 13 项均为 `done`。实验编号在全文固定，重复引用同一次测量时沿用原编号。所有 PPL 均为 WikiText-2（WT2）测试集困惑度，越低越好。[审稿意见原文](COLING审稿意见.md) · [终态监控](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/monitor_all.jsonl)

**引用时请保留实现版本。** 本次 FR 结果来自本地 **FR-SVD v1.6**。投稿稿件以当前层权重对端到端 next-token NLL 的梯度联合拟合两个 Kronecker 因子，第二阶段用特征空间中的岭回归做残差补偿。v1.6 使用块输出误差梯度与激活统计产生对角权重，第二阶段启用 CEALC 残差候选。两者会生成不同的压缩权重。例如，LLaMA-7B、20% 压缩的 WT2 PPL 在投稿表 1 为 **7.02**，在本次配对实验为 **7.9314**。本记录给出的机制、资源和质量结论适用于实际运行的配置。[投稿方法与实验设置](../COLING_final/FR-SVD_COLING.tex) · [投稿表 1](../COLING_final/tables/table1_main.tex) · [实际运行的 v1.6 实现](../../../Projects/FR-SVD/FR_SVD_v1.6.py)

## 审稿意见与证据索引

| 审稿意见 | 对应实验 | 要检验的观点及实测结论 |
|---|---|---|
| khDv W2、C3：缺少 AA-SVD、GFWSVD 的直接比较 | E01–E07 | 同一 LLaMA-7B、同一校准集、逐矩阵同秩。20% 时 AA 的 PPL 最低，FR v1.6 居中，GFWSVD v1 最高。40%、60% 补齐两种基线。 |
| uXrn W2：第二阶段与 AA-SVD 相似 | E01、E02 辅助 | 两套完整方法的同预算对照可说明最终质量；第二阶段各自的贡献需要依据优化目标和更新方式解释。 |
| uXrn W3：所报时间是否要求全模型权重与梯度常驻 GPU | E01 为主，E02–E07 提供资源参照 | 给出本次逐块压缩的实际计时区间和进程显存。原论文耗时的配置仍需回到该次运行日志核实。 |
| uXrn W4：校准域与评测域不同时的泛化 | E01、E08、E09 | 固定 WT2 测试 token，仅将 FR 的校准语料换为 Alpaca，PPL 从 7.9314 升至 17.2014。另有相同 Alpaca token 下的 SAES 对照。 |
| khDv C1：Fisher 是否保留损失更敏感的奇异方向 | E10 | 在相同秩与系数下直接测量丢弃方向的留出集 NLL 敏感度。两个探测层的变化方向相反。 |
| khDv C2：补充其他三个模型的高压缩结果 | E11–E13 | 给出表 2 三个骨干在 60% 压缩下的 FR v1.6 WT2 PPL 和实际参数削减率。 |

uXrn W1（MoE）和 khDv W1（创新性）按计划留给方法与文献说明。QwTt 未纳入本批实验。

## 共用环境与测量协议

- **计算环境。** `server-sirius`，物理 GPU 4、5 均为 NVIDIA A40，标称 48 GB，驱动报告每卡 46,068 MiB；核查时驱动为 570.86.15。每个实验使用一张卡，任务间有同卡并发。执行环境为 `/data/zhangs/anaconda3/envs/compress/bin/python`，正式协议记录 Python 3.9.24、PyTorch 2.1.2+cu121。[正式协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/protocol.json) · [运行日志](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/formal.log) · [GPU 调度记录](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/parallel_schedule.json)
- **数据与随机性。** 默认校准集为本地 `Datasets/wikitext/wikitext-2-raw-v1` 的 train。用相应模型分词器编码以双换行连接的文本，以种子 3 取 256 个长度 2048 的窗口，共 524,288 个输入 token。LLaMA-7B 的 WT2 直接对照读取同一份缓存；更换校准域时复用该缓存的测试部分。各协议保存采样起点与 token 张量 SHA-256。每项为单次正式测量，没有跨种子误差条。
- **质量指标。** 对 WT2 test 连续切分不重叠的 2048-token 完整窗口，每窗预测后续 2047 个 token。评估模型权重 FP16，交叉熵以 FP32 计算，累加后取 `exp(总负对数似然 / 预测 token 数)`。LLaMA-7B 有 166 个窗口、339,802 个预测。其他骨干使用自己的分词器，预测数见 E11–E13；跨模型绝对 PPL 的单位随分词器变化。[数据与评估脚本](../../../Projects/FR-SVD/scripts/compare_llama7b.py)
- **压缩率。** 文中百分比均指目标线性层的参数削减比例 `c`。对形状为 `m × n` 的权重，取 `r = floor((1−c)mn/(m+n))`，用两个因子共 `r(m+n)` 个参数替代原权重。每个解码块处理注意力的 q、k、v、o 和 MLP 的 gate、up、down 七个投影。嵌入、归一化、输出头等计入整模参数；因此整模参数削减比例与名义 `c` 有差别。
- **模型。** 下表为本地基础权重目录名，相对 `/data/zhangs/LLMs/Models/`。Q 头数与 KV 头数区分普通多头注意力和分组查询注意力，模型间按各自投影形状计算秩。

| 模型目录 | 解码块 | 隐藏维 / MLP 中间维 | Q 头 / KV 头 | 实验 |
|---|---:|---:|---:|---|
| llama-7b | 32 | 4096 / 11008 | 32 / 32 | E01–E10 |
| Meta-Llama-3-8B | 32 | 4096 / 14336 | 32 / 8 | E11 |
| Llama-2-7b | 32 | 4096 / 11008 | 32 / 32 | E12 |
| Qwen2.5-7B | 28 | 3584 / 18944 | 28 / 4 | E13 |

## E01–E07 · AA-SVD、GFWSVD 与 FR 的匹配预算对照

**目的（khDv W2、C3）。** 测量三种具体实现对同一 LLaMA-7B 的压缩质量。20% 做三方对照；40%、60% 各自独立运行 AA 和 GFW，观察提高压缩率后两条基线的变化。所有行共用 339,802 个测试预测，校准样本、逐矩阵秩和评估器一致。各方法保留其自身优化步骤，因此训练计算量不同。

| 编号 | 方法 | 压缩率 | WT2 PPL ↓ | 压缩耗时（h） | 进程峰值（MiB） | PyTorch 峰值 allocated / reserved（GiB） | GPU | 原始数据 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| E01 | FR-SVD v1.6 | 20% | 7.9314 | 5.78 | 8,350 | 6.61 / 7.81 | 4 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/formal/fr_v16/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/protocol.json) |
| E02 | AA-SVD | 20% | 6.8894 | 4.27 | 20,926 | 10.57 / 20.08 | 4 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/formal/aa_svd/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/protocol.json) |
| E03 | GFWSVD v1 | 20% | 10.0903 | 11.96 | 11,576 | 6.60 / 10.98 | 4 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/formal/gfwsvd/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/protocol.json) |
| E04 | AA-SVD | 40% | 8.3738 | 6.13 | 20,436 | 10.25 / 19.60 | 5 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/higher_ratios/c40/formal/aa_svd/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/higher_ratios/c40/formal/aa_svd/protocol.json) |
| E05 | GFWSVD v1 | 40% | 50.9577 | 8.33 | 11,858 | 6.60 / 11.22 | 5 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/higher_ratios/c40/formal/gfwsvd/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/higher_ratios/c40/formal/gfwsvd/protocol.json) |
| E06 | AA-SVD | 60% | 13.4045 | 7.94 | 11,814 | 9.93 / 11.18 | 4 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/higher_ratios/c60/formal/aa_svd/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/higher_ratios/c60/formal/aa_svd/protocol.json) |
| E07 | GFWSVD v1 | 60% | 698.1207 | 11.86 | 11,794 | 6.60 / 11.15 | 4 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/higher_ratios/c60/formal/gfwsvd/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/higher_ratios/c60/formal/gfwsvd/protocol.json) |

**方法与适配细节**

- **FR-SVD v1.6（E01，亦用于 E08、E10–E13）。** `fisher_mode=guide`，以教师块与学生块的输出均方误差（MSE）求梯度，结合输入激活与输出梯度统计构造对角权重。每块最多取 32 个 Fisher 样本；权重裁剪到 [0.5, 2]，平滑指数 0.5。使用 `eps=1e−4`、`lambda_phi=lambda_psi=1e−4`、`rho=0.95`、`alpha∈[0.4,0.6]`。启用 `cealc_residual`，两阶段候选按 `r1=floor(0.92r)` 分配主秩，余秩分配给残差。校准打分决定每个投影最终采用基线、Fisher、残差或两者结合等候选，因此不同层可能走不同路径。[v1.6 源码](../../../Projects/FR-SVD/FR_SVD_v1.6.py)
- **AA-SVD（E02、E04、E06）。** 适配 AA 的 Obj2 与逐块精炼（block-wise refinement），关闭 remapping 以匹配逐矩阵秩。使用 BF16 模型，从稠密参考路径的输入以 FP32 累积激活 Gram 矩阵，利用 Cholesky 加权 SVD 初始化低秩因子。随后以已压缩上游的输出作为当前块输入，对齐当前块输出与稠密教师块输出，最小化 MSE。每块 25 个 epoch，AdamW，学习率 1e−4，权重衰减 0.01，有效 batch 32，microbatch 4，梯度范数裁剪 1.0，10% 线性预热后余弦衰减至初始学习率的 0.1 倍。该优化使用同一校准集，已计入压缩耗时。[适配入口](../../../Projects/FR-SVD/scripts/compare_llama7b.py) · [本地 AA-SVD 仓库](../../../Projects/AA-SVD)
- **GFWSVD v1（E03、E05、E07）。** 实验标识为 arXiv:2505.17974v1 对应的本地适配。采用官方双侧 Cholesky 加权分解，结合 LowRankArena 的 CuPy `svds(k=1)` 求解器拟合每个投影的 Kronecker 因子。稠密 BF16 模型计算每序列平均 next-token NLL，逐块回放反向传播，梯度以 FP32 累积，256 条序列组成 32 个有效 batch，每批 8 条，microbatch 2。因子按对角均值归一化，Cholesky 失败时使用收缩正则。稠密前向的块输入暂存于磁盘。40%、60% 的单项协议均记录 `independent_fisher=true`，分别重新估计 Fisher。该版本与 SAES-SVD 所参考版本一致；本批结果只归属此适配，未实测 ICML 版本。[官方仓库本地副本](../../../Projects/GFW-SVD) · [第三方数值求解器](../../../Projects/GFW-SVD_LowRankArena/kronfwsvd/krondecomp_cupy.py) · [高压缩率入口](../../../Projects/FR-SVD/scripts/compare_higher_ratios.py)

**参数量与结果读法。** LLaMA-7B 共压缩 224 个权重矩阵，原始目标权重含 6,476,005,376 个参数。三档压缩率下，每个参与比较的方法均达到对应行的实际参数量。

| 名义削减率 | 注意力各投影秩 | MLP 各投影秩 | 因子参数量 | 压缩后整模参数量 |
|---|---:|---:|---:|---:|
| 20% | 1638 | 2388 | 5,180,129,280 | 5,442,539,520 |
| 40% | 1228 | 1791 | 3,884,572,672 | 4,146,982,912 |
| 60% | 819 | 1194 | 2,590,064,640 | 2,852,474,880 |

20% 的质量排序为 AA、FR v1.6、GFWSVD v1。AA 在本批三档压缩率上均优于对应的 GFW；GFW 在 60% 下达到 698.1207，结论限于这一适配与配置。40%、60% 的 FR 历史结果来自投稿表 1（9.81、19.36），本批 LLaMA-7B 未在这两档重跑 v1.6。uXrn W2 所问的第二阶段机制仍需分析两种方法的优化变量和目标；上述 PPL 汇总了各自完整算法的效果。

**显存与时间（uXrn W3）。** E01 在 GPU 上逐块收集统计与压缩，梯度计算针对当前块，其他块可保存在 CPU。E01 的压缩阶段进程峰值为 **8,350 MiB**。表中时间从压缩函数调用前开始，到同步 CUDA 后结束，排除模型初始加载、保存与最终 PPL 评估。进程显存用 `nvidia-smi` 每秒按 PID 采样，可能漏过短暂峰值；PyTorch 两列是分配器的已分配和已保留峰值。同卡并发会影响墙钟耗时，亦会影响运行时可用的显存。这些数据描述本批实际运行条件；引用原稿运行时间时需单独核对原稿对应日志。[逐进程显存采样示例](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/formal/fr_v16/gpu_process_mib.csv)

## E08–E09 · 用 Alpaca 校准，在 WikiText-2 测试

**目的（uXrn W4）。** 以 E01 为同域参照，检验仅更换校准文本对 FR v1.6 的影响，再以 SAES 做同一跨域条件下的方法对照。模型均为 LLaMA-7B、20% 压缩。Alpaca 数据来自 `Datasets/alpaca-cleaned/alpaca_data_cleaned.json`，每条记录按顺序用换行连接非空 instruction、input、output 字段，样本间以双换行连接。使用相同分词器、种子、窗口长度、数量和 WT2 test 缓存。SAES 的脚本验证了与 E08 的采样起点及校准、测试 token 哈希均一致。

| 编号 | 方法 | 校准 → 测试 | WT2 PPL ↓ | 压缩耗时（h） | GPU | 证据 |
|---|---|---|---:|---:|---:|---|
| E01（复用） | FR-SVD v1.6 | WT2 train → WT2 test | 7.9314 | 5.78 | 4 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/formal/fr_v16/metrics.json) |
| E08 | FR-SVD v1.6 | Alpaca → WT2 test | 17.2014 | 7.01 | 4 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/alpaca_to_wt2/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/alpaca_to_wt2/protocol.json) |
| E09 | SAES-SVD v3 | Alpaca → WT2 test | 15.4982 | 2.24 | 5 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/saes_alpaca_to_wt2/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/saes_alpaca_to_wt2/protocol.json) |

E09 使用本地复现的 SAES-SVD v3，单阶段 CEALC/ACES，沿用 `eps=1e−4`、`rho=0.95`、`alpha∈[0.4,0.6]`、相同总秩和评估流程。E08 相对 E01 的 PPL **增加 9.2700**，说明在这一组域迁移中，FR v1.6 的结果明显依赖校准语料。E08 比 E09 高 **1.7031**。该对照同时改变了激活和梯度统计，无法单独归因于 Fisher 梯度。比较两种方法各自的跨域退化幅度还缺同协议的 SAES「WT2 → WT2」测量；投稿表 1 的 SAES WT2 数值引用自原论文。[同域与跨域差值](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/alpaca_to_wt2/comparison.json) · [SAES 配对运行脚本](../../../Projects/FR-SVD/scripts/saes_alpaca.py)

## E10 · Fisher 引导是否降低被丢弃方向的损失敏感度

**目的（khDv C1）。** 审稿人要求在同秩下直接比较被丢弃奇异方向对损失的敏感度。本实验用独立 WT2 validation 的语言建模 NLL 衡量敏感度，以检验校准得到的方向选择能否反映留出文本的损失变化。

- GPU 4，LLaMA-7B，20% 压缩配置，重放 E01 已部署的上游压缩权重。探测第 8、24 个块（从 0 开始）的 `self_attn.q_proj`。每层对比 activation-only 与 v1.6 Fisher guide 两种第一阶段候选，固定上游输入、总秩 1638、第一阶段秩 1506、由 activation 候选选出的对齐系数 β=0.35625。每个候选共有 2590 个丢弃方向。
- 将丢弃方向映回原权重空间并归一为单位 Frobenius 范数的秩一方向 D。对 16 个独立于训练校准数据的完整 validation 窗口，取稠密模型每序列平均 next-token NLL 对该权重的梯度 G。在每个窗口内对所有丢弃方向计算内积平方 ⟨G,D⟩² 的均值，再对窗口取平均。比值为 guide / activation，低于 1 表示 guide 丢弃的方向按此一阶指标平均更不敏感。

| 块号 | guide 丢弃方向均值 | activation 丢弃方向均值 | 比值 | 变化 | E01 该投影实际选中候选 |
|---|---:|---:|---:|---:|---|
| 8 | 2.179267 × 10⁻¹⁰ | 2.161416 × 10⁻¹⁰ | 1.008259 | +0.826% | fisher |
| 24 | 7.860174 × 10⁻¹¹ | 7.949267 × 10⁻¹¹ | 0.988792 | −1.121% | baseline |

第 24 层结果符合预期，第 8 层方向相反。两个探测点的变化都约为 1%；这些测量不足以证实 Fisher 一贯保留更损失敏感的方向。比值衡量的是两个受控候选的方向差异。末列说明最终模型在第 24 层实际选择了 baseline。原始文件保存 16 个窗口编号及逐窗口得分。[指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/discarded_directions/metrics.json) · [诊断实现](../../../Projects/FR-SVD/scripts/rebuttal_followup.py)

## E11–E13 · 表 2 三个骨干在 60% 压缩下的表现

**目的（khDv C2）。** 投稿表 1 已覆盖 LLaMA-7B 的 60% 压缩；此处补测表 2 的另外三个骨干。三项均在 GPU 5 使用 FR-SVD v1.6，WT2 train 校准、WT2 test 评估，保留比例 0.4，其余 FR 设置见 E01。实际削减率按七类投影的压缩前后参数量汇总。[投稿表 2](../COLING_final/tables/table2_cross_model.tex)

| 编号 | 模型 | 实际削减率 | WT2 PPL ↓ | 测试预测 token 数 | 压缩耗时（h） | 原始数据 |
|---|---|---:|---:|---:|---:|---|
| E11 | Meta-Llama-3-8B | 60.0126% | 77.8391 | 288,627 | 5.78 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/c060/Meta-Llama-3-8B/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/c060/Meta-Llama-3-8B/protocol.json) |
| E12 | Llama-2-7b | 60.0052% | 29.5444 | 339,802 | 6.86 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/c060/Llama-2-7b/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/c060/Llama-2-7b/protocol.json) |
| E13 | Qwen2.5-7B | 60.0209% | 127.1997 | 298,862 | 3.77 | [指标](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/c060/Qwen2.5-7B/metrics.json) · [协议](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup/c060/Qwen2.5-7B/protocol.json) |

三个骨干均达到预定线性权重预算。这里能直接引用的是各模型在 60% 下的绝对 PPL；三项均只测了 FR v1.6 和 WT2。若要量化同一实现从 20% 到 60% 的退化，还需要同实现、同评估协议的 20% 参照。投稿表 2 的 20% 数据可作为带版本标记的历史背景。

## 原始材料定位

- 实验根目录为 `/data/zhangs/LLMs/Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322`。直接对照的 `formal/` 与 `higher_ratios/` 下按方法保存指标、逐进程显存采样和压缩详情；`followup/` 下保存换域、机制诊断与三个骨干的结果。根目录下的 `smoke/` 为小模型流程检测，未计入本文 13 项。[结果目录](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322)
- 实验入口为 `Projects/FR-SVD/scripts/` 下的四个脚本。前两个负责直接对照和高压缩率基线；后两个负责方向诊断、换域、跨模型及同样本 SAES 对照。[20% 三方对照](../../../Projects/FR-SVD/scripts/compare_llama7b.py) · [40% / 60% 基线](../../../Projects/FR-SVD/scripts/compare_higher_ratios.py) · [FR 补测](../../../Projects/FR-SVD/scripts/rebuttal_followup.py) · [SAES 补测](../../../Projects/FR-SVD/scripts/saes_alpaca.py)
- 核对运行时源码版本和任务状态可查当时保存的源码哈希、主日志及分任务日志。[主实验源码哈希](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/source.sha256) · [补测源码哈希](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/followup-source.sha256) · [分任务日志目录](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/dispatch) · [最终监控记录](../../../Projects/FR-SVD/result/coling_rebuttal/llama7b_c020_20261128_1322/monitor_all.jsonl)
