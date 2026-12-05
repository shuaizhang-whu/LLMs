# Qwen3-32B 独立 benchmark 实验

在 sirius-A40 上使用 GPU 4、5，TP=2、BF16、vLLM 0.29.0、batch-invariant，端口 8033。两份 manifest 分别冻结了 200 个任务 ID、模型配置、代码和输入文件哈希。每组每题重复一次。

| 论文组名（评测配置键） | 智能体 | vLLM token 级推测 |
| --- | --- | --- |
| Origin | 串行执行工具和下一步，不发探测请求 | 关闭 |
| SPORK（`spork`） | 提前派发工具 | n-gram，20 个草稿 token，prompt lookup 范围 2–20 |
| TurnAhead（`raw`） | 完整方法，提前执行后继步骤，验证后接纳 | 同 SPORK |

第三组沿用论文主表的完整 TurnAhead。论文统计脚本将 `raw` 映射到 `Ours`。在 Qwen3-32B 确定性服务和 2 秒工具下限的 43 个共同完成的消融任务上，`raw`、`raw_no_probe`、`actor_only` 和 `serial` 的平均任务时间分别为 259.1、260.2、260.5 和 334.1 秒。

BFCL 使用 `bfcl-eval==2026.3.23` 中 BFCL v4 Multi-Turn Base 全部 200 个对话。每题一个官方工具环境，逐条交付原始用户消息，沿用同一环境和对话历史。每次生成至多一个工具调用，每条用户消息最多 8 个智能体步骤。评分使用官方的状态和累计工具响应检查。

HotpotQA 从 distractor 开发集的 7,405 题中，以 seed 42 对排序后的 ID 无放回抽取 200 题。模型最初看到问题和候选标题，通过本地 search/read 工具查阅候选段落，输出答案与句子编号。按官方脚本计算答案、支持事实和联合 EM/F1。这是基于题内段落的工具化设置。

同题三组共享提示、工具、贪心解码、seed 42、8192 个输出 token 上限和 2 秒工具耗时下限。每个任务开始前重置前缀缓存并用初始提示预热一个 token。整题计时覆盖全部用户轮次、推理、工具和清理；预热和评分在计时区间外。报告列出各组平均耗时、错误、步数耗尽和质量分，以及相同无运行异常任务上的配对平均耗时和相对节省。Origin 与 raw 的差异包含 token 级与智能体级加速，TurnAhead 相对工具派发的增益看 raw 与 spork 的配对结果。

## A40 手动运行

以下命令均从 `/data/zhangs/LLMs/Projects/TurnAhead` 执行。prepare 只在 CPU 上核对或生成计划。

```bash
bash scripts/run_external_qwen32.sh bfcl prepare
bash scripts/run_external_qwen32.sh hotpotqa prepare
```

在 vllm 会话启动 Origin 服务。等服务就绪后，在 train 会话依序完成两个数据集。

```bash
# vllm
bash scripts/run_external_qwen32.sh serve origin
```

```bash
# train
bash scripts/run_external_qwen32.sh bfcl origin && bash scripts/run_external_qwen32.sh hotpotqa origin
```

以上两个评测结束后，在 vllm 会话用 Ctrl-C 停止本实验的 Origin 服务，再在同一会话开启 n-gram。等新服务就绪，再执行 train 命令。

```bash
# vllm
bash scripts/run_external_qwen32.sh serve methods
```

```bash
# train
bash scripts/run_external_qwen32.sh bfcl methods && bash scripts/run_external_qwen32.sh hotpotqa methods
```

每一阶段开始前，评测器会核对启动参数、两个 worker 实际的 speculative config 和 drafter 状态。每个 benchmark 的三个组写入同一个结果目录 `results/A40/external_qwen32_{bfcl,hotpotqa}_v1/`。任务记录与 seal 在 `records/`，服务配置在 `server_sessions/`，阶段结束后更新 `summary.json`。同名 `.launch.log` 在结果目录旁。中断后在对应服务上重跑同一命令，已封存的任务会跳过。

## 输入来源

在同一工作区重建输入时，使用 spork 环境的 Python。以下命令写入工作区的 Datasets 目录。

```bash
data=/data/zhangs/LLMs/Datasets/turnahead_external
py=/data/zhangs/anaconda3/envs/spork/bin/python
mkdir -p "$data"
"$py" -m pip install --no-deps --target "$data/bfcl" bfcl-eval==2026.3.23
"$py" -m pip install --no-deps --target "$data/metrics" ujson==5.11.0
curl -fL 'https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet' -o "$data/hotpot.parquet"
curl -fL 'https://raw.githubusercontent.com/hotpotqa/hotpot/3635853403a8735609ee997664e1528f4480762a/hotpot_evaluate_v1.py' -o "$data/hotpot_evaluate_v1.py"
```

数据和评分来源见 [BFCL 发布包](https://pypi.org/project/bfcl-eval/2026.3.23/)、[HotpotQA 数据卡](https://huggingface.co/datasets/hotpotqa/hotpot_qa) 和 [HotpotQA 项目](https://hotpotqa.github.io/)。

## 两阶段自动运行与监控

本轮由 `train:evaluation` 中的 `scripts/run_external_queue.sh` 调度。它在 `vllm:origin` 启动服务，依次完成 BFCL、HotpotQA 的 Origin 各 200 次。两个清单的 Origin 记录都达到 200 后，调度器向自己创建的 vLLM 窗格发送 Ctrl-C，等进程退出、显存释放，再在 `vllm:methods` 启动 n-gram 服务，依次跑 BFCL、HotpotQA 的 SPORK 和完整 TurnAhead。每个 benchmark 内两种方法按任务交替先后顺序。四组评测依次运行。

`train:monitor` 从第一次正式推理开始做一次初始采样，之后每 15 分钟采样，直到第 240 分钟。每次记录服务健康、指定两张卡、运行会话、当前任务和已封存记录数。队列日志和监控记录保存在 `results/A40/external_qwen32_queue_*/` 下的 `queue.log` 和 `monitor.jsonl`。
