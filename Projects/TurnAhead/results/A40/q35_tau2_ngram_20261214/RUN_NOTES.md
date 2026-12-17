# Qwen3.5-35B-A3B 在双 A40 上的 τ²-bench n-gram 评测

2026-12-14 16:58:13（北京时间）通过三组预检并开始正式评测。正式数据只取 `formal/records` 中带有效 seal 的记录。另两次启动均未进入正式阶段。

## 运行口径

- 使用 12 月 11 日的 155 个任务 ID，航空 43 题，零售 112 题。每种方法两次重复，共 930 次。以任务 ID 和重复编号配对。
- 三组共用 GPU 6、7 的同一标准服务，BF16、TP 2、前缀缓存开启、Mamba align、同步调度。服务端 n-gram 匹配长度 2 至 20，每步最多提出 20 个 token。
- Serial 仅按顺序执行智能体请求。SPORK 使用优化过的 D1 和 D2。TurnAhead 在同样的工具机制上启用 raw 跨轮提前生成。
- 每轮最多 8192 个输出 token，工具时延下限 2 秒，最多 8 个工具轮，沿用超出轮数时的收尾规则。其余参数和源码哈希见 [运行清单](formal/manifest.json)。
- 先前 8K 关闭 n-gram 的三组使用异步调度，日志中注意力块为 1056 个 token。本次为同步调度，块大小自动调整到 1216。跨服务比较时不能将耗时变化全部归于 n-gram。

## 预检及服务修复

1. [第一次日志](attempt1_preflight/server.log) 中 vLLM 0.19.1 的 MambaManager 在需要 24 块、已分配 25 块时触发断言。本次服务应用了 [vLLM 官方修复](https://github.com/vllm-project/vllm/commit/303916e93d66da301231c9aee80489951a5cd8f6)。
2. [第二次日志](attempt2_gdn/train.log) 中三组均在训练题 `retail:20` 第 7 轮产生重复的 arguments 字段。用相同的输入 token 进行[原始回放](attempt2_gdn/replay-step.log)，仅改变从哪个位置重新计算，复现了商品 ID 后的闭合错误。
3. 本地 [prepare_overlay.py](prepare_overlay.py) 在一轮接受多个 token、下一步没有草稿时，借用 vLLM align 现有复制逻辑，把 GDN 的卷积和递归状态恢复到普通解码读取的位置。关于这类问题可参考 [vLLM #39273](https://github.com/vllm-project/vllm/issues/39273)。该改动仅在此服务生效。共享安装、智能体、工具解析规则均未更改。
4. [修复后回放](replay-step.log) 中 stream 列来自先前保存的错误记录，末尾 regenerate 是新服务对相同前缀重新生成的结果。三种方法在完整预检中都正确生成了该调用。[预检核对](smoke-check.log) 记录了调用和任务数。该验证只覆盖本次失败案例，不能证明所有输出逐 token 等价。

## 结果文件

[训练日志](train.log) 和 [进度](formal/progress.json) 记录当前进度与预计结束时间。全部完成后由 `report.py` 写入 `metrics.json` 和 `attempts.csv`。均值和 P95 主比较按三方共同无运行错误的配对统计，单独报告各组错误数与 ACTION 满分率。预检和回放的计数不计入正式阶段的 n-gram 接受量。
