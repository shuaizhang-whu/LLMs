完成 10/10 次运行。

D3：False；要求 batch-invariant：False。

主要配对：canonical_spork → canonical_successor。

成对运行：2；轨迹一致且无错误：1；轨迹不同：1；含失败：0。

Successor 状态：{"parent_already_finished": 5, "not_dispatched": 13, "cancelled_without_parent_confirmation": 1, "adopted": 1, "admission_too_late": 2}；采纳 1 次。

以下包含全部已封存运行。全体平均耗时包括失败，仅描述实际开销，不能单独解释为加速。

| 划分 | 方法 | 运行 | 失败 | 自然结束 | 达轮次上限 | 全体平均秒 | ACTION 均值 | 已评分/运行 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all | spork_no_d3 | 2 | 1 | 1 | 0 | 34.969 | 1.000 | 1/2 |
| all | canonical_off_no_d3 | 2 | 1 | 1 | 0 | 86.619 | 1.000 | 1/2 |
| all | canonical_spork_no_d3 | 2 | 0 | 1 | 1 | 54.545 | 0.500 | 2/2 |
| all | canonical_successor_no_d3 | 2 | 0 | 1 | 1 | 51.030 | 0.500 | 2/2 |
| all | canonical_successor_free_no_d3 | 2 | 1 | 1 | 0 | 93.359 | 1.000 | 1/2 |
| train | spork_no_d3 | 2 | 1 | 1 | 0 | 34.969 | 1.000 | 1/2 |
| train | canonical_off_no_d3 | 2 | 1 | 1 | 0 | 86.619 | 1.000 | 1/2 |
| train | canonical_spork_no_d3 | 2 | 0 | 1 | 1 | 54.545 | 0.500 | 2/2 |
| train | canonical_successor_no_d3 | 2 | 0 | 1 | 1 | 51.030 | 0.500 | 2/2 |
| train | canonical_successor_free_no_d3 | 2 | 1 | 1 | 0 | 93.359 | 1.000 | 1/2 |

下面只统计轨迹一致且无错误的配对；这是条件子集，须结合上面的全体结果判断。

| 划分 | 配对 | 两组均自然结束 | 基线平均秒 | Successor 平均秒 | 耗时比 baseline/successor |
|---|---:|---:|---:|---:|---:|
| train | 1 | 1 | 20.355 | 21.800 | 0.934 |

各项消融分别配对，不要求其他方法也成功。

| 对照 → 方法 | 配对 | 含失败 | 动作及状态一致 | 完整轨迹一致 | 条件耗时比 |
|---|---:|---:|---:|---:|---:|
| canonical_spork → spork | 2 | 1 | 0 | 0 | — |
| canonical_spork → canonical_off | 2 | 1 | 1 | 0 | — |
| canonical_spork → canonical_successor | 2 | 0 | 2 | 1 | 0.934 |
| canonical_spork → canonical_successor_free | 2 | 1 | 1 | 1 | 0.925 |
| spork → canonical_spork | 2 | 1 | 0 | 0 | — |
| canonical_off → canonical_spork | 2 | 1 | 1 | 0 | — |
| canonical_successor → canonical_successor_free | 2 | 1 | 1 | 1 | 0.991 |

固定用户消息的简化 τ² 流程；ACTION 是参考动作覆盖，非官方交互式任务成功率。自然结束表示 Actor 输出最终回答，不代表任务正确。工具耗时下限为本轮实验设置。

全部调度结束后，若有失败或轨迹差异，脚本退出码为 2；这不等于实验未运行完。续跑会跳过所有封存记录，包括失败记录。
