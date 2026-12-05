完成 230/230 次运行。

D3：False；要求 batch-invariant：False。

主要配对：canonical_spork → canonical_successor。

成对运行：46；轨迹一致且无错误：13；轨迹不同：15；含失败：18。

Successor 状态：{"parent_already_finished": 128, "not_dispatched": 344, "rejected": 25, "cancelled_without_parent_confirmation": 19, "budget_cancelled": 6, "adopted": 6, "admission_rejected": 36, "admission_too_late": 2}；采纳 6 次。

以下包含全部已封存运行。全体平均耗时包括失败，仅描述实际开销，不能单独解释为加速。

| 划分 | 方法 | 运行 | 失败 | 自然结束 | 达轮次上限 | 全体平均秒 | ACTION 均值 | 已评分/运行 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all | spork_no_d3 | 46 | 3 | 26 | 17 | 70.244 | 0.140 | 43/46 |
| all | canonical_off_no_d3 | 46 | 20 | 12 | 14 | 90.626 | 0.154 | 26/46 |
| all | canonical_spork_no_d3 | 46 | 14 | 18 | 14 | 86.137 | 0.125 | 32/46 |
| all | canonical_successor_no_d3 | 46 | 13 | 19 | 14 | 76.688 | 0.182 | 33/46 |
| all | canonical_successor_free_no_d3 | 46 | 13 | 19 | 14 | 78.721 | 0.152 | 33/46 |
| validation | spork_no_d3 | 46 | 3 | 26 | 17 | 70.244 | 0.140 | 43/46 |
| validation | canonical_off_no_d3 | 46 | 20 | 12 | 14 | 90.626 | 0.154 | 26/46 |
| validation | canonical_spork_no_d3 | 46 | 14 | 18 | 14 | 86.137 | 0.125 | 32/46 |
| validation | canonical_successor_no_d3 | 46 | 13 | 19 | 14 | 76.688 | 0.182 | 33/46 |
| validation | canonical_successor_free_no_d3 | 46 | 13 | 19 | 14 | 78.721 | 0.152 | 33/46 |

下面只统计轨迹一致且无错误的配对；这是条件子集，须结合上面的全体结果判断。

| 划分 | 配对 | 两组均自然结束 | 基线平均秒 | Successor 平均秒 | 耗时比 baseline/successor |
|---|---:|---:|---:|---:|---:|
| validation | 13 | 6 | 35.371 | 35.845 | 0.987 |

各项消融分别配对，不要求其他方法也成功。

| 对照 → 方法 | 配对 | 含失败 | 动作及状态一致 | 完整轨迹一致 | 条件耗时比 |
|---|---:|---:|---:|---:|---:|
| canonical_spork → spork | 46 | 14 | 23 | 0 | — |
| canonical_spork → canonical_off | 46 | 20 | 26 | 2 | 1.181 |
| canonical_spork → canonical_successor | 46 | 18 | 28 | 13 | 0.987 |
| canonical_spork → canonical_successor_free | 46 | 17 | 29 | 17 | 0.992 |
| spork → canonical_spork | 46 | 14 | 23 | 0 | — |
| canonical_off → canonical_spork | 46 | 20 | 26 | 2 | 0.847 |
| canonical_successor → canonical_successor_free | 46 | 15 | 29 | 14 | 1.003 |

固定用户消息的简化 τ² 流程；ACTION 是参考动作覆盖，非官方交互式任务成功率。自然结束表示 Actor 输出最终回答，不代表任务正确。工具耗时下限为本轮实验设置。

全部调度结束后，若有失败或轨迹差异，脚本退出码为 2；这不等于实验未运行完。续跑会跳过所有封存记录，包括失败记录。
