"""Write an auditable, compact Chinese report after final_metrics.json has been verified."""
import json
from pathlib import Path

w=Path(__file__).resolve().parent
read=lambda name: json.loads((w/name).read_text())
m=read("final_metrics.json")
paper=m["paper_reduction_pct"]
all_rounds=m["new_full_rounds"]
data=all_rounds["second"]
methods={"serial":"串行","ref":"作者 SPORK，最多 5 次探针","cap2":"作者 SPORK，最多 2 次探针",
         "read":"SPORK，只读工具免复制","stream":"SPORK，提前终止探针","both":"SPORK，免复制并提前终止探针"}
def pct(v):
    return f"{v:.2f}%"
def ci(v):
    return f"[{v[0]:.2f}%, {v[1]:.2f}%]"
lines=["# A40 上的 Qwen3.5-35B-A3B SPORK 复现",
       "", "固定 τ²-bench 的 43 个航空任务和 112 个零售任务。作者代码为 `a027e42`，vLLM 0.19.1，双 A40、TP=2、BF16、普通 HTTP、JSON 工具提示、thinking 开启、greedy、seed 42，单次调度的 token 上限为 4096。所有配置共用服务，工具时延下限 2 秒。作者的 D1+D2 在客户端派发工具，服务端没有 n-gram 或其他 token 级推测解码。两个全量轮次共 1,860 条任务记录。","","## 统一在 GPU 6/7 的 155 题对照","",
       "每种设置各跑 155 题。正百分比表示节省时间，负百分比表示耗时增加。P95 按作者对排序耗时取零起始下标 `floor(0.95 × N)` 的规则计算。ACTION 满分表示该任务的金标工具动作全部匹配。","","| 方法 | 平均秒 | P95 秒 | P95 相对串行节省 | P95 相对作者原版节省 | ACTION 满分 | 运行错误 |",
       "|---|---:|---:|---:|---:|---:|---:|"]
for a,label in methods.items():
    v=data[a]
    lines.append(f"| {label} | {v['mean']:.2f} | {v['p95']:.2f} | {pct(v['vs_serial_p95_pct']) if a!='serial' else '—'} | {pct(v['vs_ref_p95_pct']) if a not in ('serial','ref') else '—'} | {v['action']}/155 | {v['errors']} |")
lines+=["","## 作者原版与论文","","| 实验 | 每组观测数 | 串行 P95 秒 | SPORK P95 秒 | P95 节省 | 95% 配对区间 |",
        "|---|---:|---:|---:|---:|---:|",
        "| 论文，H20-3e 单卡 | 155 | 59.40 | 49.80 | 16.16% | — |"]
for name,f in (("既有 A40 作者默认启动配置","comparison_stock_combined.json"),("既有 A40 4096","comparison_combined.json")):
    x=json.loads((w.parent/"results"/f).read_text())
    arms=x["all"]["arms"]; v=[100*n for n in x["paired_task_bootstrap"]["ci95"]]
    lines.append(f"| {name} | 310 | {arms['baseline']['p95_s']:.2f} | {arms['d1_d2']['p95_s']:.2f} | {pct(x['all']['p95_reduction']*100)} | {ci(v)} |")
for key,label in (("first","本次第一轮"),("second","本次第二轮，均在 GPU 6/7"),("pooled","本次两轮合并")):
    a=all_rounds[key]
    lines.append(f"| {label} | {a['ref']['n']} | {a['serial']['p95']:.2f} | {a['ref']['p95']:.2f} | {pct(a['ref']['vs_serial_p95_pct'])} | {ci(a['ref']['vs_serial_p95_ci'])} |")
lines+=["","同一任务的串行与作者原版在两个轮次内分别使用同一对 GPU。第一轮原 0/1 分片测完这两组后迁移，其余优化配置的完整同卡对照取第二轮。置信区间分域配对重采样 5,000 次，两轮合并时始终将同一任务的重复观测一起抽取。 [论文 §6 和附录 E](https://arxiv.org/html/2607.03333v1)",
        "","## 两轮按实际 GPU 配对的优化效果","",
        "仅保留候选和作者原版在同一物理 GPU 对上测量的任务与重复。不同列的观测数反映第一轮中途迁移。","","| 相对作者原版 | 配对观测数 | 平均节省 | P95 节省 | P95 节省 95% 区间 |",
        "|---|---:|---:|---:|---:|"]
for a in ("cap2","read","stream","both"):
    d=m["same_physical_paired"]["ref_to_"+a]
    lines.append(f"| {methods[a]} | {d['n']} | {pct(d['mean_saving_pct'])} | {pct(d['p95_saving_pct'])} | {ci(d['p95_CI95'])} |")
lines+=["","## 同一台 A40 上两套评测器为何方向相反","",
        "| 相同的 254 条任务与重复，统一使用作者分位数 | 串行 P95 秒 | SPORK P95 秒 | P95 节省 |","|---|---:|---:|---:|",
        "| 作者版，默认启动配置 | 45.43 | 42.75 | 5.90% |","| TurnAhead 修复版评测器 | 40.20 | 43.41 | −7.98% |","",
        "两套 SPORK 的 P95 均落在第一次重复的 `airline:24`，相差 0.67 秒，串行基线则相差 5.22 秒。作者版达到工具轮数上限后还会生成收尾回复。只扣除记录到的最后一轮时间，作者串行与 SPORK 的 P95 为 40.03 和 37.05 秒，仍节省 7.44%。工具提示模板、逐题清缓存以及 vLLM 版本也有差异。在相同 254 条记录上，作者和旧评测器平均每题的无效派发分别为 0.31 次和 0.78 次，记录的重叠分别为 4.13 和 2.90 秒。两套控制器记录主生成完成的时点不同，重叠数据只能帮助解释机制。统一口径后两套收益之差的 95% 配对区间为 −12.24 至 29.15 个百分点。 [逐题与逐轮对齐](tail_alignment.json) · [收尾时长敏感性](termination_sensitivity.json) · [提示词示例](../results/prompt_comparison.json)",
        "","## 已验证的开销","",
        "- 航空和零售的只读推测调用会复制环境。第一轮全在 6/7 上的 77 题中，在控制器需等待超过 100 毫秒的已接受只读调用上，扣去工具本身时长后，额外等待中位数从 0.361 秒和 0.152 秒都降到了约 0.001 秒。写操作继续使用隔离的状态副本。 [第一轮分组记录](report_full1.json) · [状态校验](verification.json)",
        "- 原始置信门限对后续 token 取最小值，低于门限后即可终止探针。历史 2,588 条探针回放有 1,013 条可以提前判低，未误拒原本能过门限的探针。固定输入 `retail:41` 上，vLLM 实际生成从 38 个 token 降到 5 个。 [GPU 计数器回放](transport.json)",
        "- 每轮第 3 至第 5 次探针在历史 310 条任务记录中发起 552 次，最终复用 45 次，覆盖 38.4 秒工具等待。最多 2 次的配置保留原作者源码和最终工具名、参数的严格校验。 [重试计数](retry_cost.json)",
        "- 修正较晚探针提示中重复的起始标记，在 7 个实际任务的交叉回放中没有增加前缀缓存命中。两次重复合计，正确且过门限的派发从 6/14 降到 4/14。 [固定提示回放](prefix_replay_comparison.json)",
        "","## 数据与迁移","",
        "12 月 10 日 21:05 已释放 GPU 0/1。原卡保存的 222 条结果逐条校验并沿用，打断的 `airline:5` 从头在 GPU 6/7 测量。原分配给 GPU 0/1 的剩余 714 次均在 GPU 6/7 上执行。单题预检、24 题预评测和探针回放均未计入全量结果。 [断点及逐条校验和](migration_to_67/checkpoint.json) · [接续清单](migration_to_67/queue.json) · [完整指标](final_metrics.json) · [候选代码补丁](candidate.patch) · [十分钟监控](monitor.jsonl)"]
pooled = all_rounds["pooled"]
author = pooled["ref"]
combined = m["same_physical_paired"]["ref_to_both"]
lines[2:2] = [
    f"作者原版在同一批 155 个任务上运行两轮，串行与原版共 310 对同卡观测。"
    f"任务 P95 从 {pooled['serial']['p95']:.2f} 秒降至 {author['p95']:.2f} 秒，"
    f"节省 {pct(author['vs_serial_p95_pct'])}，与论文相差 {author['gap_to_paper_pp']:.2f} 个百分点。"
    "此前同为 4096 的历史收益是 8.75%，本次两轮的原版均未更改作者代码。", "",
    f"以论文的 P95 为准，建议保留作者原版 D1+D2。四种改动都未跨轮次稳定降低 P95。"
    f"只读工具免复制并提前终止探针在 {combined['n']} 对同卡观测上平均节省 "
    f"{pct(combined['mean_saving_pct'])}（95% 区间 {ci(combined['mean_CI95'])}），"
    f"P95 耗时增加 {pct(-combined['p95_saving_pct'])}。", "",
]
release = w / "gpu67_released.json"
if release.exists():
    shutdown = read(release.name)
    if shutdown["port_closed"] and not shutdown["our_remaining_compute_pids"]:
        lines.extend(["", f"GPU 6/7 已于北京时间 {shutdown['time'][:16].replace('T', ' ')} 释放。"
                      f"vLLM 端口 {shutdown['port']} 已关闭，GPU 工作进程均已退出。 "
                      "[释放记录](gpu67_released.json)"])
(w/"RESULTS.zh.md").write_text("\n".join(lines)+"\n")
