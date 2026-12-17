"""Analyze sealed, predeclared comparisons; sort times using the author's P95 rule."""
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[2]
sys.path.insert(0, str(ROOT))
from spork_core.evaluation_artifacts import read_completed, record_path, write_json

ARMS = ["spork","turnahead","spork_optimized","turnahead_optimized"]
LABELS = {"spork":"SPORK D1+D2","turnahead":"TurnAhead",
          "spork_optimized":"SPORK＋两项优化","turnahead_optimized":"TurnAhead＋两项优化"}


def p95(values):
    return sorted(values)[math.floor(.95*len(values))]


def extract(row):
    turns = row["turns"]
    trace = row["prefetch"]
    pairs = trace.get("pairs", [])
    probes = [p for t in turns for p in t.get("probes",[])]
    failed = row.get("failed_generation") or {}
    probes.extend(failed.get("probes", []))
    tool_turns = [t for t in turns if t["baseline_has_tool_call"]]
    actions = [(t["baseline_tool_name"],t["baseline_tool_args"],t["tool_result_sha256"]) for t in tool_turns]
    tokens = [t["main_token_ids"] for t in turns]
    return dict(wall=row["wall_s"],errors=row["errors"],full=row["action_reward"]["reward"] == 1,
                prompt=row["initial_prompt_sha256"],
                action_signature=hashlib.sha256(json.dumps(actions, sort_keys=True).encode()).hexdigest(),
                actor_signature=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                tokens=sum(len(t["main_token_ids"]) for t in turns),n_tools=len(tool_turns),
                candidates=sum(bool(p.get("candidate_received")) for p in pairs),
                started=sum(bool(p.get("child_started")) for p in pairs),adopted=trace.get("adopted",0),
                early_adopted=sum(bool(p.get("adopted")) and p.get("child_launch_phase")=="before_parent_completion" for p in pairs),
                wasted_child_tokens=trace.get("observed_wasted_child_tokens",0),
                rejection=[p.get("rejection") for p in pairs if p.get("child_started") and not p.get("adopted")],
                admissions=[p.get("admission") for p in pairs if p.get("candidate_received")],
                tasks_with_child=int(any(p.get("child_started") for p in pairs)),
                tasks_with_adoption=int(any(p.get("adopted") for p in pairs)),
                child_failures=sum(bool(p.get("child_error")) for p in pairs),
                recovered_children=sum(bool(p.get("recovery_succeeded")) for p in pairs),
                cleanup_issues=sum(bool(t.get("spec_cleanup_error")) for t in turns),
                dispatched=sum(t["spec_dispatched"] for t in turns),reused=sum(t["spec_used"] for t in turns),
                early_probes=sum(bool(p.get("probe_logprobs",{}).get("early_stop")) for p in probes),
                probe_errors=sum(bool(p.get("probe_error")) for p in probes),
                child_lead_s=sum(max(0.,p.get("parent_finished_s",0.)-p.get("child_start_s",0.))
                                 for p in pairs if p.get("adopted")),
                forced=any(t.get("mode")=="forced_conclusion" for t in turns))


def aggregate(rows):
    good = [r for r in rows if not r["errors"]]
    return dict(scheduled=len(rows),complete=len(good),errors=len(rows)-len(good),
                errors_by_reason=dict(Counter(e for r in rows for e in r["errors"])),
                action_full=sum(r["full"] for r in good),
                action_full_in_partial=sum(r["full"] for r in rows if r["errors"]),
                probe_errors=sum(r["probe_errors"] for r in rows),
                mean_s=mean(r["wall"] for r in good) if good else None,
                p95_s=p95([r["wall"] for r in good]) if good else None,
                attempted_mean_s=mean(r["wall"] for r in rows),
                attempted_p95_s=p95([r["wall"] for r in rows]),
                **{k:sum(r[k] for r in rows) for k in (
                    "candidates","started","adopted","early_adopted","wasted_child_tokens","tokens","n_tools",
                    "tasks_with_child","tasks_with_adoption","child_failures","recovered_children",
                    "cleanup_issues","dispatched","reused","early_probes","child_lead_s","forced")},
                admission_counts=dict(Counter(e for r in rows for e in r["admissions"])),
                rejection_counts=dict(Counter(e for r in rows for e in r["rejection"])))


def compare(groups, left, right, with_ci=False):
    keys = [k for k,arms in groups.items() if not arms[left]["errors"] and not arms[right]["errors"]]
    if not keys:
        return {"paired":0}
    a,b = ([groups[k][arm]["wall"] for k in keys] for arm in (left,right))
    result = dict(paired=len(keys),unique_tasks=len({k[0] for k in keys}),left_mean=mean(a),right_mean=mean(b),
                  left_p95=p95(a),right_p95=p95(b),mean_saving_pct=100*(1-mean(b)/mean(a)),
                  p95_saving_pct=100*(1-p95(b)/p95(a)),action_full=[sum(groups[k][arm]["full"] for k in keys)
                  for arm in (left,right)],same_actions_obs=sum(groups[k][left]["action_signature"]==
                  groups[k][right]["action_signature"] for k in keys))
    for signature in ("action_signature","actor_signature"):
        matched=[k for k in keys if groups[k][left][signature]==groups[k][right][signature]]
        if matched:
            lp,rp=([groups[k][arm]["wall"] for k in matched] for arm in (left,right))
            result[signature+"_matched"]=dict(n=len(matched),mean_saving_pct=100*(1-mean(rp)/mean(lp)),
                                              p95_saving_pct=100*(1-p95(rp)/p95(lp)))
    if not with_ci:
        return result
    rng=np.random.default_rng(42)
    strata=[]
    for domain in ("airline","retail"):
        ids=sorted({k[0] for k in keys if k[0].startswith(domain+":")})
        if ids:
            matrix=np.full((len(ids),2,2),np.nan)
            for i,group in enumerate(ids):
                for rep in (0,1):
                    if (group,rep) in keys:
                        matrix[i,rep]=[groups[group,rep][arm]["wall"] for arm in (left,right)]
            strata.append(matrix)
    samples=[]
    for _ in range(50):
        draws=np.concatenate([m[rng.integers(len(m),size=(100,len(m)))].reshape(100,-1,2)
                              for m in strata],axis=1)
        n=np.isfinite(draws[:,:,0]).sum(axis=1)
        sorted_times=np.sort(draws,axis=1)
        tail=sorted_times[np.arange(100),(n*.95).astype(int)]
        averages=np.nanmean(draws,axis=1)
        samples.extend(np.column_stack((100*(1-averages[:,1]/averages[:,0]),100*(1-tail[:,1]/tail[:,0]))))
    bounds=np.percentile(samples,[2.5,97.5],axis=0).T
    result.update(mean_ci95=bounds[0].tolist(),p95_ci95=bounds[1].tolist())
    return result


def main():
    out = WORK/"formal"
    plan=json.loads((out/"manifest.json").read_text())
    groups={}
    for i in plan["schedule"]:
        raw=read_completed(record_path(out,i),i)
        if raw is None:
            raise RuntimeError(f"Unfinished: {i}")
        key=(i["group_id"],i["repeat"])
        rows=groups.setdefault(key,{})
        assert i["config"] not in rows
        rows[i["config"]]=extract(raw)
    assert len(groups)==310 and all(set(g)==set(ARMS) and len({r["prompt"] for r in g.values()})==1 for g in groups.values())
    results=dict(records=len(plan["schedule"]),unique_tasks=len({k[0] for k in groups}),sections={})
    comparisons=[("spork_optimized","turnahead_optimized"),("spork","turnahead"),
                 ("turnahead","turnahead_optimized"),("spork","spork_optimized"),("spork","turnahead_optimized")]
    for name,subset in (("all",groups),("airline",{k:g for k,g in groups.items() if k[0].startswith("airline:")}),
                        ("retail",{k:g for k,g in groups.items() if k[0].startswith("retail:")}),
                        ("round1",{k:g for k,g in groups.items() if k[1]==0}),
                        ("round2",{k:g for k,g in groups.items() if k[1]==1})):
        common=[g for g in subset.values() if all(not r["errors"] for r in g.values())]
        results["sections"][name]=dict(per_arm={a:aggregate([g[a] for g in subset.values()]) for a in ARMS},
            common_n=len(common),common={a:aggregate([g[a] for g in common]) for a in ARMS} if common else {},
            comparisons={a+"_vs_"+b:compare(subset,a,b,with_ci=(name=="all")) for a,b in comparisons})
    write_json(WORK/"metrics.json",results)
    section=results["sections"]["all"]
    main=section["comparisons"]["spork_optimized_vs_turnahead_optimized"]
    lines=["# Qwen3.5-35B-A3B 在双 A40 上的 TurnAhead 对照","",
           f"τ²-bench 航空 43 题、零售 112 题，每种方法两轮。共有 {results['records']} 条经 SHA-256 校验的记录。"
           f"下表按四组均完成的 {section['common_n']} 条任务与重复计算耗时。ACTION 满分只计正常完成且匹配全部金标动作的任务，分母为全部 310 次。","",
           "| 方法 | 平均耗时（秒） | P95（秒） | 运行失败 | ACTION 满分 | 提前启动 / 采用下一轮 |",
           "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        all_=section["per_arm"][arm]
        v=section["common"][arm]
        lines.append(f"| {LABELS[arm]} | {v['mean_s']:.2f} | {v['p95_s']:.2f} | {all_['errors']}/310 | {all_['action_full']}/310 | {all_['started']} / {all_['adopted']} |")
    lines.extend(["","## TurnAhead 相对同配置 SPORK","",
                  "正值表示节省耗时。每行仅使用这两种方法均完成的相同任务与重复。","",
                  "| 设置 | 配对数 | 平均耗时节省 | 95% 配对区间 | P95 节省 | 95% 配对区间 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for key, label in ((comparisons[0],"只读工具免复制＋提前停止探针"),(comparisons[1],"基础配置")):
        v=section["comparisons"]["_vs_".join(key)]
        a,b=v["mean_ci95"]; c,d=v["p95_ci95"]
        lines.append(f"| {label} | {v['paired']} | {v['mean_saving_pct']:.2f}% | [{a:.2f}%, {b:.2f}%] | {v['p95_saving_pct']:.2f}% | [{c:.2f}%, {d:.2f}%] |")
    lines.extend(["","| 双优化对照 | 配对数 | SPORK 均值 → TurnAhead 均值（秒） | 平均节省 | SPORK P95 → TurnAhead P95（秒） | P95 节省 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name,label in (("airline","航空"),("retail","零售"),("round1","第一轮"),("round2","第二轮")):
        v=results["sections"][name]["comparisons"]["spork_optimized_vs_turnahead_optimized"]
        lines.append(f"| {label} | {v['paired']} | {v['left_mean']:.2f} → {v['right_mean']:.2f} | {v['mean_saving_pct']:.2f}% | {v['left_p95']:.2f} → {v['right_p95']:.2f} | {v['p95_saving_pct']:.2f}% |")
    v=section["per_arm"]["turnahead_optimized"]
    transfer=section["comparisons"]["turnahead_vs_turnahead_optimized"]
    lines.extend(["","## 下一轮的提前启动与采用","",
                  f"双优化 TurnAhead 的 {v['scheduled']} 次正式运行中，{v['tasks_with_child']} 次提前启动过下一轮，"
                  f"{v['tasks_with_adoption']} 次至少采用了一轮。共启动 {v['started']} 轮，采用 {v['early_adopted']} 轮。"
                  f"在已采用的子轮中，从子轮开始到父轮结束合计 {v['child_lead_s']:.1f} 秒。"
                  "该时长衡量并行窗口，任务耗时还计入并发竞争、校验和取消开销。","",
                  f"在 {transfer['paired']} 对 TurnAhead 自身的同题记录上，同时启用两项优化后，"
                  f"平均耗时从 {transfer['left_mean']:.2f} 秒变为 {transfer['right_mean']:.2f} 秒，"
                  f"P95 从 {transfer['left_p95']:.2f} 秒变为 {transfer['right_p95']:.2f} 秒。"])
    lines.extend(["","## 运行口径","",
                  "四组都使用 GPU 6/7、TP=2、BF16、vLLM 0.19.1 普通 HTTP、批处理上限 4096。"
                  "提示文本通过 Qwen3-4B 的 JSON 模板渲染，实际 token 用 35B 模型的分词器编码。"
                  "工具时延下限 2 秒，每题最多 8 个工具轮，触顶后计入一次收尾生成，每轮最多 8192 个 token。"
                  "D1+D2 为 TurnAhead 仓库内的对照实现，和 TurnAhead 共用严格工具校验、历史、缓存与计时。"
                  "TurnAhead 对隔离子轮的生成失败启用正式路径重算。每个任务用固定的用户消息。ACTION 衡量金标动作覆盖。"
                  "区间来自分域按任务配对的 5000 次自助重采样，同一题的两次重复一起抽取。",
                  "","[逐组及配对指标](metrics.json) · [运行清单与源码哈希](formal/manifest.json) · [运行日志](train.log)"])
    package=section["comparisons"]["spork_vs_turnahead_optimized"]
    lines[2:2]=[
        f"在同样启用只读工具免复制和提前停止探针的 {main['paired']} 对任务记录上，"
        f"TurnAhead 相对 SPORK 的平均耗时节省 {main['mean_saving_pct']:.2f}%，P95 节省 "
        f"{main['p95_saving_pct']:.2f}%。两个 95% 配对区间都涵盖零。",
        "",
        f"以基础配置的 SPORK 为参照，双优化 TurnAhead 的平均耗时从 {package['left_mean']:.2f} 秒降至 "
        f"{package['right_mean']:.2f} 秒（节省 {package['mean_saving_pct']:.2f}%），P95 从 "
        f"{package['left_p95']:.2f} 秒降至 {package['right_p95']:.2f} 秒（节省 {package['p95_saving_pct']:.2f}%）。"
        f"这个对照同时包含工程优化和提前运行下一轮的影响。",
        "",
    ]
    (WORK/"RESULTS.zh.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(main,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
