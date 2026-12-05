#!/usr/bin/env python3
"""Paired SPORK / one-step successor experiment; development tasks by default.

Live GPU inference; run in tmux train. This reuses the precise-token SPORK
runner and its D1/D2/D3 defaults. No BERT, reasoning truncation, or new drafter.
Failed attempts are sealed; partial turns and truncation evidence are retained.
The Qwen3.5 full wrapper explicitly disables D3 and records non-invariant
trajectory differences instead of treating them as a lossless speedup result.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import replace
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from urllib.parse import urlparse
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_controller_full_eval import dump, lock, load_sealed, same_outcome
from scripts.check_controller_online import checksum, read, get_status
from spork_core.prefix_replay import COUNTERS, PrefixHttpClient
from spork_core.successor import SuccessorSlot
from spork_core.timed_retry import run_timed_retry_turn
from spork_core.turn_runner import RetryTurnConfig

SPLIT = ROOT / 'prefix_data/datasets/controller_stage3_20261008_213013_wi87e7du/task_split.json'
MODE_SETTINGS = {
    'spork': ('original', 'legacy', None),
    'successor': ('original', 'legacy', 'none'),
    'successor_recheck': ('original', 'legacy', 'recheck'),
    'successor_free': ('original', 'legacy', 'free'),
    'canonical_off': ('off', 'canonical', None),
    'canonical_spork': ('original', 'canonical', None),
    'canonical_successor': ('original', 'canonical', 'none'),
    'canonical_successor_free': ('original', 'canonical', 'free'),
}
MODES = tuple(MODE_SETTINGS)


def log(text):
    print(f'[{datetime.now().isoformat(timespec="seconds")}] {text}', flush=True)


def validate_diagnostic_scope(args, tasks):
    """The unsupported-backend escape hatch is only for a bounded train check."""
    if not getattr(args, 'non_invariant_diagnostic', False):
        return
    if (args.split != 'train' or not args.tasks or not 1 <= len(tasks) <= 2
            or any(t['split'] != 'train' for t in tasks)
            or not 1 <= args.repetitions <= 2 or not 1 <= args.max_turns <= 2
            or args.modes != ['spork', 'successor']):
        raise ValueError('Non-invariant diagnostic requires 1-2 explicit training tasks, '
                         'spork/successor, at most 2 repetitions and 2 turns. '
                         'It cannot run the full evaluation.')


def prepare(args):
    output = args.output.resolve()
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
        if checksum(manifest_path) != read(output / 'manifest_sha256.json')['sha256']:
            raise ValueError('Manifest changed')
        if not args.analyze_only:
            for name, digest in manifest['code_sha256'].items():
                if checksum(ROOT / name) != digest:
                    raise ValueError(f'Code changed; use a new experiment directory: {name}')
            for name, digest in manifest['assets_sha256'].items():
                if checksum(ROOT / name) != digest:
                    raise ValueError(f'Frozen asset changed: {name}')
            if manifest['cli'] != vars_for_manifest(args):
                raise ValueError('Resume arguments differ from the frozen experiment')
        return manifest
    if args.analyze_only:
        raise ValueError('No manifest to analyze')
    if min(args.max_turns, args.repetitions, args.tasks_per_domain, args.max_tokens) <= 0:
        raise ValueError('Budgets must be positive')
    if args.successor_token_budget < 0:
        raise ValueError('The successor token budget must be nonnegative')
    if args.non_invariant_diagnostic and args.non_invariant_evaluation:
        raise ValueError('Choose diagnostic or evaluation, not both')
    if args.modes[0] != 'spork' or len(set(args.modes)) != len(args.modes) or len(args.modes) < 2:
        raise ValueError('Specify spork first, then one or more distinct successor variants')
    primary = args.primary_mode or args.modes[-1]
    if args.reference_mode not in args.modes or primary not in args.modes or primary == args.reference_mode:
        raise ValueError('Primary and reference must be distinct selected modes')
    if output.exists() and any(p.name != 'run.lock' for p in output.iterdir()):
        raise ValueError('Choose a new output directory')
    split = read(SPLIT)
    tasks = []
    for domain in ('airline', 'retail'):
        available = sorted((t for t in split['tasks'] if t['domain'] == domain
                            and (args.split == 'all' or t['split'] == args.split)),
                           key=lambda t: int(t['task_id']))
        tasks += available[:args.tasks_per_domain]
    if args.tasks:
        selected = {t['group_id']: t for t in split['tasks']
                    if args.split == 'all' or t['split'] == args.split}
        if len(args.tasks) != len(set(args.tasks)) or any(t not in selected for t in args.tasks):
            raise ValueError('Explicit task IDs must be distinct and belong to the selected split')
        tasks = [selected[t] for t in args.tasks]
    validate_diagnostic_scope(args, tasks)
    schedule = []
    rng = random.Random(args.seed)
    task_position = {t['group_id']: i for i, t in enumerate(tasks)}
    for rep in range(args.repetitions):
        ordered = list(tasks)
        rng.shuffle(ordered)
        for index, task in enumerate(ordered):
            offset = (task_position[task['group_id']] + rep // 2) % len(args.modes)
            modes = args.modes[offset:] + args.modes[:offset]
            if rep % 2:
                modes = modes[::-1]
            for mode in modes:
                schedule.append({**task, 'config': mode, 'repeat': rep,
                                 'result': f'records/repeat_{rep:03d}/{task["domain"]}_{task["task_id"]}/{mode}.json'})
    sources = [ROOT / 'scripts/run_successor_smoke.py', ROOT / 'scripts/serve_successor.sh',
               ROOT / 'scripts/run_successor_full_eval.sh',
               ROOT / 'scripts/run_successor_qwen35_compat.sh',
               ROOT / 'scripts/run_successor_qwen35_full_eval.sh',
               ROOT / 'scripts/run_successor_qwen35_ablation.sh',
               ROOT / 'spork_unified_eval.py', ROOT / 'launch_vllm_spork_http.py',
               ROOT / 'scripts/run_controller_full_eval.py', ROOT / 'scripts/check_controller_online.py']
    sources += sorted((ROOT / 'spork_core').rglob('*.py'))
    assets = [SPLIT]
    for domain in ('airline', 'retail'):
        assets += [ROOT / f'tau2-bench/data/tau2/domains/{domain}/{name}'
                   for name in ('tasks.json', 'db.json', 'policy.md')]
        assets += sorted((ROOT / f'tau2-bench/src/tau2/domains/{domain}').glob('*.py'))
    model_path = args.model_path.resolve()
    assets += [model_path / name for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json',
                                             'generation_config.json', 'model.safetensors.index.json')]
    import os
    diagnostic = getattr(args, 'non_invariant_diagnostic', False)
    non_invariant = diagnostic or args.non_invariant_evaluation
    d3_enabled = args.d3 == 'on'
    mechanisms = 'D1/D2/D3' if d3_enabled else 'D1/D2; D3 and native token speculation disabled'
    manifest = dict(purpose=('non_batch_invariant_successor_diagnostic' if diagnostic
                             else 'non_batch_invariant_successor_evaluation' if non_invariant
                             else 'live_exact_input_successor_evaluation'), schema_version=1,
                    batch_invariance_required=not non_invariant, d3_enabled=d3_enabled,
                    trajectory_mismatch_policy=args.trajectory_mismatch,
                    mode_labels={m: m if d3_enabled else m + '_no_d3' for m in args.modes},
                    determinism=('Batch invariance unavailable. Exact request/action/state adoption checks '
                                 'remain enabled, but do not guarantee identical generated trajectories.'
                                 if non_invariant else 'Batch-invariant serving required; paired trajectories checked.'),
                    created_at=datetime.now().isoformat(), cli=vars_for_manifest(args),
                    model=args.model, model_url=args.model_url, tasks=tasks, schedule=schedule,
                    modes=args.modes, primary_mode=primary, reference_mode=args.reference_mode,
                    mode_settings={mode: dict(zip(('launch', 'history', 'successor_admission'), MODE_SETTINGS[mode]))
                                   for mode in args.modes},
                    history_protocol='legacy preserves the previous runner. canonical stores parsed tool calls '
                                     'with sorted argument keys via the model chat template, including closing '
                                     'tags, and omits previous assistant reasoning/prose. This changes the Actor '
                                     'input protocol; compare canonical_spork with spork for its quality effect. '
                                     'No equality check is relaxed for canonical_successor adoption.',
                    sampling='Greedy temperature=0, seed shared across methods; unchanged from the prior 620 runs.',
                    task_selection=('Explicit development IDs; includes previously observed tasks. '
                                    'Do not treat as a random or held-out sample.' if args.tasks else
                                    'First numeric IDs in each declared split/domain.'),
                    code_sha256={str(p.relative_to(ROOT)): checksum(p) for p in sources},
                    assets_sha256={os.path.relpath(p, ROOT): checksum(p) for p in assets if p.is_file()},
                    versions={n: version(n) for n in ('vllm', 'torch', 'transformers', 'aiohttp')},
                    max_turns=args.max_turns, max_tokens=args.max_tokens, context_window=args.context_window,
                    tool_floor_s=args.tool_floor_s, seed=args.seed, model_path=os.path.relpath(model_path, ROOT),
                    successor_token_budget=args.successor_token_budget,
                    test_tasks_used=any(t['split'] == 'test' for t in tasks), forced_conclusion=False,
                    task_counts=dict(Counter(t['split'] for t in tasks)),
                    primary_split='test' if any(t['split'] == 'test' for t in tasks) else args.split,
                    test_provenance='Original frozen task split. Test was observed in the prior controller project; '
                                    'do not describe it as never accessed. No fitting occurs in this evaluator.',
                    baseline=f'Original first-chunk launch on the common precise-token runner, {mechanisms}.',
                    successor='One Actor-only successor from a real isolated tool result; exact full request, '
                              'parent action, source state and destination state checked before adoption. '
                              f'Successor {mechanisms} begin only after adoption; no unconfirmed successor tools. '
                              'A client-side soft token budget cancels expensive unconfirmed work. Cancelled '
                              'prefixes are not reused; the actual next Actor starts normally on a miss. '
                              'successor_recheck adds one unforced action prediction at tool readiness; '
                              'its call must match before launching the successor. successor_free instead '
                              'uses a one-token tool-opener probability gate at threshold .90 (ETA). '
                              'Neither gate cuts or changes the parent Actor.',
                    timing='Live task wall time includes speculation, rejection, cancellation, tool and D3 cleanup. '
                           'Model/tokenizer loading, warmup and result serialization are excluded.',
                    cost='All actual requests recorded; cancelled received-token counts are lower bounds, not FLOPs.',
                    quality='Fixed-user-message simplified tau2 harness; ACTION reward is not official task success.')
    for path in sources:
        dest = output / 'code' / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    dump(manifest_path, manifest)
    dump(output / 'manifest_sha256.json', {'sha256': checksum(manifest_path)})
    return manifest


def vars_for_manifest(args):
    return {k: (str(v.resolve()) if isinstance(v, Path) else v) for k,v in vars(args).items()
            if k not in ('output', 'analyze_only', 'prepare_only')}


async def wait_idle(http, session):
    deadline = time.perf_counter() + 15
    while True:
        status = await http.status(session)
        if status.get('http_unfinished_requests') == 0:
            return status
        if time.perf_counter() >= deadline:
            raise RuntimeError(f'Actor requests did not drain: {status}')
        await asyncio.sleep(.05)


async def run_live_task(session, client, adapter, executor, messages, mode, cfg, max_turns, turns,
                        successor_token_budget=0, *, d3_enabled=True):
    from spork_unified_eval import _SporkSidecar

    launch, history, admission = MODE_SETTINGS[mode]
    cfg = replace(cfg, launch_mode=launch, tool_history_mode=history)
    pending = slot = None
    try:
        for turn in range(1, max_turns + 1):
            log(f'  turn {turn}/{max_turns} starts; prestarted={pending is not None}')
            rid = pending.request_id if pending else 'spork-' + uuid.uuid4().hex
            current = replace(cfg, main_request_id=rid, d3_set=None, d3_clear=None)
            if d3_enabled:
                sidecar = _SporkSidecar(session, client.base_url, adapter.tokenizer, adapter,
                                       model=client.model, request_id=rid)
                current = replace(current, d3_set=sidecar.set_from_probe_call, d3_clear=sidecar.clear)
            if admission is not None and turn < max_turns:
                slot = SuccessorSlot(session, client, adapter, messages, executor, cfg,
                                     max_unconfirmed_tokens=successor_token_budget,
                                     admission=admission)
            entry = await run_timed_retry_turn(session, client, adapter, messages, executor, turn, current,
                                              prestarted=pending, successor=slot)
            pending = None  # The turn runner has drained the adopted request.
            turns.append(entry)
            if slot is not None:
                entry['successor'] = slot.stats
                if entry['baseline_has_tool_call']:
                    pending = await slot.resolve(entry, messages, cfg)
                await slot.close()
                slot = None
            log(f'  turn {turn} completed; tokens={len(entry["main_token_ids"])}; '
                f'action={entry["baseline_tool_name"] or "answer"}; '
                f'successor={entry.get("successor", {}).get("status", "off")}')
            if not entry['baseline_has_tool_call']:
                break
    except BaseException as error:
        if slot is not None:
            # The dict is updated by close() below before the caller saves it.
            error.successor_evidence = slot.stats
        raise
    finally:
        if slot is not None:
            await slot.close()
        if pending is not None:
            await pending.close()


async def execute(output, manifest):
    import aiohttp
    from transformers import AutoTokenizer
    from spork_core.benchmarks.tau2 import get_environment, load_system_prompt, load_tools
    from spork_core.executors import Tau2ToolExecutor
    from spork_core.qwen import completion_adapter
    from spork_core.vllm_client import VllmClient
    from spork_unified_eval import load_tau2_tasks, tau2_action_reward

    tokenizer = AutoTokenizer.from_pretrained(ROOT / manifest['model_path'], local_files_only=True)
    adapters = {d: completion_adapter(tokenizer, load_tools(d)) for d in ('airline', 'retail')}
    policies = {d: load_system_prompt(d) for d in adapters}
    task_map = {f'{t["domain"]}:{t["task_id"]}': t for t in load_tau2_tasks(manifest['seed'])}
    client = VllmClient(base_url=manifest['model_url'], model=manifest['model'], timeout_s=900)
    http = PrefixHttpClient(client.base_url, client.model, client.timeout_s)
    cfg = RetryTurnConfig(launch_mode='original', max_retries=5, confidence_threshold=.90,
                          retry_token_step=50, probe_max_tokens=160,
                          baseline_max_tokens=manifest['max_tokens'],
                          context_window_tokens=manifest['context_window'], seed=manifest['seed'])
    d3_enabled = manifest.get('d3_enabled', True)
    status = get_status(manifest, require_batch_invariant=manifest.get('batch_invariance_required', True),
                        require_d3=d3_enabled)
    if status.get('http_unfinished_requests') != 0:
        raise RuntimeError('Use the updated, idle successor server')
    dump(output / f'start_status_{uuid.uuid4().hex[:8]}.json', status)
    async with aiohttp.ClientSession(trust_env=False) as session:
        # Cover both tool-schema domains without warming every task in a full
        # 155-task run. Per-task policy order remains counterbalanced.
        warm_tasks = {task['domain']: task for task in reversed(manifest['tasks'])}
        for task in warm_tasks.values():
            messages = [{'role': 'system', 'content': policies[task['domain']]},
                        {'role': 'user', 'content': task_map[task['group_id']]['user_message']}]
            prompt = adapters[task['domain']].render_main_prompt(messages, enable_thinking=True)
            # v1 exposed a first-use log-softmax JIT inside the first measured
            # probe. Warm the actual logprob path and concurrent decode as well.
            await asyncio.gather(*(http.complete(
                session, tokenizer.encode(prompt, add_special_tokens=False),
                max_tokens=64, logprobs=5, seed=cfg.seed) for _ in range(2)))
        await wait_idle(http, session)
        cached_records = []
        for index, item in enumerate(manifest['schedule']):
            path = output / item['result']
            existing = load_sealed(path)
            if existing is not None:
                cached_records.append(existing)
                continue
            if path.exists():
                backup = path.parent / 'attempts' / (path.stem + '_' + uuid.uuid4().hex + '_unsealed.json')
                backup.parent.mkdir(parents=True, exist_ok=True)
                path.replace(backup)
            task = task_map[item['group_id']]
            executor = Tau2ToolExecutor(get_environment(item['domain']), floor_s=manifest['tool_floor_s'])
            messages = [{'role': 'system', 'content': policies[item['domain']]},
                        {'role': 'user', 'content': task['user_message']}]
            before = await wait_idle(http, session)
            turns, errors, failure, failed_successor = [], [], None, None
            log(f'[{index+1}/{len(manifest["schedule"])}] {item["group_id"]} '
                f'{item["config"]}, repeat {item["repeat"]+1}')
            attempt_id = uuid.uuid4().hex
            dump(output / 'attempts' / (attempt_id + '.json'),
                 dict(item, started_at=datetime.now().isoformat()))
            start = time.perf_counter()
            try:
                await run_live_task(session, client, adapters[item['domain']], executor, messages,
                                    item['config'], cfg, manifest['max_turns'], turns,
                                    manifest['successor_token_budget'], d3_enabled=d3_enabled)
            except Exception as exc:
                errors.append(f'{type(exc).__name__}: {exc}')
                failure = getattr(exc, 'spork_evidence', None)
                failed_successor = getattr(exc, 'successor_evidence', None)
            try:
                after = await wait_idle(http, session)
            except Exception as exc:
                after = {}
                errors.append(f'Server drain failed: {type(exc).__name__}: {exc}')
            wall = time.perf_counter() - start
            delta = {k: after.get(k, 0) - before.get(k, 0) for k in COUNTERS}
            if delta['accounting_errors'] or delta['dropped_injections']:
                errors.append('d3_accounting_or_drain_error')
            unexpected_d3 = not d3_enabled and (after.get('has_drafter') is not False or any(delta.values()))
            if unexpected_d3:
                errors.append('unexpected_token_speculation_in_no_d3_run')
            for entry in turns:
                if entry.get('spec_cleanup_error'):
                    errors.append(entry['spec_cleanup_error'])
                for probe in entry.get('probes', []):
                    for key in ('probe_error', 'd3_set_error'):
                        if probe.get(key):
                            errors.append(probe[key])
            record = dict(item, wall_s=wall, turns=turns, errors=errors, failure_evidence=failure,
                          d3_enabled=d3_enabled,
                          failed_successor=failed_successor, attempt_id=attempt_id,
                          action_reward=tau2_action_reward(task['raw_task'], turns) if not errors else None,
                          d3_counters=delta, status_after=after,
                          turn_limit_reached=bool(len(turns) == manifest['max_turns'] and turns[-1]['baseline_has_tool_call']),
                          completed_at=datetime.now().isoformat())
            dump(path, record)
            dump(path.with_suffix('.complete.json'), {'sha256': checksum(path)})
            log(f'  {wall:.2f}s, {len(turns)} turns, errors={errors}')
            cached_records.append(record)
            report = analyze(output, manifest, records=cached_records)
            if report['mismatched_pairs'] and manifest.get('trajectory_mismatch_policy', 'stop') == 'stop':
                raise RuntimeError('Paired canonical trajectories differ; results retained, stopping evaluation')
            if (after.get('active_requests') != 0 or after.get('pending_verifications') != 0
                    or after.get('http_unfinished_requests') != 0 or delta['accounting_errors'] or unexpected_d3):
                raise RuntimeError('Server state is not clean; result retained, stopping evaluation')


def summarize_runs(rows):
    """All sealed attempts, including failures and unmatched trajectories."""
    valid = [r for r in rows if not r['errors']]
    rewards = [r['action_reward']['reward'] for r in valid if r.get('action_reward') is not None]
    return dict(runs=len(rows), failed_runs=len(rows)-len(valid), valid_runs=len(valid),
                natural_end_runs=sum(not r['turn_limit_reached'] for r in valid),
                turn_limit_runs=sum(r['turn_limit_reached'] for r in valid),
                mean_wall_s_all=statistics.mean(r['wall_s'] for r in rows) if rows else None,
                total_wall_s_all=sum(r['wall_s'] for r in rows),
                action_reward_scored_runs=len(rewards), action_reward_unscored_runs=len(rows)-len(rewards),
                action_reward_mean_scored=statistics.mean(rewards) if rewards else None)


def ablation_comparisons(groups, modes, reference):
    """Each contrast uses its own paired population, never a five-way intersection."""
    edges = [(reference, mode) for mode in modes if mode != reference]
    edges += [('spork', 'canonical_spork'), ('canonical_off', 'canonical_spork'),
              ('canonical_successor', 'canonical_successor_free')]
    result = {}
    for base, target in dict.fromkeys(edges):
        if base not in modes or target not in modes:
            continue
        paired = [(g[base], g[target]) for g in groups.values() if base in g and target in g]
        good = [(a, b) for a, b in paired if not a['errors'] and not b['errors']]
        matched = [(a, b) for a, b in good if same_outcome(a, b)]
        base_s, target_s = sum(a['wall_s'] for a, _ in matched), sum(b['wall_s'] for _, b in matched)
        action_fields = ('baseline_has_tool_call', 'baseline_tool_name', 'baseline_tool_args',
                         'tool_result_sha256', 'environment_after')
        def action_state(row):
            return [{k: t.get(k) for k in action_fields} for t in row['turns']]
        result[f'{target}_vs_{base}'] = dict(
            reference=base, target=target, paired_runs=len(paired), both_valid=len(good),
            matched_pairs=len(matched), token_trajectory_different_pairs=len(good)-len(matched),
            action_state_equal_pairs=sum(action_state(a) == action_state(b) for a, b in good),
            failed_pairs=len(paired)-len(good),
            matched_mean_saved_s=(base_s-target_s)/len(matched) if matched else None,
            matched_speedup=base_s/target_s if target_s else None,
            matched_natural_end_pairs=sum(not a['turn_limit_reached'] and not b['turn_limit_reached']
                                          for a, b in matched),
            reference_all=summarize_runs([a for a, _ in paired]),
            target_all=summarize_runs([b for _, b in paired]))
    return result


def write_summary(output, report):
    def cell(value):
        return '—' if value is None else f'{value:.3f}'

    lines = [f'完成 {report["finished"]}/{report["expected"]} 次运行。', '',
             f'D3：{report["d3_enabled"]}；要求 batch-invariant：{report["batch_invariance_required"]}。', '',
             f'主要配对：{report["reference_mode"]} → {report["primary_mode"]}。', '',
             f'成对运行：{report["finished_pairs"]}；轨迹一致且无错误：{len(report["pairs"])}；'
             f'轨迹不同：{len(report["mismatched_pairs"])}；含失败：{len(report["failed_pairs"])}。', '',
             f'Successor 状态：{json.dumps(report["successor_status"], ensure_ascii=False)}；'
             f'采纳 {report["adopted"]} 次。', '',
             '以下包含全部已封存运行。全体平均耗时包括失败，仅描述实际开销，不能单独解释为加速。', '',
             '| 划分 | 方法 | 运行 | 失败 | 自然结束 | 达轮次上限 | 全体平均秒 | ACTION 均值 | 已评分/运行 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    groups = [('all', report['overall'])] + [(k, v['outcomes_by_mode']) for k, v in report['splits'].items()]
    for split, modes in groups:
        for mode, stats in modes.items():
            lines.append(f'| {split} | {report["mode_labels"].get(mode, mode)} | {stats["runs"]} | '
                         f'{stats["failed_runs"]} | {stats["natural_end_runs"]} | {stats["turn_limit_runs"]} | '
                         f'{cell(stats["mean_wall_s_all"])} | {cell(stats["action_reward_mean_scored"])} | '
                         f'{stats["action_reward_scored_runs"]}/{stats["runs"]} |')
    lines += ['', '下面只统计轨迹一致且无错误的配对；这是条件子集，须结合上面的全体结果判断。', '',
              '| 划分 | 配对 | 两组均自然结束 | 基线平均秒 | Successor 平均秒 | 耗时比 baseline/successor |',
              '|---|---:|---:|---:|---:|---:|']
    for split, stats in report['splits'].items():
        lines.append(f'| {split} | {stats["paired_runs"]} | {stats["naturally_ended_pairs"]} | '
                     f'{cell(stats["spork_mean_s"])} | {cell(stats["successor_mean_s"])} | '
                     f'{cell(stats["speedup"])} |')
    lines += ['', '各项消融分别配对，不要求其他方法也成功。', '',
              '| 对照 → 方法 | 配对 | 含失败 | 动作及状态一致 | 完整轨迹一致 | 条件耗时比 |',
              '|---|---:|---:|---:|---:|---:|']
    for row in report['ablations'].values():
        lines.append(f'| {row["reference"]} → {row["target"]} | {row["paired_runs"]} | '
                     f'{row["failed_pairs"]} | {row["action_state_equal_pairs"]} | '
                     f'{row["matched_pairs"]} | {cell(row["matched_speedup"])} |')
    lines += ['', '固定用户消息的简化 τ² 流程；ACTION 是参考动作覆盖，非官方交互式任务成功率。'
              '自然结束表示 Actor 输出最终回答，不代表任务正确。工具耗时下限为本轮实验设置。', '',
              '全部调度结束后，若有失败或轨迹差异，脚本退出码为 2；这不等于实验未运行完。'
              '续跑会跳过所有封存记录，包括失败记录。', '']
    (output / 'summary.md').write_text('\n'.join(lines))


def analyze(output, manifest, *, records=None):
    modes = manifest.get('modes', ('spork', 'successor'))
    primary = manifest.get('primary_mode', 'successor')
    reference = manifest.get('reference_mode', 'spork')
    if records is None:
        records = [r for item in manifest['schedule'] if (r := load_sealed(output / item['result'])) is not None]
    groups = {}
    for r in records:
        groups.setdefault((r['group_id'], r['repeat']), {})[r['config']] = r
    pairs, mismatch, failed = [], [], []
    comparisons = {mode: [] for mode in modes if mode != reference}
    for key, group in groups.items():
        if reference not in group or primary not in group:
            continue
        a, b = group[reference], group[primary]
        if a['errors'] or b['errors']:
            failed.append(key)
        elif not same_outcome(a, b):
            mismatch.append(key)
        else:
            pairs.append({'task': key[0], 'repeat': key[1], 'spork_s': a['wall_s'],
                          'successor_s': b['wall_s'], 'saved_s': a['wall_s'] - b['wall_s'],
                          'natural_end': not a['turn_limit_reached'] and not b['turn_limit_reached']})
            for mode in comparisons:
                if mode not in group or group[mode]['errors'] or not same_outcome(a, group[mode]):
                    continue
                comparisons[mode].append({'task': key[0], 'repeat': key[1],
                                          'spork_s': a['wall_s'], 'target_s': group[mode]['wall_s'],
                                          'natural_end': pairs[-1]['natural_end']})
    stats, costs, stats_by_mode = [], {}, {}
    for mode in modes:
        rows = [r for r in records if r['config'] == mode]
        entries = [t for r in rows for t in r['turns']]
        successors = [t['successor'] for t in entries if 'successor' in t]
        successors += [r['failed_successor'] for r in rows if r.get('failed_successor')
                       and r['failed_successor'] not in [t.get('successor') for t in r['turns']]]
        stats_by_mode[mode] = successors
        stats.extend(successors)
        actor_tokens = sum(max(len(t['main_token_ids']), t.get('main_usage', {}).get('completion_tokens', 0))
                           for t in entries)
        probe_tokens = sum(max(len(p.get('prediction', {}).get('token_ids', [])),
                               p.get('prediction', {}).get('usage', {}).get('completion_tokens', 0))
                           for t in entries for p in t.get('probes', []))
        partial = [r['failure_evidence'] for r in rows if r.get('failure_evidence')]
        actor_tokens += sum(max(len(t.get('main_token_ids', [])),
                                t.get('usage', {}).get('completion_tokens', 0)) for t in partial)
        probe_tokens += sum(max(len(p.get('prediction', {}).get('token_ids', [])),
                                p.get('prediction', {}).get('usage', {}).get('completion_tokens', 0))
                            for t in partial for p in t.get('probes', []))
        discarded = sum(max(s.get('discarded_received_tokens', 0),
                            s.get('discarded_usage', {}).get('completion_tokens', 0)) for s in successors)
        admission = sum(max(len(s.get('admission', {}).get('token_ids', [])),
                            s.get('admission', {}).get('usage', {}).get('completion_tokens', 0))
                        for s in successors)
        costs[mode] = dict(runs=len(rows), actor_tokens=actor_tokens, probe_tokens=probe_tokens,
                           admission_tokens_lower_bound=admission,
                           discarded_received_tokens_lower_bound=discarded,
                           completion_tokens_lower_bound=actor_tokens + probe_tokens + discarded + admission,
                           d3_counters={k: sum(r['d3_counters'][k] for r in rows) for k in COUNTERS})
    report = dict(finished=len(records), expected=len(manifest['schedule']), primary_mode=primary,
                  reference_mode=reference,
                  purpose=manifest.get('purpose'),
                  batch_invariance_required=manifest.get('batch_invariance_required', True),
                  d3_enabled=manifest.get('d3_enabled', True),
                  mode_labels=manifest.get('mode_labels', {m: m for m in modes}),
                  trajectory_mismatch_policy=manifest.get('trajectory_mismatch_policy', 'stop'),
                  finished_pairs=len(pairs)+len(mismatch)+len(failed),
                  overall={m: summarize_runs([r for r in records if r['config'] == m]) for m in modes},
                  pairs=pairs, comparisons=comparisons,
                  ablations=ablation_comparisons(groups, modes, reference),
                  failed_pairs=failed, mismatched_pairs=mismatch,
                  failed_runs=[{k:r[k] for k in ('group_id', 'repeat', 'config', 'errors')} for r in records if r['errors']],
                  successor_status=dict(Counter(s['status'] for s in stats)), costs=costs,
                  successor_by_mode={mode: dict(
                      statuses=dict(Counter(s['status'] for s in stats_by_mode[mode])),
                      launched=sum(s.get('launched', False) for s in stats_by_mode[mode]),
                      adopted=sum(s.get('adopted', False) for s in stats_by_mode[mode])) for mode in modes},
                  adopted=sum(s.get('adopted', False) for s in stats),
                  mean_saved_s=statistics.mean(p['saved_s'] for p in pairs) if pairs else None,
                  speedup=sum(p['spork_s'] for p in pairs)/sum(p['successor_s'] for p in pairs) if pairs else None,
                  note='Matched error-free runs for conditional latency, not an unconditional speedup claim; '
                       'the declared turn cap may precede task completion. Overall includes all attempts, '
                       'including failures and mismatches. Cancelled received-token counts are lower bounds. '
                       'ACTION reward is not official interactive tau2 success.')
    task_splits = {t['group_id']: t['split'] for t in manifest['tasks']}
    report['splits'] = {}
    for split in ('train', 'validation', 'test'):
        subset = [p for p in pairs if task_splits[p['task']] == split]
        rows = [r for r in records if r['split'] == split]
        if not rows:
            continue
        base = sum(p['spork_s'] for p in subset)
        target = sum(p['successor_s'] for p in subset)
        report['splits'][split] = dict(
            finished_runs=len(rows), failed_runs=sum(bool(r['errors']) for r in rows),
            paired_runs=len(subset), naturally_ended_pairs=sum(p['natural_end'] for p in subset),
            mismatched_pairs=sum(task_splits[k[0]] == split for k in mismatch),
            failed_pairs=sum(task_splits[k[0]] == split for k in failed),
            outcomes_by_mode={m: summarize_runs([r for r in rows if r['config'] == m]) for m in modes},
            spork_mean_s=base/len(subset) if subset else None,
            successor_mean_s=target/len(subset) if subset else None,
            speedup=base/target if target else None,
            latency_reduction_fraction=1-target/base if base else None)
    dump(output / 'summary.json', report)
    write_summary(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default='Qwen3-4B')
    parser.add_argument('--model-path', type=Path, default=ROOT / '../../Models/Qwen3-4B')
    parser.add_argument('--model-url', default='http://127.0.0.1:8016/v1')
    parser.add_argument('--split', choices=('train', 'validation', 'test', 'all'), default='train')
    parser.add_argument('--tasks-per-domain', type=int, default=1)
    parser.add_argument('--tasks', nargs='+', help='Explicit domain:task IDs in the selected split')
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES[:2]))
    parser.add_argument('--primary-mode', choices=MODES)
    parser.add_argument('--reference-mode', choices=MODES, default='spork')
    parser.add_argument('--repetitions', type=int, default=2)
    parser.add_argument('--max-turns', type=int, default=2)
    parser.add_argument('--max-tokens', type=int, default=8192)
    parser.add_argument('--context-window', type=int, default=40960)
    parser.add_argument('--tool-floor-s', type=float, default=2.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--successor-token-budget', type=int, default=1024,
                        help='Soft received-token limit before parent confirmation; 0 disables it')
    serving = parser.add_mutually_exclusive_group()
    serving.add_argument('--non-invariant-diagnostic', action='store_true',
                        help='Bounded training-only compatibility check for backends without batch invariance')
    serving.add_argument('--non-invariant-evaluation', action='store_true',
                         help='Explicitly evaluate without batch invariance; no lossless trajectory claim')
    parser.add_argument('--d3', choices=('on', 'off'), default='on',
                        help='off disables D3 callbacks and requires a server with no token drafter')
    parser.add_argument('--trajectory-mismatch', choices=('stop', 'record'), default='stop',
                        help='record retains trajectory differences and continues the declared schedule')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--prepare-only', action='store_true')
    group.add_argument('--analyze-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    with lock(output / 'run.lock'):
        manifest = prepare(args)
        log(f'Output: {output}; {len(manifest["schedule"])} runs')
        log(f'Modes: {manifest.get("mode_labels", manifest["modes"])}; '
            f'batch invariance required={manifest.get("batch_invariance_required", True)}; '
            f'trajectory mismatch policy={manifest.get("trajectory_mismatch_policy", "stop")}')
        if args.prepare_only:
            return
        if not args.analyze_only:
            with lock(ROOT / f'results/controller_online_{urlparse(args.model_url).port or 80}.lock'):
                asyncio.run(execute(output, manifest))
        report = analyze(output, manifest)
        log(json.dumps({k:v for k,v in report.items() if k not in ('pairs', 'comparisons', 'costs')}, ensure_ascii=False))
        if report['failed_runs'] or report['mismatched_pairs']:
            log(f'Finished {report["finished"]}/{report["expected"]}; failures/differences retained; '
                'exit 2 reports result quality, not automatic retries.')
            raise SystemExit(2)


if __name__ == '__main__':
    main()
