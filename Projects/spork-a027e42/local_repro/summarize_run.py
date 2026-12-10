"""Collect effective engine settings, timestamps and primary results from the artifacts."""
import ast
import json
import re
import subprocess

from audit import HERE, ROOT, PLAN, ARMS, dump, read

reference=read(PLAN)
index={'author_commit':reference['revision'],'model':'Qwen3.5-35B-A3B',
       'server':'vLLM 0.19.1 / BF16 / TP2','task_counts':{'airline':43,'retail':112},
       'paper':{'hardware':'H20-3e x1','p95_seconds':[59.4,49.8],'reduction':1-49.8/59.4},
       'trials':{},'across_orders_4096':read(HERE/'results/comparison_combined.json')['all'],
       'matched_change_4096_to_8192':read(HERE/'results/comparison_scheduler_matched.json')['difference_in_reduction']}
settings=[('formal','logs','comparison.json'),('reverse','reverse','comparison_reverse.json'),
          ('batch8192','batch8192','comparison_batch8192.json'),('stock','stock','comparison_stock.json')]
if (HERE/'results/comparison_stock_combined.json').exists():
    settings.append(('stock_repeat','stock_repeat','comparison_stock_repeat.json'))
    index['across_orders_public_launcher'] = read(HERE/'results/comparison_stock_combined.json')['all']
if (HERE/'results/model_fingerprint.json').exists():
    weights=read(HERE/'results/model_fingerprint.json')
    index['fingerprint'] = dict(matched=weights['matched'], total=len(weights['files']), reference_commit=weights['reference_commit'])
for phase,logs,report in settings:
    result=read(HERE/'results'/report)
    monitor=[json.loads(l) for l in (HERE/logs/'monitor.jsonl').read_text().splitlines()]
    assert [r['check'] for r in monitor]==list(range(7))
    assert sum(s['baseline']+s['d1_d2'] for s in [z['completed'] for z in monitor[-1]['states'].values()])<=310
    data={'measurement':result['upstream'], 'paired_bootstrap':result['paired_stratified_bootstrap'],
          'format_checks':result['format_and_termination_checks'],
          'monitor_started_cst':monitor[0]['at'], 'last_hour_check_cst':monitor[-1]['at'], 'lanes':{}}
    for lane in ('45','67'):
        log=(HERE/logs/f'serve-{lane}.log').read_text()
        cli=ast.literal_eval(next(l.split('non-default args: ',1)[1] for l in log.splitlines() if 'non-default args: ' in l))
        core=next(l for l in log.splitlines() if 'Initializing a V1 LLM engine' in l)
        assert 'enable_prefix_caching=True' in core and 'speculative_config=None' in core and 'tensor_parallel_size=2' in core
        path=next((HERE/'results'/phase/lane).glob('tau2_*/summary.json')); shard=read(path)
        data['lanes'][lane]=dict(cli_nondefaults=cli,eval_run=shard['run'],eval_server=shard['server'],
             scheduler_budget=int(re.search(r"compile_ranges_endpoints.+?\[(\d+)\]",core)[1]),
             custom_all_reduce_disabled='disable_custom_all_reduce=True' in core,
             gpu_kv_tokens=re.search(r'GPU KV cache size: ([0-9,]+) tokens',log)[1])
    index['trials'][phase]=data
dump(HERE/'results'/'run_index.json',index)
print(f'{len(settings)} complete runs, {2*len(settings)} shard summaries, hourly monitor logs and effective server settings verified.')
