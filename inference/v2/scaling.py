"""Measure two independent V2 inference replicas on two allocated GPUs of the same node."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from .data import file_hash, lines, read_jsonl
from .models import atomic_json, lease


def read(path):
    return json.loads(path.read_text())


def split_pairs(rows, sizes):
    pairs=defaultdict(list)
    for row in rows:
        pairs[row['par']].append(row)
    if len(pairs)<2: raise ValueError('Need at least two pairs')
    loads=[0,0]
    counts=[0,0]
    split=[[],[]]
    cost={p:sum(sizes[r['grafico']]['width']*sizes[r['grafico']]['height'] for r in items)
          for p,items in pairs.items()}
    for p in sorted(pairs,key=lambda k:(-cost[k],k)):
        if {r['lado'] for r in pairs[p]}!={'A','B'}:
            raise ValueError(f'Missing side in pair {p}')
        # Bound the pair count at ceil(P/2); spread estimated pixels processed per question.
        cap=(len(pairs)+1)//2
        i=min((k for k in range(2) if counts[k]<cap),key=lambda k:loads[k])
        split[i].extend(pairs[p]);counts[i]+=1;loads[i]+=cost[p]
    return split


def load_point(directory):
    done=read(directory/'complete.json')
    raw=directory/'predictions.jsonl'
    mpath=directory/'metrics.json'
    if file_hash(raw)!=done['sha256'] or file_hash(mpath)!=done['metrics_sha256']:
        raise ValueError(f'Damaged benchmark point at {directory}')
    rows=list(read_jsonl(raw))
    by_id={r['id']:r for r in rows}
    metrics=read(mpath)
    if (len(by_id)!=len(rows) or len(rows)!=done['n'] or done['run_digest']!=metrics['run_digest']
            or metrics['mode']!='benchmark' or not metrics['parity_passed']):
        raise ValueError(f'Invalid benchmark point at {directory}')
    return by_id, metrics


def assert_equivalent(got, first, selected, expected):
    if set(got)!=expected:
        raise ValueError('Benchmark ID sets differ')
    for qid in sorted(expected):
        for key in ('parity_key','output_token_ids','input_ids_hash','response'):
            if not (got[qid][key]==first[qid][key]==selected[qid][key]):
                raise ValueError(f'Replica parity mismatch: {qid} {key}')
        if got[qid]['protocol_digest']!=selected[qid]['protocol_digest']:
            raise ValueError(f'Replica dtype/stack differs for {qid}')


def window_stats(metrics, expected, repeats):
    windows=[w for m in metrics for w in m['windows']]
    if any([w['n'] for w in m['windows']] != [n]*repeats for m,n in zip(metrics,expected)):
        raise ValueError('Each replica must finish every timed window')
    start=min(w['host_begin_s'] for w in windows)
    end=max(w['host_end_s'] for w in windows)
    if end<=start or any(w['host_end_s']<=w['host_begin_s'] for w in windows):
        raise ValueError('Invalid monotonic window')
    intervals=[(min(w['host_begin_s'] for w in m['windows']),max(w['host_end_s'] for w in m['windows'])) for m in metrics]
    union_start=max(x[0] for x in intervals)
    overlap=min(x[1] for x in intervals)-union_start
    if overlap<=0:
        raise ValueError('Workers did not run concurrently')
    total=sum(expected)*repeats
    return dict(questions_processed=total,unique_questions=sum(expected),repeat_count=repeats,
                host_begin_s=start,host_end_s=end,wall_s=end-start,throughput_questions_s=total/(end-start),
                overlap_s=overlap,first_window_start_skew_s=abs(intervals[0][0]-intervals[1][0]))


def run_pair(commands, envs, out, timeout):
    barrier=out/'barrier'
    barrier.mkdir()
    streams=[]
    workers=[]
    start=time.perf_counter()
    deadline=start+timeout
    try:
        for i,cmd in enumerate(commands):
            stream=(out/f'worker-{i}.log').open('w',encoding='utf-8')
            streams.append(stream)
            workers.append(subprocess.Popen(cmd+['--barrier-dir',str(barrier),'--barrier-rank',str(i)],
                                            env=envs[i],stdout=stream,stderr=subprocess.STDOUT,start_new_session=True))
        while not all((barrier/f'ready-{i}.json').is_file() for i in range(2)):
            if any(p.poll() is not None for p in workers):raise RuntimeError(f'A replica exited before warm-up barrier; inspect {out}')
            if time.perf_counter()>=deadline:raise TimeoutError('Warm-up barrier timed out')
            time.sleep(.05)
        release=time.perf_counter()
        atomic_json(barrier/'go.json',{'host_release_s':release})
        while any(p.poll() is None for p in workers):
            if any(p.returncode not in (None,0) for p in workers):raise RuntimeError(f'Replica failure; inspect {out}')
            if time.perf_counter()>=deadline:raise TimeoutError('Replica benchmark timed out')
            time.sleep(.05)
        if any(p.returncode!=0 for p in workers):raise RuntimeError(f'Replica failure; inspect {out}')
        return dict(processes_start_to_finish_s=time.perf_counter()-start,processes_start_to_barrier_s=release-start)
    finally:
        for p in workers:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
        for p in workers:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
        for stream in streams: stream.close()


def measure(root,campaign,slug,repeats,timeout,module):
    if Path(campaign).name!=campaign or Path(slug).name!=slug or any(v in ('','.','..') for v in (campaign,slug)):
        raise ValueError('Unsafe campaign or model key')
    gpus=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(gpus)!=2 or len(set(gpus))!=2 or any(not x.strip() for x in gpus):
        raise ValueError('Expected exactly two distinct GPUs in CUDA_VISIBLE_DEVICES')
    home=root/'runs'/campaign/slug
    bench=home/'bench'
    profile=read(bench/'profile.json')
    cfg=profile['inputs'].get('profile',profile['inputs'])
    if cfg['gpus']!=1 or cfg.get('cpu_offload_gib',0):
        raise ValueError('This benchmark expects a single-GPU resident model in each replica')
    point=bench/f"batch-{profile['selected']['batch_size']:03d}"
    native=bench/'native-reference' if cfg['dtype']!='auto' or cfg.get('attention') else bench/'batch-001'
    serial,serial_metrics=load_point(native)
    previous,prior_metrics=load_point(point)
    rows=list(read_jsonl(root/'data/benchmark.jsonl'))
    expected={r['id'] for r in rows}
    if expected!=set(serial) or expected!=set(previous):
        raise ValueError('Single-GPU references do not cover the entire benchmark')
    assert_equivalent(previous,serial,previous,expected)
    dataset=read(root/'data/manifest.json')
    if file_hash(root/'data/benchmark.jsonl')!=dataset['files']['benchmark.jsonl']:
        raise ValueError('Benchmark input digest does not match frozen dataset')
    split=split_pairs(rows,read(root/'data/images.json'))
    out=home/'scaling'/'replicas-02'/('job-'+str(os.environ.get('SLURM_JOB_ID',time.time_ns())))
    out.mkdir(parents=True,exist_ok=False)
    with lease(root,cfg['repo_id']) as snapshot:
        if snapshot['revision']!=cfg['revision']: raise ValueError('Revision differs from single-GPU calibration')
        cmd_prefix=[sys.executable,'-m',module,'--mode','benchmark','--model-id',cfg['repo_id'],
                    '--revision',snapshot['revision'],'--snapshot',str(root/snapshot['snapshot']),
                    '--images',str(root/'data/images'),'--dtype',cfg['dtype'],'--max-new-tokens',str(cfg['max_new_tokens']),
                    '--max-batch-tokens',str(cfg['max_batch_tokens']),'--reference',str(native/'predictions.jsonl'),
                    '--batch-size',str(profile['selected']['batch_size']),'--repeats',str(repeats)]
        if cfg.get('attention'):cmd_prefix.extend(['--attention',cfg['attention']])
        if cfg.get('trust_remote_code'):cmd_prefix.append('--trust-remote-code')
        envs=[]
        commands=[]
        for rank in (0,1):
            path=out/f'input-{rank}.jsonl'
            lines(path,split[rank])
            commands.append(cmd_prefix+['--items',str(path),'--out',str(out/f'rank-{rank}')])
            envs.append(dict(os.environ,CUDA_VISIBLE_DEVICES=gpus[rank],
                             OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', str(max(1,int(os.getenv('SLURM_CPUS_PER_TASK','2'))//2)))))
        clock=run_pair(commands,envs,out,timeout)
    got={}
    metrics=[]
    for i in range(2):
        part,m=load_point(out/f'rank-{i}')
        if set(part)!={r['id'] for r in split[i]} or set(part)&set(got):
            raise ValueError(f'Invalid coverage in rank {i}')
        if (m['resources']['gpus']!=prior_metrics['resources']['gpus'] or
                m['resources']['vram_bytes']!=prior_metrics['resources']['vram_bytes']):
            raise ValueError('Replica GPUs differ from single-GPU reference hardware')
        got.update(part);metrics.append(m)
    assert_equivalent(got,serial,previous,expected)
    measured=window_stats(metrics,[len(x) for x in split],repeats)
    rate=measured['throughput_questions_s']
    one=prior_metrics['throughput_questions_s']
    if not one:raise ValueError('Missing one-GPU reference throughput')
    report=dict(model_id=cfg['repo_id'],revision=cfg['revision'],dataset_sha256=dataset['dataset_sha256'],
                host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'),logical_devices=gpus,
                worker_module=module,controller_sha256=file_hash(__file__),profile_sha256=file_hash(bench/'profile.json'),
                benchmark_sha256=dataset['files']['benchmark.jsonl'],repeats=repeats,
                questions_per_replica=[len(p) for p in split],pairs_per_replica=[len({r['par'] for r in p}) for p in split],
                selected_batch=profile['selected']['batch_size'],serial_batch1_rate=serial_metrics['throughput_questions_s'],
                selected_one_gpu_rate=one,measured_two_gpu_rate=rate,selected_speedup=rate/one,
                parallel_efficiency=rate/(2*one),projection_58607_wall_inference_s=58607/rate,
                verified_ids=len(got),input_and_output_tokens_match=True,window=measured,
                replica_peak_reserved_bytes=[m['peak_reserved_bytes'] for m in metrics],replica_load_s=[m['load_s'] for m in metrics],
                replica_warmup_s=[m['warmup_s'] for m in metrics],**clock)
    atomic_json(out/'scaling.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--campaign',required=True)
    p.add_argument('--model',required=True);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--timeout',type=int,default=13800)
    p.add_argument('--worker-module',default='v2.worker')
    a=p.parse_args()
    if min(a.repeats,a.timeout)<1:p.error('Positive repeats and timeout required')
    os.chdir(a.root)
    from .telemetry import monitor
    with monitor():
        measure(Path.cwd(),a.campaign,a.model,a.repeats,a.timeout,a.worker_module)


if __name__=='__main__':
    main()
