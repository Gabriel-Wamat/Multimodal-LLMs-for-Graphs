"""Build an evidence-based capacity report and export isolated technical calibration samples."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import time
from shutil import rmtree
from tempfile import mkdtemp, NamedTemporaryFile

from .data import file_hash, read_jsonl, serial
from .models import atomic_json, manifest_path
from .scaling import assert_equivalent, load_point, window_stats


DEFAULT_CAMPAIGNS=['apuana-pilot-01','apuana-gemma-pilot-01']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def qtile(values,p):
    vals=sorted(values)
    return vals[max(0,math.ceil(p*len(vals))-1)]


def latency(rows):
    by_graph=defaultdict(list)
    for row in rows.values():
        by_graph[row['grafico']].append(row)
    graph_seconds=[max(r['completed_s'] for r in group)-min(r['admitted_s'] for r in group)
                   for group in by_graph.values()]
    question_seconds=[r['latency_s'] for r in rows.values()]
    return {name:{'p50':qtile(v,.5),'p95':qtile(v,.95)} for name,v in
            [('pergunta_s',question_seconds),('grafico_s',graph_seconds)]}


class PartiallyPersistedWindow(ValueError):
    """A resumed benchmark measured generation for IDs already in its journal."""


def verify_persisted_attempt(directory, rows, n):
    directory=Path(directory)
    receipt=read(directory/'complete.json')
    attempt=receipt.get('attempt')
    if not attempt:
        raise ValueError('Missing receipt for the first persisted benchmark window')
    # A resumed benchmark reruns every ID but only appends previously missing IDs.
    if rows is None:
        if set(directory.glob('attempt-*.json'))=={directory/f'attempt-{attempt}.json'}:
            return
        journal=directory/'predictions.jsonl'
        if file_hash(journal)!=receipt['sha256']:
            raise ValueError('Damaged benchmark journal')
        rows={r['id']:r for r in read_jsonl(journal)}
    if len(rows)!=n or not all(r.get('attempt') for r in rows.values()):
        raise ValueError('Invalid attempt provenance in the benchmark journal')
    if any(r['attempt']!=attempt for r in rows.values()):
        raise PartiallyPersistedWindow('The measured first pass did not persist every benchmark ID')


def persisted_window_rate(metrics, *, directory=None, rows=None):
    """Questions/s for a complete, measured benchmark pass that journals its outputs."""
    windows = metrics.get('windows') or []
    if metrics.get('mode') != 'benchmark' or metrics.get('parity_passed') is not True or not windows:
        raise ValueError('A successful benchmark with measured windows is required')
    first = windows[0]
    n, elapsed = first.get('n'), first.get('elapsed_s')
    if (first.get('repeat') != 0 or type(n) is not int or n <= 0 or n != metrics.get('n')
            or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0):
        raise ValueError('Incomplete or invalid first persisted benchmark window')
    if 'attempt_windows_s' in first:
        # The native ZeRO benchmark accumulates journalled attempt durations across resumptions.
        attempts = first['attempt_windows_s']
        if (not isinstance(attempts, dict) or not attempts
                or not all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in attempts.values())):
            raise ValueError('Invalid persisted attempt durations')
        measured = sum(attempts.values())
    elif 'host_begin_s' in first and 'host_end_s' in first:
        # The frozen HF worker writes and fsyncs the incremental journal on repeat zero.
        begin,end=first['host_begin_s'],first['host_end_s']
        if not all(type(t) in (int, float) and math.isfinite(t) for t in (begin,end)):
            raise ValueError('Invalid persisted window clocks')
        measured = end - begin
    else:
        raise ValueError('This benchmark has no measured window with incremental journal persistence')
    if not math.isclose(measured, elapsed, rel_tol=1e-8):
        raise ValueError('Persisted window differs from its recorded clock')
    if directory is not None and 'attempt_windows_s' not in first:
        verify_persisted_attempt(directory,rows,n)
    return n / elapsed


def production_rate(profile, metrics, directory, *, rows=None):
    """Return the best measured rate and the scope of its disk-write evidence."""
    if profile.get('distributed_profile_sha256'):
        # The PP/TP vLLM runner publishes its raw answers after the timed generation pass.
        if metrics.get('mode')!='benchmark' or metrics.get('parity_passed') is not True:
            raise ValueError('A successful distributed benchmark is required')
        source='distributed_benchmark_without_journal_io'
    else:
        try:
            return persisted_window_rate(metrics,directory=directory,rows=rows),'persisted_benchmark_window'
        except PartiallyPersistedWindow:
            source='generation_windows_without_full_journal'
    rate=metrics.get('throughput_questions_s')
    if type(rate) not in (int,float) or not math.isfinite(rate) or rate<=0:
        raise ValueError('Missing aggregate benchmark throughput')
    return rate,source


def projection(count,shards,load,warm,rate,k):
    service=count/rate
    waves=(shards+k-1)//k
    setup=waves*(load+warm)
    return dict(replicas=k,shards=shards,waves=waves,throughput_questions_s=rate,
                inference_s=service,load_and_warmup_per_wave_s=load+warm,load_and_warmup_s=setup,
                total_compute_wall_s=service+setup,setup_fraction=setup/(service+setup))


def pinned_dataset(root):
    ds=read(root/'data/manifest.json')
    for key in ('catalog.json','benchmark.jsonl'):
        if file_hash(root/'data'/key)!=ds['files'][key]:
            raise ValueError(f'Input was modified: {key}')
    rows=list(read_jsonl(root/'data/benchmark.jsonl'))
    ids={r['id'] for r in rows}
    if len(rows)!=len(ids) or len(rows)!=ds['benchmark_questions']:
        raise ValueError('Incomplete benchmark')
    reg=read(root/'manifests/registry.json')
    if ds['files']['catalog.json']!=reg['catalog_sha256']:
        raise ValueError('Registry and dataset catalogs differ')
    catalog=read(root/'data/catalog.json')
    return ds,ids,reg,catalog


def rejected_points(bench,native):
    rejected=[]
    for path in sorted(bench.glob('batch-*/metrics.json')):
        m=read(path)
        if m.get('parity_passed') is not False:continue
        run=read(path.with_name('run.json'))
        if m.get('mode')!='benchmark' or run['run_digest']!=m['run_digest']:
            raise ValueError(f'Unexpected rejected point metadata {path}')
        ids=set(m['mismatching_ids'])
        if not ids or not ids<=native.keys():
            raise ValueError(f'Invalid mismatch list {path}')
        rejected.append(dict(batch_size=m['batch_size'],n_mismatches=len(ids),ids_sha256=sha256(serial(sorted(ids)).encode()).hexdigest(),
                             metrics_sha256=file_hash(path)))
    return rejected


def scaling_points(root,home,profile_path,ds,serial_rows,selected_rows,selected_metrics):
    outcomes=[]
    for path in sorted(home.glob('scaling/replicas-02/job-*/scaling.json')):
        report=read(path)
        if report['revision']!=next(iter(selected_rows.values()))['revision'] or report['profile_sha256']!=file_hash(profile_path):
            continue
        if report['benchmark_sha256']!=ds['files']['benchmark.jsonl'] or not report['input_and_output_tokens_match']:
            raise ValueError(f'Mismatched scaling evidence {path}')
        merged={}
        metrics=[]
        both_persisted=True
        for rank in (0,1):
            rows,m=load_point(path.parent/f'rank-{rank}')
            if set(rows)&set(merged): raise ValueError('Overlapping DP partitions')
            if m['resources']['gpus']!=selected_metrics['resources']['gpus'] or m['resources']['vram_bytes']!=selected_metrics['resources']['vram_bytes']:
                raise ValueError('Two-replica hardware differs from the calibrated hardware')
            try:
                persisted_window_rate(m,directory=path.parent/f'rank-{rank}',rows=rows)
            except PartiallyPersistedWindow:
                both_persisted=False
            merged.update(rows);metrics.append(m)
        assert_equivalent(merged,serial_rows,selected_rows,set(selected_rows))
        win=window_stats(metrics,[m['n'] for m in metrics],report['repeats'])
        if not math.isclose(win['throughput_questions_s'],report['measured_two_gpu_rate'],rel_tol=1e-8):
            raise ValueError(f'Scaling rate differs from verified windows: {path}')
        first_only = [{'windows': [replica['windows'][0]]} for replica in metrics]
        persisted = window_stats(first_only, [replica['n'] for replica in metrics], 1)['throughput_questions_s'] if both_persisted else None
        setup=max(a+b for a,b in zip(report['replica_load_s'],report['replica_warmup_s']))
        outcomes.append(dict(source=str(path.relative_to(root)),job=report['job'],rate=win['throughput_questions_s'],
                             n=win['unique_questions'],persisted_throughput_questions_s=persisted,
                             parallel_efficiency=win['throughput_questions_s']/(2*selected_metrics['throughput_questions_s']),
                             simultaneous_setup_s=setup,wall_with_startup_s=report['processes_start_to_finish_s'],
                             sha256=file_hash(path)))
    return outcomes


def host_memory(root, predictions):
    jobs={str(r['job']) for r in predictions.values() if r.get('job') and str(r['job']).isdigit()}
    peaks=[]
    for job in sorted(jobs):
        for path in (root/'logs/telemetry').glob(f'{job}-*.jsonl'):
            with path.open(encoding='utf-8') as f:
                first=f.readline()
                if not first or str(json.loads(first).get('job_id'))!=job:continue
                maximum=0
                for line in f:
                    row=json.loads(line)
                    mem=row.get('memory',{})
                    if row.get('event')=='sample' and mem.get('scope')=='job':
                        maximum=max(maximum,mem.get('peak_bytes') or mem.get('current_bytes') or 0)
            if maximum:
                peaks.append({'job':job,'peak_bytes':maximum,'source':str(path.relative_to(root))})
    return peaks


def measurement(root,home,model,ds,ids):
    path=home/'bench/profile.json'
    if not path.is_file():return None
    profile=read(path)
    batch=profile['selected']['batch_size']
    point=home/'bench'/f'batch-{batch:03d}'
    rows,m=load_point(point)
    run=read(point/'run.json')
    signature=profile['inputs']
    if (signature['dataset_sha256']!=ds['dataset_sha256'] or run['items_sha256']!=ds['files']['benchmark.jsonl'] or
            run['run_digest']!=m['run_digest'] or set(rows)!=ids or m['n']!=len(ids) or run['mode']!='benchmark'):
        raise ValueError(f'Wrong calibration input, cardinality, or manifest in {point}')
    cfg=signature['profile']
    if cfg['repo_id']!=model['repo_id'] or cfg['revision']!=model['revision'] or any(
            v['revision']!=cfg['revision'] or v['model_id']!=cfg['repo_id'] or v['protocol_digest']!=run['protocol_digest']
            for v in rows.values()):
        raise ValueError(f'Wrong model, revision, or protocol in {point}')
    native=home/'bench'/('native-reference' if cfg['dtype']!='auto' or cfg.get('attention') else 'batch-001')
    golden,_=load_point(native)
    assert_equivalent(rows,golden,rows,ids)
    wins=m['windows']
    if not wins or any(w['n']!=len(ids) or w['elapsed_s']<=0 for w in wins):raise ValueError(f'Incomplete timing windows in {point}')
    throughput=sum(w['n'] for w in wins)/sum(w['elapsed_s'] for w in wins)
    if (not math.isclose(throughput,m['throughput_questions_s'],rel_tol=1e-8) or
            not math.isclose(throughput,profile['selected']['rate'],rel_tol=1e-8)):
        raise ValueError(f'Unverified selected throughput at {point}')
    n=ds['questions']
    shards=ds['shards']
    rate,source=production_rate(profile,m,point,rows=rows)
    includes_persistence=source=='persisted_benchmark_window'
    persisted=rate if includes_persistence else None
    projections=[dict(projection(n,shards,m['load_s'],m['warmup_s'],rate,1),rate_source=source)]
    scale=scaling_points(root,home,path,ds,golden,rows,m)
    durable_scale=[s for s in scale if s['persisted_throughput_questions_s'] is not None]
    if durable_scale:
        # Stable policy across reruns: pool complete samples for the same token-equivalent profile.
        total=sum(s['n'] for s in durable_scale)
        two=total/sum(s['n']/s['persisted_throughput_questions_s'] for s in durable_scale)
        max_setup=max(s['simultaneous_setup_s'] for s in durable_scale)
        projections.append(dict(projection(n,shards,max_setup,0,two,2),rate_source='persisted_benchmark_window'))
    best=min(projections,key=lambda x:x['total_compute_wall_s'])
    jbytes=(point/'predictions.jsonl').stat().st_size
    basemodel=manifest_path(root,model['repo_id'])
    fetched=read(basemodel) if basemodel.exists() else {}
    overhead=best['load_and_warmup_per_wave_s']
    maxwaves=math.floor(best['inference_s']/(9*overhead)) if overhead else shards
    proposed=min(shards,max(best['replicas'],maxwaves*best['replicas']))
    metric=dict(campaign=home.parent.name,source=str(point.relative_to(root)),profile_sha256=file_hash(path),
                selected_metrics_sha256=file_hash(point/'metrics.json'),selected_journal_sha256=file_hash(point/'predictions.jsonl'),
                protocol_digest=m['protocol_digest'],selected_batch=batch,hardware=m['resources'],throughput_questions_s=throughput,
                persisted_throughput_questions_s=persisted,
                timed_questions_including_repeats=sum(w['n'] for w in wins),total_timed_window_s=sum(w['elapsed_s'] for w in wins),
                per_repeat_rate=[w['n']/w['elapsed_s'] for w in wins],repeats=len(wins),
                benchmark_unique_questions=len(ids),latencies_first_repeat=latency(rows),
                peak_pytorch_reserved_bytes=m['peak_reserved_bytes'],peak_pytorch_allocated_bytes=m['peak_allocated_bytes'],
                load_s=m['load_s'],warmup_s=m['warmup_s'],rejected_batches=rejected_points(home/'bench',golden),
                estimates=projections,recommended_replicas=best['replicas'],two_replica_samples=scale,
                projections_include=['forward generation','decode','load and warm-up per shard']+(['incremental journal writes'] if includes_persistence else []),
                unmeasured_costs=['Slurm queue','retry','CPU consolidation','new download unless separately measured','node contention'],
                nfs_journal_sample_bytes=jbytes,est_production_jsonl_bytes=math.ceil(n*jbytes/len(ids)),
                est_consolidated_jsonl_bytes=math.ceil(n*sum(len(serial(row).encode())+1 for row in rows.values())/len(ids)),
                job_cgroup_memory=host_memory(root,rows),
                validated_weight_bytes=fetched.get('bytes') if fetched.get('revision')==model['revision'] else None,
                download_verify_s=fetched.get('fetch_verify_seconds') if fetched.get('revision')==model['revision'] else None,
                acquisition_phases_s={k:fetched.get(k) for k in ("metadata_s","transfer_s","verify_s")} if fetched.get('revision')==model['revision'] else {},
                candidate_shards_if_replanned=proposed,shard_note='Replan only before acquiring production IDs; target at most 10% of projected time to reload and warm-up, subject to per-shard walltime and disk budget.')
    base_export=root/'reports/calibracao'/model['slug']/model['revision']/m['protocol_digest']
    export=base_export/metric['profile_sha256']
    if not (export/'manifest.json').exists() and (base_export/'manifest.json').is_file():
        if read(base_export/'manifest.json').get('journal_sha256')==metric['selected_journal_sha256']:
            export=base_export
    if (export/'manifest.json').is_file():
        proof=read(export/'manifest.json')
        if proof['journal_sha256']!=metric['selected_journal_sha256'] or proof['parquet_sha256']!=file_hash(export/'calibration.parquet'):
            raise ValueError('Corrupt or stale calibration Parquet')
        factor=n/len(rows)
        metric['parquet_calibration_io']=dict(calibration_parquet_bytes=proof['parquet_bytes'],
            projected_bytes_same_schema=math.ceil(factor*proof['parquet_bytes']),
            projected_write_s_same_schema=(factor*proof['write_s'] if 'write_s' in proof else None),
            projected_read_s_same_schema=(factor*proof['read_s'] if 'read_s' in proof else None),
            location=proof.get('location'),note='Application elapsed including Arrow conversion and filesystem cache; production adds scoring columns.')
    return metric


def materialize(root,campaigns):
    ds,ids,reg,catalog=pinned_dataset(root)
    rows=[]
    for c in catalog:
        pin=reg['models'].get(c['slug'],{})
        record=dict(**c,revision=pin.get('revision'),pin_state=pin.get('state','missing'),pin_error=pin.get('error'),
                    ram_requirement_source='unspecified in workbook',gpu_estimate_source='workbook',
                    calibration=None,additional_profiles=[],notes=[])
        estimates=list(map(int,re.findall(r'\d+',c['gpu_estimate'])))
        if estimates and estimates[0]>4:
            record['notes'].append('Planilha solicita mais de quatro GPUs. Necessita alocação aprovada com GPUs e VRAM suficientes para a revisão completa.')
        for campaign in campaigns:
            val=measurement(root,root/'runs'/campaign/c['slug'],record,ds,ids)
            if not val:continue
            if record['calibration'] is None:record['calibration']=val
            else:record['additional_profiles'].append(val)
        rows.append(record)
    return dict(dataset_sha256=ds['dataset_sha256'],manifest_sha256=file_hash(root/'data/manifest.json'),
                catalog_sha256=reg['catalog_sha256'],benchmark_sha256=ds['files']['benchmark.jsonl'],models=rows,
                campaigns=campaigns,questions=ds['questions'],shards=ds['shards'],
                estimated_input_weight_gb_all=sum(m['weights_gb'] for m in catalog),calibrated=sum(r['calibration'] is not None for r in rows))


def display_report(data):
    models=data['models']
    measured=[r for r in models if r['calibration']]
    def num(value,d=2):return f'{value:.{d}f}'.replace('.',',')
    txt=['# Dimensionamento da inferência V2','',f"Perfis com resultados validados: **{len(measured)} de {len(models)} modelos**. A campanha tem {data['questions']:,} perguntas por modelo e {data['shards']} shards por checkpoint.".replace('58,607','58.607'),
         '', 'Quando há uma janela completa com gravação incremental, a projeção usa sua taxa e soma a carga e o aquecimento de cada onda de shards. Fila, falhas, download e consolidação devem ser orçados separadamente. As projeções se referem ao hardware e à distribuição de entradas da calibração.', '']
    if measured:
        txt+=['## Benchmarks medidos','','| Modelo | Hardware | Batch | Perguntas × repetições | Taxa agregada (perg./s) | Com persistência (perg./s) | Pergunta, admissão → conclusão p50/p95 (s) | Gráfico, primeira admissão → última conclusão p50/p95 (s) | Pico VRAM¹ (GiB) |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in measured:
            m=row['calibration'];q=m['latencies_first_repeat']['pergunta_s'];g=m['latencies_first_repeat']['grafico_s']
            persisted=m['persisted_throughput_questions_s']
            measured_rate=num(persisted) if persisted is not None else 'sem medição'
            txt.append(f"| {row['model']} | {', '.join(m['hardware']['gpus'])} | {m['selected_batch']} | {m['benchmark_unique_questions']} × {m['repeats']} | {num(m['throughput_questions_s'])} | {measured_rate} | {num(q['p50'])}/{num(q['p95'])} | {num(g['p50'])}/{num(g['p95'])} | {num(m['peak_pytorch_reserved_bytes']/2**30)} |")
        txt+=['','¹ Pico reservado pelo PyTorch. A taxa agregada divide o total de execuções de perguntas pela soma dos tempos das repetições completas da mesma amostra. Os percentis usam a primeira repetição. A latência de cada pergunta começa na admissão e pode incluir processamento da anterior, pois o worker prepara o lote seguinte em paralelo.',
              '', 'No worker Transformers de um nó, a primeira janela inclui preparação de entrada, geração, decodificação, gravação e sincronização do JSONL a cada lote. As seguintes repetem o processamento e conferem os tokens. A taxa com persistência usa a primeira janela com o journal integral. No benchmark nativo ZeRO, cada repetição grava seu próprio journal.',
              '', '| Modelo | Réplicas | Carga + warm-up por onda (s) | Overhead dos shards (min) | Inferência + overhead (h) | JSONL bruto projetado (MiB) |','|---|---:|---:|---:|---:|---:|']
        for row in measured:
            m=row['calibration']
            for p in m['estimates']:
                txt.append(f"| {row['model']} | {p['replicas']} | {num(p['load_and_warmup_per_wave_s'])} | {num(p['load_and_warmup_s']/60)} | {num(p['total_compute_wall_s']/3600)} | {num(m['est_production_jsonl_bytes']/2**20,1)} |")
        if any(r['calibration']['persisted_throughput_questions_s'] is None for r in measured):
            txt+=['','Perfis sem taxa com persistência integral usam a taxa agregada. A primeira janela pode ter gravado apenas parte da amostra após retomada. No backend vLLM distribuído, o journal é publicado após a janela cronometrada. Nesses casos o custo de gravação integral continua pendente.']
        txt+=['','O orçamento de NFS precisa também comportar o JSONL consolidado, Parquet, arquivos temporários e pesos simultâneos. Os tamanhos de JSONL usam os bytes por pergunta da amostra. O JSON detalha as parcelas de tempo, a configuração e as hashes de origem.','']
        for row in measured:
            m=row['calibration']
            if m['rejected_batches']:
                msg=', '.join(f"batch {r['batch_size']} ({r['n_mismatches']} IDs divergentes)" for r in m['rejected_batches'])
                txt+= [f"- **{row['model']}**. Rejeitados por paridade: {msg}."]
            if m['two_replica_samples']:
                t=m['two_replica_samples'][0]
                two_persisted=t['persisted_throughput_questions_s']
                scope=f"{num(two_persisted)} perguntas/s com persistência" if two_persisted is not None else 'gravação integral sem medição'
                txt+=[f"- **{row['model']}**. Ensaio simultâneo de duas GPUs com {num(t['rate'])} perguntas/s agregadas e {scope}. Eficiência paralela da taxa agregada de {num(100*t['parallel_efficiency'],1)}%."]
            samples=m.get('job_cgroup_memory',[])
            if samples:
                txt+=[f"- **{row['model']}**. Pico de RAM do job observado pelo cgroup: {num(max(v['peak_bytes'] for v in samples)/2**30)} GiB."]
            io=m.get('parquet_calibration_io')
            if io and io['projected_write_s_same_schema'] is not None:
                txt+=[f"- **{row['model']}**. Mantido o esquema de calibração, projeção do Parquet: {num(io['projected_bytes_same_schema']/2**20,1)} MiB, {num(io['projected_write_s_same_schema'])} s para escrever e sincronizar, {num(io['projected_read_s_same_schema'])} s para reler. A consolidação científica inclui colunas e cálculos adicionais."]
            if m['candidate_shards_if_replanned']<data['shards']:
                txt+=[f"- **{row['model']}**. Avaliar {m['candidate_shards_if_replanned']} shards antes de iniciar a produção para reduzir a parcela de recarga, verificando previamente o walltime por shard."]
        txt+=['']
    txt+=['## Inventário por etapa','', '| Etapa | Modelo | Pesos (GB) | Estimativa de GPU da planilha | Estado da calibração |','|---:|---|---:|---|---|']
    for row in sorted(models,key=lambda r:(r['stage'],r['weights_gb'])):
        state='perfil medido' if row['calibration'] else 'sem medição'
        if row['pin_state']!='pinned':state+='; acesso ou metadados pendentes'
        if row['notes']:state+='; excede quatro GPUs'
        txt.append(f"| {row['stage']} | {row['model']} | {num(row['weights_gb'],1)} | {row['gpu_estimate']} | {state} |")
    txt+=['','A planilha estima a classe de GPU e seus pesos. O requisito mínimo de RAM de host precisa de medição por perfil. Para os checkpoints que excedem quatro GPUs, a execução depende de uma alocação aprovada que comporte integralmente os pesos e o runtime nas GPUs.','']
    return '\n'.join(txt)


def export_calibration(root,data):
    import pyarrow as pa
    import pyarrow.parquet as pq
    result=[]
    base=root/'reports/calibracao'
    base.mkdir(parents=True,exist_ok=True)
    for row in data['models']:
        m=row['calibration']
        if not m:continue
        raw=root/m['source']/'predictions.jsonl'
        parent=base/row['slug']/row['revision']/m['protocol_digest']
        dest=parent/m['profile_sha256']
        if (parent/'manifest.json').is_file() and read(parent/'manifest.json').get('journal_sha256')==m['selected_journal_sha256']:
            dest=parent
        manifest=dest/'manifest.json'
        if dest.exists():
            proof=read(manifest)
            if proof['journal_sha256']!=m['selected_journal_sha256'] or file_hash(dest/'calibration.parquet')!=proof['parquet_sha256']:
                raise ValueError(f'Existing calibration export differs: {dest}')
            result.append(proof);continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        stage=Path(mkdtemp(prefix='.parquet-',dir=dest.parent))
        try:
            records=list(read_jsonl(raw))
            sample=[dict(id=r['id'],grafico=r['grafico'],response=r['response'],raw_json=serial(r)) for r in records]
            t0=time.perf_counter()
            pq.write_table(pa.Table.from_pylist(sample),stage/'calibration.parquet',compression='zstd')
            with (stage/'calibration.parquet').open('rb') as destfile: os.fsync(destfile.fileno())
            t1=time.perf_counter()
            recovered=pq.read_table(stage/'calibration.parquet').to_pylist()
            t2=time.perf_counter()
            if recovered!=sample or len(recovered)!=m['benchmark_unique_questions'] or file_hash(raw)!=m['selected_journal_sha256']:
                raise ValueError('Calibration Parquet roundtrip mismatch')
            proof=dict(kind='calibration_only',model=row['model'],repo_id=row['repo_id'],revision=row['revision'],protocol_digest=m['protocol_digest'],
                       n=len(records),source=m['source'],journal_sha256=m['selected_journal_sha256'],parquet_sha256=file_hash(stage/'calibration.parquet'),
                       parquet_bytes=(stage/'calibration.parquet').stat().st_size,pyarrow=pa.__version__,
                       write_s=t1-t0,read_s=t2-t1,location=str(base))
            atomic_json(stage/'manifest.json',proof)
            stage.rename(dest)
            result.append(proof)
        finally:
            if stage.exists():rmtree(stage)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['report','export-calibration'])
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--campaign',action='append',help='Names in priority order; first validated run for each checkpoint is primary')
    a=parser.parse_args()
    root=a.root.resolve()
    discovered=sorted(p.name for p in (root/'runs').glob('*') if p.is_dir())
    camps=list(dict.fromkeys(a.campaign or [*DEFAULT_CAMPAIGNS,*discovered]))
    if any(c in ('','.','..') or Path(c).name!=c for c in camps):parser.error('Unsafe campaign path')
    report=materialize(root,camps)
    if a.action=='export-calibration':
        print(json.dumps(export_calibration(root,report),ensure_ascii=False));return
    out=root/'reports'
    atomic_json(out/'capacidade.json',report)
    with NamedTemporaryFile(dir=out,mode='w',encoding='utf-8',delete=False) as f:
        f.write(display_report(report));f.flush();os.fsync(f.fileno())
    os.replace(f.name,out/'capacidade.md')
    print(f"{report['calibrated']}/{len(report['models'])} perfis medidos; {out/'capacidade.md'}")


if __name__=='__main__':
    main()
