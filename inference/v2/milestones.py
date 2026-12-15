"""Audit V2 production completions and prepare, without sending, the four-model reports."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import file_hash, read_jsonl, serial, XLS_HASH, ZIP_HASH
from .models import atomic_json, lock, read
from .storage import check_marker, grade, SCORER


TARGETS = (*range(4,37,4),37)
EXPECTED_N = 58607
EXPECTED_MODELS = 37
RESULT_FILES = ('complete.json','metrics.json','provenance.json','predictions.jsonl','predictions.parquet')


def utc():
    return datetime.now(timezone.utc).isoformat()


def file_stats(paths):
    values=[]
    for path in paths:
        stat=path.stat()
        values.append([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns])
    return values


def frozen_inputs(root):
    ds=read(root/'data/manifest.json')
    cat_path=root/'data/catalog.json'
    registry=read(root/'manifests/registry.json')
    if (ds.get('questions'),ds.get('models'),ds.get('dataset_sha256'),ds.get('workbook_sha256')) != (EXPECTED_N,EXPECTED_MODELS,ZIP_HASH,XLS_HASH):
        raise ValueError('Expected the approved V2 corpus and catalog')
    if file_hash(cat_path)!=ds['files']['catalog.json'] or registry['catalog_sha256']!=ds['files']['catalog.json']:
        raise ValueError('Registry/catalog mismatch')
    cat={r['slug']:r for r in read(cat_path)}
    if len(cat)!=EXPECTED_MODELS or set(registry['models'])-set(cat):raise ValueError('Invalid checkpoint catalog')
    return ds,cat,registry['models']


def load_labels(root,ds):
    p=root/'data/evaluation/answers.jsonl'
    if file_hash(p)!=ds['files']['evaluation/answers.jsonl']:raise ValueError('Frozen answer key changed')
    result={r['id']:r for r in read_jsonl(p)}
    if len(result)!=EXPECTED_N:raise ValueError('Answer key ID count differs')
    return result


def profile_files(final):
    bench=final.parent/'bench'
    path=bench/'profile.json'
    profile=read(path)
    batch=profile['selected']['batch_size']
    if not isinstance(batch,int) or batch<1:raise ValueError('Invalid benchmark batch')
    point=bench/f'batch-{batch:03d}'
    return profile,[path,point/'metrics.json',point/'complete.json']


def audit(final,entry,pin,ds,labels):
    import pyarrow.parquet as pq
    slug=entry['slug']
    mark=check_marker(final,slug)
    n=len(labels)
    if not pin or pin['state']!='pinned' or (mark['repo_id'],mark['revision'],mark['dataset_sha256'],mark['workbook_sha256'],mark['n'])!=(entry['repo_id'],pin['revision'],ds['dataset_sha256'],ds['workbook_sha256'],n):
        raise ValueError('Marker disagrees with pinned input, checkpoint, or question count')
    protocol=mark['protocol_digest']
    prof,files=profile_files(final)
    if prof['inputs']['dataset_sha256']!=ds['dataset_sha256'] or prof['inputs']['profile']['revision']!=pin['revision'] or prof['inputs']['profile']['repo_id']!=entry['repo_id']:
        raise ValueError('Foreign selected profile')
    perf=read(files[1]);proof=read(files[2])
    if (not perf['parity_passed'] or not perf['throughput_questions_s'] or proof['run_digest']!=perf['run_digest']
            or proof['metrics_sha256']!=file_hash(files[1]) or perf['protocol_digest']!=protocol):
        raise ValueError('Protocol differs from selected reference profile')
    prov=read(final/'provenance.json')
    valid_shards={v for k,v in ds['files'].items() if k.startswith('shards/')}
    runs=set()
    seen_shards=set()
    for record in prov:
        run=record['run']
        if (run['mode']!='production' or run['protocol_digest']!=protocol or run['items_sha256'] not in valid_shards
                or record['complete']['run_digest']!=run['run_digest'] or record['metrics']['protocol_digest']!=protocol
                or record['metrics']['run_digest']!=run['run_digest']):
            raise ValueError('Foreign or incomplete production provenance')
        runs.add(run['run_digest']);seen_shards.add(run['items_sha256'])
    if not runs or valid_shards!=seen_shards:raise ValueError('Production shard provenance is incomplete')
    seen=set()
    scored=0
    paired=defaultdict(list)
    cols=['id','grafico','response','raw_json','revision','protocol_digest','model_id','correct','resposta_esperada']
    with (final/'predictions.jsonl').open(encoding='utf-8') as f:
        for batch in pq.ParquetFile(final/'predictions.parquet').iter_batches(batch_size=1024,columns=cols):
            for record in batch.to_pylist():
                raw=f.readline()
                if raw.rstrip('\r\n')!=record['raw_json']:raise ValueError('JSONL/Parquet roundtrip mismatch')
                pred=json.loads(raw)
                qid=pred['id'];label=labels.get(qid)
                if qid in seen or not label:raise ValueError(f'Unexpected or duplicate production ID {qid}')
                if (pred['run_digest'] not in runs or pred.get('status')!='ok' or pred['model_id']!=mark['repo_id']
                        or pred['protocol_digest']!=protocol or pred['revision']!=mark['revision']
                        or pred['grafico']!=label['grafico'] or not isinstance(pred['response'],str)
                        or record['resposta_esperada']!=label['resposta']
                        or any(record[k]!=pred[k] for k in ('id','grafico','response','revision','protocol_digest','model_id'))):
                    raise ValueError(f'Foreign or incomplete prediction: {qid}')
                correct=grade(label,pred['response'])[0]
                if correct!=record['correct']:raise ValueError(f'Score drift at {qid}')
                seen.add(qid);scored+=int(correct)
                if label['pergunta_do_par']:paired[label['par']].append(correct)
        if f.readline() or seen!=labels.keys():raise ValueError('Missing or extra JSONL/Parquet IDs')
    metrics=read(final/'metrics.json')
    if (metrics['scorer']!=SCORER or metrics['overall']['n']!=n or metrics['overall']['correct']!=scored or
            metrics['contrastive']['n']!=len(paired) or any(len(v)!=2 for v in paired.values()) or
            metrics['contrastive']['correct']!=sum(all(v) for v in paired.values())):
        raise ValueError('Final metrics disagree with recomputed full-corpus accuracy')
    return dict(slug=slug,model=entry['model'],repo_id=entry['repo_id'],revision=pin['revision'],
                protocol_digest=protocol,n=n,correct=scored,accuracy=scored/n,contrastive=metrics['contrastive'],
                campaign=final.parent.parent.name,validated_file_hashes=mark['files'],marker_sha256=file_hash(final/'complete.json'),
                batch=prof['selected']['batch_size'],benchmark_questions_s=perf['throughput_questions_s'])


def write_md(path, text):
    with NamedTemporaryFile(mode='w',dir=path.parent,encoding='utf-8',delete=False) as f:
        f.write(text);f.flush();os.fsync(f.fileno())
    os.replace(f.name,path)


def report_threshold(base,count,order,verified):
    previous=0 if count==4 else (36 if count==37 else count-4)
    rows=[verified[s] for s in order[previous:count]]
    out=base/f'marco-{count:02d}'
    proof=dict(count=count,expected_models=EXPECTED_MODELS,models_since_previous=rows,
               total_answers=count*EXPECTED_N,all_recognized_slugs=order[:count],dataset_sha256=ZIP_HASH)
    if not out.with_suffix('.json').exists() or read(out.with_suffix('.json'))!=proof:
        atomic_json(out.with_suffix('.json'),proof)
    def percent(value):return f'{100*value:.2f}%'.replace('.',',')
    text=[f'# Inferência V2 · {count} de {EXPECTED_MODELS} modelos validados','',
          f'{count*EXPECTED_N:,} respostas de produção validadas cumulativamente.'.replace(',','.'),'',
          '| Modelo | Revisão | Acertos / 58.607 | Acurácia | Pares A/B corretos |',
          '|---|---|---:|---:|---:|']
    for row in rows:
        pair=row['contrastive']
        text.append(f"| {row['model']} | {row['revision'][:12]} | {row['correct']} | {percent(row['accuracy'])} | {pair['correct']}/{pair['n']} |")
    text+=['','A contagem exige coincidência entre os IDs do gabarito, as respostas brutas e o Parquet de produção. A pergunta designada precisa estar correta nos dois lados para o par contar como acerto.','']
    md='\n'.join(text)
    if not out.with_suffix('.md').exists() or out.with_suffix('.md').read_text()!=md:write_md(out.with_suffix('.md'),md)


def scan_locked(root,base,full=False):
    ds,cat,pins=frozen_inputs(root)
    ledger_path=base/'ledger.json'
    ledger=read(ledger_path) if ledger_path.exists() else dict(dataset_sha256=ZIP_HASH,order=[],recognized={},checks={},ack={})
    if ledger['dataset_sha256']!=ZIP_HASH or len(ledger['order'])!=len(set(ledger['order'])) or set(ledger['order'])!=set(ledger['recognized']):
        raise ValueError('Invalid historical recognition ledger')
    valid=defaultdict(list)
    bad=[]
    labels=None
    keypath=root/'data/evaluation/answers.jsonl'
    scanned=set()
    files=sorted(root.glob('runs/*/*/validated/complete.json'),key=lambda f:(f.stat().st_mtime_ns,str(f)))
    for marker in files:
        final=marker.parent;slug=final.parent.name;key=str(final.relative_to(root));scanned.add(key)
        if slug not in cat:bad.append(dict(source=key,error='Unregistered model'));continue
        try:
            pin=pins.get(slug)
            if not pin or pin.get('state')!='pinned':raise ValueError('Checkpoint revision has not been frozen')
            _,benchmarkfiles=profile_files(final)
            fingerprint=file_stats([*(final/f for f in RESULT_FILES),*benchmarkfiles,keypath])+[pin['revision'],ds['files']['evaluation/answers.jsonl']]
            cached=ledger['checks'].get(key,{})
            if cached.get('fingerprint')==fingerprint and not full:
                proof=cached['proof']
            else:
                if labels is None:labels=load_labels(root,ds)
                proof=audit(final,cat[slug],pin,ds,labels)
                post=file_stats([*(final/f for f in RESULT_FILES),*benchmarkfiles,keypath])+[pin['revision'],ds['files']['evaluation/answers.jsonl']]
                if post!=fingerprint:raise ValueError('Artifacts changed during full integrity scan')
                if cached and cached['proof']['marker_sha256']!=proof['marker_sha256']:
                    raise ValueError('Previously verified proof was replaced; investigate before recognition')
                ledger['checks'][key]=dict(fingerprint=fingerprint,proof=proof)
            valid[slug].append((key,proof))
        except ImportError:
            raise
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            bad.append(dict(source=key,error=f'{type(exc).__name__}: {exc}'))
    for key in ledger['checks'].keys()-scanned:
        bad.append(dict(source=key,error='Previously verified production artifacts missing'))
    for slug,sources in valid.items():
        if slug not in ledger['recognized']:
            source,proof=sources[0]
            ledger['recognized'][slug]=dict(**proof,source=source,first_verified_utc=utc())
            ledger['order'].append(slug)
    # Recognition order never contracts. Current integrity is reported separately after a regression.
    historical=len(ledger['order'])
    eligible=[n for n in TARGETS if n<=historical and all(s in valid for s in ledger['order'][:n])]
    pending=[n for n in eligible if str(n) not in ledger['ack']]
    if bad:pending=[]
    for n in eligible:
        if not bad: report_threshold(base,n,ledger['order'],ledger['recognized'])
    now=utc()
    status=dict(scanned_utc=now,verified_count=len(valid),historical_count=historical,total_models=EXPECTED_MODELS,
                pending_delivery=pending,acknowledged_counts=sorted(int(k) for k in ledger['ack']),
                integrity_alerts=bad,not_yet_verified=sorted(set(cat)-set(valid)),duplicate_validations={k:[p for p,_ in v] for k,v in valid.items() if len(v)>1},
                ready_reports=[{'count':n,'markdown':f'marco-{n:02d}.md','json':f'marco-{n:02d}.json'} for n in pending])
    atomic_json(ledger_path,ledger);atomic_json(base/'estado.json',status)
    return status,ledger


def run(root,ack_count=None,full=False):
    base=root/'reports/marcos';base.mkdir(parents=True,exist_ok=True)
    with lock(base/'ledger.lock'):
        status,ledger=scan_locked(root,base,full)
        if ack_count is not None:
            key=str(ack_count)
            if key in ledger['ack']:return status
            if status['integrity_alerts'] or not status['pending_delivery'] or status['pending_delivery'][0]!=ack_count:
                raise ValueError('Acknowledge only the first verified, presently deliverable report')
            ledger['ack'][key]={'acknowledged_utc':utc()}
            atomic_json(base/'ledger.json',ledger)
            status['pending_delivery'].remove(ack_count)
            status['ready_reports']=[p for p in status['ready_reports'] if p['count']!=ack_count]
            status['acknowledged_counts']=sorted(int(k) for k in ledger['ack'])
            atomic_json(base/'estado.json',status)
        return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    for action in ('scan','ack'):
        cmd=sub.add_parser(action)
        cmd.add_argument('--root',type=Path,default=Path.cwd())
        cmd.add_argument('--full',action='store_true',help='Ignore previous stat-based validations and reread every model')
        if action=='ack':cmd.add_argument('--count',type=int,choices=TARGETS,required=True)
    a=p.parse_args()
    status=run(a.root.resolve(),getattr(a,'count',None),a.full)
    print(json.dumps(status,ensure_ascii=False))
    return 3 if status['integrity_alerts'] else 0


if __name__=='__main__':raise SystemExit(main())
