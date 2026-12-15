"""Validate a frozen campaign, score its predictions, and publish durable model results."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
import os
from pathlib import Path
import random
import re
import tempfile
import unicodedata
from shutil import rmtree

from .data import file_hash, read_jsonl, serial, write_json


SCORER = 'graficos-v2-pt-v1'


def norm(value):
    text = unicodedata.normalize('NFKD', str(value).casefold())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return ' '.join(text.replace('−', '-').split()).strip().strip('"\'').rstrip('.').strip()


def number(value):
    text = norm(value)
    if re.fullmatch(r'[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?', text):
        text = text.replace('.', '')
    if not re.fullmatch(r'[+-]?\d+(?:[.,]\d+)?', text):
        return None
    return Decimal(text.replace(',', '.'))


def exact(value, fmt):
    s = norm(value)
    if fmt in ('número inteiro','ano','opção'):
        return number(value)
    if fmt=='sim/não':
        return {'yes':'sim','no':'nao'}.get(s,s)
    if fmt=='lista':
        return tuple(norm(x) for x in re.split(r'[,;>]', s))
    if fmt=='faixa':
        endpoints = re.split(r'\s+a\s+|\s*[–—]\s*', s)
        if len(endpoints)!=2:
            return None
        values=tuple(number(x) for x in endpoints)
        return None if None in values else values
    return s


def grade(label, response):
    if not isinstance(response,str) or not response.strip():
        return False,'empty'
    if label['correcao']=='tolerância':
        if label['valor'] is None:
            if norm(label['resposta'])!='nao ha' or label['tol_segura'] is not None:
                raise ValueError(f"Unexpected missing numeric key {label['id']}")
            return norm(response)=='nao ha','not_applicable'
        predicted=number(response)
        if predicted is None:
            return False,'invalid_number'
        target=Decimal(str(label['valor']))
        tolerance=Decimal(str(label['tol_segura']))
        return abs(predicted-target)<=abs(target)*tolerance,'numeric'
    if label['correcao']!='exata':
        raise ValueError(f"Unknown rule for {label['id']}")
    target=exact(label['resposta'],label['formato'])
    if target is None:
        raise ValueError(f"Invalid answer key for {label['id']}")
    candidate=exact(response,label['formato'])
    return candidate==target,'exact' if candidate is not None else 'invalid_format'


def rate(correct,total):
    return {'correct':int(correct),'n':total,'accuracy':correct/total}


def check_marker(path, model):
    marker=json.loads((path/'complete.json').read_text())
    if marker['state']!='complete' or marker['model']!=model:
        raise ValueError('Existing completed output belongs to another model')
    required={'predictions.jsonl','predictions.parquet','metrics.json','provenance.json'}
    if set(marker['files'])!=required:
        raise ValueError('Invalid completion manifest')
    for name,digest in marker['files'].items():
        if file_hash(path/name)!=digest:
            raise ValueError(f'Corrupt published file {name}')
    return marker


def checked_inputs(data):
    manifest=json.loads((data/'manifest.json').read_text())
    for name in ('catalog.json','evaluation/answers.jsonl'):
        if file_hash(data/name)!=manifest['files'][name]:
            raise ValueError(f'Frozen {name} has changed')
    labels={r['id']:r for r in read_jsonl(data/'evaluation/answers.jsonl')}
    if len(labels)!=manifest['questions']:
        raise ValueError('Incomplete answer key')
    return manifest, {r['slug']:r for r in json.loads((data/'catalog.json').read_text())},labels


def collect(predictions, labels, repo_id, shard_hashes):
    files=sorted(predictions.rglob('predictions.jsonl'))
    if not files:
        raise ValueError(f'No predictions.jsonl under {predictions}')
    by_id={}
    attempts=Counter()
    protocol=None
    revision=None
    duplicates=0
    provenance=[]
    for path in files:
        run=json.loads(path.with_name('run.json').read_text())
        completion=json.loads(path.with_name('complete.json').read_text())
        metrics_file=path.with_name('metrics.json')
        shard_metrics=json.loads(metrics_file.read_text())
        if (run['mode']!='production' or run['items_sha256'] not in shard_hashes or run['limit'] not in (None,0)
                or completion['sha256']!=file_hash(path) or completion['metrics_sha256']!=file_hash(metrics_file)
                or run['run_digest']!=completion['run_digest'] or run['run_digest']!=shard_metrics['run_digest']
                or run['protocol_digest']!=shard_metrics['protocol_digest']):
            raise ValueError(f'Damaged, incomplete, or foreign shard {path}')
        provenance.append({'journal':path.relative_to(predictions).as_posix(),'run':run,'metrics':shard_metrics,'complete':completion})
        for row in read_jsonl(path):
            qid=row['id']
            if qid not in labels:
                raise ValueError(f'ID outside evaluation set {qid}')
            if row['run_digest']!=completion['run_digest'] or row['protocol_digest']!=run['protocol_digest']:
                raise ValueError(f'Mixed runs in shard at {qid}')
            if row.get('model_id')!=repo_id:
                raise ValueError(f'Foreign checkpoint at {path}: {row.get("model_id")}')
            if not row.get('protocol_digest') or not row.get('revision'):
                raise ValueError(f'Missing protocol or checkpoint revision for {qid}')
            protocol=protocol or row['protocol_digest']
            revision=revision or row['revision']
            if row['protocol_digest']!=protocol or row['revision']!=revision:
                raise ValueError(f'Mixed protocols or model revisions at {qid}')
            if row.get('mode') not in (None,'production','produce','run'):
                raise ValueError(f'Non-production prediction: {qid}')
            if row.get('grafico')!=labels[qid]['grafico']:
                raise ValueError(f'Wrong graph: {qid}')
            if row.get('status','ok')!='ok':
                attempts['failed_records']+=1
                continue
            if not isinstance(row.get('response'),str):
                raise ValueError(f'Invalid response: {qid}')
            if qid in by_id:
                prev=by_id[qid]
                if (prev['response'],prev.get('output_token_ids'))!=(row['response'],row.get('output_token_ids')):
                    raise ValueError(f'Conflicting predictions for {qid}')
                duplicates+=1
            else:
                by_id[qid]=row
    if by_id.keys()!=labels.keys():
        raise ValueError(f'Incomplete model: {len(by_id)} of {len(labels)}; examples {sorted(labels.keys()-by_id.keys())[:4]}')
    return by_id,protocol,revision,duplicates,attempts,provenance


def interval(values):
    ordered=sorted(values)
    return [ordered[round(p*(len(ordered)-1))] for p in (.025,.975)]


def summaries(rows, repeats):
    correct=0
    sides=defaultdict(list)
    by_pair=defaultdict(lambda:[0,0])
    by_graph=defaultdict(list)
    by_group=defaultdict(lambda:defaultdict(list))
    strata=defaultdict(set)
    for r in rows:
        hit=r['correct']
        correct+=hit
        pair=r['par']
        by_pair[pair][0]+=hit
        by_pair[pair][1]+=1
        by_graph[r['grafico']].append(hit)
        for k in ('tipo','faixa','nivel','formato','score_reason'):
            by_group[k][r[k]].append(hit)
        strata[r['tipo'],r['faixa']].add(pair)
        if r['pergunta_do_par']:
            sides[pair].append(hit)
    if set(sides)!=set(by_pair) or any(len(h)!=2 for h in sides.values()):
        raise ValueError('Missing designated contrastive questions')
    pair_success={p:all(vals) for p,vals in sides.items()}
    groups=[[(*by_pair[p],pair_success[p]) for p in sorted(v)] for _,v in sorted(strata.items())]
    rng=random.Random(20261211)
    accuracies=[]
    pair_accuracies=[]
    for _ in range(repeats):
        a=n=c=0
        for group in groups:
            for x,y,z in rng.choices(group,k=len(group)):
                a+=x
                n+=y
                c+=z
        accuracies.append(a/n)
        pair_accuracies.append(c/len(by_pair))
    return dict(scorer=SCORER, overall=rate(correct,len(rows)), contrastive=rate(sum(pair_success.values()),len(sides)),
                graph_macro_accuracy=sum(sum(v)/len(v) for v in by_graph.values())/len(by_graph),
                by_group={k:{g:rate(sum(x),len(x)) for g,x in grp.items()} for k,grp in by_group.items()},
                bootstrap=dict(repeats=repeats,seed=20261211,strata=['tipo','faixa'],unit='par',
                               overall_ci95=interval(accuracies),contrastive_ci95=interval(pair_accuracies)))


def commit_results(stage,labels,preds,manifest,slug,repo,protocol,rev,duplicates,attempts,provenance,repeats):
    import pyarrow as pa
    import pyarrow.parquet as pq
    scored=[]
    raw=stage/'predictions.jsonl'
    parquet=stage/'predictions.parquet'
    schema=pa.schema([('id',pa.string()),('grafico',pa.string()),('par',pa.int32()),('lado',pa.string()),
                      ('tipo',pa.string()),('faixa',pa.string()),('nivel',pa.string()),('formato',pa.string()),
                      ('pergunta_do_par',pa.bool_()),('pergunta',pa.string()),('resposta_esperada',pa.string()),
                      ('response',pa.string()),('correct',pa.bool_()),('score_reason',pa.string()),
                      ('model_id',pa.string()),('revision',pa.string()),('protocol_digest',pa.string()),
                      ('raw_json',pa.string())])
    with raw.open('w',encoding='utf-8',newline='\n') as f, pq.ParquetWriter(parquet,schema,compression='zstd') as writer:
        batch=[]
        for qid in sorted(labels):
            r=preds[qid]
            label=labels[qid]
            s=serial(r)
            hit,reason=grade(label,r['response'])
            f.write(s+'\n')
            row={k:label[k] for k in ('id','grafico','tipo','faixa','par','lado','nivel','formato','pergunta_do_par','pergunta')}
            row.update(resposta_esperada=label['resposta'],response=r['response'],correct=hit,score_reason=reason,
                       model_id=repo,revision=rev,protocol_digest=protocol)
            scored.append(row)
            batch.append({**row,'raw_json':s})
            if len(batch)>=1024:
                writer.write_table(pa.Table.from_pylist(batch,schema=schema))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch,schema=schema))
        f.flush()
        os.fsync(f.fileno())
    n=0
    with raw.open(encoding='utf-8') as f:
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=1024,columns=['id','response','raw_json']):
            for record in batch.to_pylist():
                ref=preds[record['id']]
                if record['raw_json']+'\n'!=f.readline() or record['response']!=ref['response'] or json.loads(record['raw_json'])!=ref:
                    raise ValueError('Parquet roundtrip mismatch')
                n+=1
        if n!=len(labels) or f.readline():
            raise ValueError('Roundtrip coverage mismatch')
    metrics=summaries(scored,repeats)
    metrics['scorer_source_sha256']=file_hash(Path(__file__))
    write_json(stage/'metrics.json',metrics)
    write_json(stage/'provenance.json',provenance)
    marker=dict(state='complete',n=n,model=slug,repo_id=repo,revision=rev,protocol_digest=protocol,
                dataset_sha256=manifest['dataset_sha256'],workbook_sha256=manifest['workbook_sha256'],
                identical_duplicates=duplicates,attempt_records=dict(attempts),pyarrow_version=pa.__version__,
                files={name:file_hash(stage/name) for name in ('predictions.jsonl','predictions.parquet','metrics.json','provenance.json')})
    write_json(stage/'complete.json',marker)
    for path in stage.iterdir():
        with path.open('rb') as f:
            os.fsync(f.fileno())
    fsync_dir(stage)
    return marker


def fsync_dir(path):
    fd=os.open(path,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def consolidate(predictions, out, data, model, repeats=2000):
    from .models import lock
    with lock(out.with_name("."+out.name+".publish.lock")):
        return _consolidate(predictions, out, data, model, repeats)


def _consolidate(predictions, out, data, model, repeats):
    manifest,catalog,labels=checked_inputs(data)
    if (predictions.resolve()==out.resolve() or predictions.resolve() in out.resolve().parents):
        raise ValueError('Keep the published directory outside the raw-array directory')
    shard_hashes={v for k,v in manifest['files'].items() if k.startswith('shards/')}
    by_id,protocol,revision,dup,attempts,provenance=collect(predictions,labels,catalog[model]['repo_id'],shard_hashes)
    if out.exists():
        marker=check_marker(out,model)
        if (marker['protocol_digest'],marker['revision'],marker['dataset_sha256'],marker['n'])!=(protocol,revision,manifest['dataset_sha256'],len(labels)):
            raise ValueError('Existing consolidated result uses another protocol or dataset')
        for row in read_jsonl(out/'predictions.jsonl'):
            if row['response']!=by_id[row['id']]['response']:
                raise ValueError('Existing model responses changed')
        return marker
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.consolidate-',dir=out.parent))
    try:
        marker=commit_results(stage,labels,by_id,manifest,model,catalog[model]['repo_id'],protocol,revision,dup,attempts,provenance,repeats)
        stage.rename(out)
        fsync_dir(out.parent)
        return marker
    finally:
        if stage.exists():rmtree(stage)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    c=sub.add_parser('consolidate')
    c.add_argument('--predictions',required=True,type=Path)
    c.add_argument('--out',required=True,type=Path)
    c.add_argument('--model',required=True)
    c.add_argument('--data',type=Path,default=Path('data'))
    v=sub.add_parser('verify')
    v.add_argument('--out',required=True,type=Path)
    v.add_argument('--model',required=True)
    args=parser.parse_args()
    if args.action=='verify':
        marker=check_marker(args.out,args.model)
    else:
        marker=consolidate(args.predictions,args.out,args.data,args.model)
    print(serial(marker))


if __name__=='__main__':
    main()
