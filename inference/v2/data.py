"""Build the immutable V2 inputs using only Python's standard library."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import rmtree
from tempfile import mkdtemp
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ZIP_HASH = '95f87abb447271ba22907330439ac3219004505d079e661e4a0c1efda674dea9'
XLS_HASH = 'e556d22c7ec9115ccdccf8ad102debe531c4ee6cd3c1d908fd2768fa6e31b2fa'
XML = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
VERSION = 'dataset-v2.1'


def file_hash(path):
    h = sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def serial(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def lines(path, records):
    with open(path, 'w', encoding='utf-8', newline='\n') as out:
        for record in records:
            out.write(serial(record) + '\n')


def read_jsonl(path):
    with open(path, encoding='utf-8') as source:
        for n, line in enumerate(source, 1):
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f'Invalid record at {path}:{n}') from exc


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def read_catalog(xlsx):
    with ZipFile(xlsx) as book:
        root = ET.fromstring(book.read('xl/sharedStrings.xml'))
        strings = [''.join(n.text or '' for n in s.iter(XML + 't')) for s in root]
        sheet = ET.fromstring(book.read('xl/worksheets/sheet1.xml'))
        catalog = []
        for row in sheet.iter(XML + 'row'):
            if not 7 <= int(row.attrib['r']) <= 43:
                continue
            cells = {}
            for c in row.findall(XML + 'c'):
                v = c.findtext(XML + 'v', '')
                key = re.sub(r'\d+', '', c.attrib['r'])
                cells[key] = strings[int(v)] if v and c.get('t') == 's' else v
            name = cells['D']
            slug = re.sub('[^a-z0-9]+', '-', name.lower()).strip('-')
            catalog.append(dict(slug=slug, repo_id=cells['E'], family=cells['B'], model=name,
                                stage=int(cells['F'][0]), weights_gb=float(cells['I']),
                                parameters_b=float(cells['G']), generation=cells['C'],
                                processor_description=cells['H'], gpu_estimate=cells['J']))
    if len(catalog) != 37 or len({r['slug'] for r in catalog}) != 37 or len({r['repo_id'] for r in catalog}) != 37:
        raise ValueError('Expected 37 distinct checkpoints')
    return sorted(catalog, key=lambda r: (r['stage'], r['weights_gb'], r['slug']))


def ids_by_pair(records):
    pairs = defaultdict(list)
    for r in records:
        pairs[r['par']].append(r)
    return pairs


def prepare_dir(data, zip_path, xlsx, n_shards, seed):
    (data/'images').mkdir()
    (data/'shards').mkdir()
    (data/'evaluation').mkdir()
    write_json(data/'catalog.json', read_catalog(xlsx))
    with ZipFile(zip_path) as z:
        prefix = 'Dataset_Graficos_v2/'
        with z.open(prefix+'gabarito.jsonl') as f:
            answers = {r['id']:r for r in map(json.loads, f)}
        with z.open(prefix+'perguntas.jsonl') as f:
            qs = list(map(json.loads, f))
        if len(qs) != 58607 or len(answers) != len(qs) or {q['id'] for q in qs} != answers.keys():
            raise ValueError('Question and answer ID sets differ or are incomplete')
        chart_names = sorted({r['grafico'] for r in qs})
        if len(chart_names) != 5000:
            raise ValueError('Expected 5000 charts')
        images = {}
        for name in chart_names:
            if not re.fullmatch(r'[A-Z]{3}-\d{5}-[AB]', name):
                raise ValueError(f'Invalid chart name {name}')
            buf = z.read(f'{prefix}graficos/{name}.png')
            if buf[:8] != b'\x89PNG\r\n\x1a\n':
                raise ValueError(f'Invalid PNG: {name}')
            (data/'images'/f'{name}.png').write_bytes(buf)
            images[name] = dict(sha256=sha256(buf).hexdigest(), width=int.from_bytes(buf[16:20],'big'),
                                height=int.from_bytes(buf[20:24],'big'))
    records = []
    for q in qs:
        label = answers[q['id']]
        if any(q[key] != label[key] for key in ('grafico','pergunta','formato')):
            raise ValueError(f"Conflicting input for {q['id']}")
        graph=q['grafico']
        records.append(dict(id=q['id'], grafico=graph, pergunta=q['pergunta'], formato=q['formato'],
                            **{k:label[k] for k in ('par','lado','tipo','faixa')},
                            image=f'data/images/{graph}.png', image_sha256=images[graph]['sha256']))
    pairs = ids_by_pair(records)
    if len(pairs) != 2500 or not 1 <= n_shards <= len(pairs):
        raise ValueError(f'Invalid number of pairs/shards: {len(pairs)}, {n_shards}')
    strata = defaultdict(list)
    for pair, rows in pairs.items():
        sides = [answers[r['id']] for r in rows if answers[r['id']]['pergunta_do_par']]
        if (len(sides)!=2 or {s['lado'] for s in sides}!={'A','B'} or sides[0]['pergunta']!=sides[1]['pergunta']
                or sides[0]['resposta']==sides[1]['resposta']):
            raise ValueError(f'Invalid contrastive pair: {pair}')
        strata[(rows[0]['tipo'],rows[0]['faixa'])].append(pair)
    if len(strata)!=36:
        raise ValueError('Missing chart type/difficulty strata')
    key = lambda pair: sha256(f'{seed}/{pair}'.encode()).digest()
    selected = [min(strata[s], key=key) for s in sorted(strata)]
    lines(data/'benchmark.jsonl', (r for pair in selected for r in pairs[pair]))
    lines(data/'smoke.jsonl', pairs[min(selected,key=key)])
    sizes = {p:sum(images[r['grafico']]['width']*images[r['grafico']]['height'] for r in rows)
             for p,rows in pairs.items()}
    stress = sorted(pairs, key=lambda p:(-sizes[p],key(p)))[:2]
    lines(data/'stress.jsonl', (r for p in stress for r in pairs[p]))
    loads = [0]*n_shards
    buckets = [[] for _ in loads]
    for p in sorted(pairs,key=lambda p:(-sizes[p],key(p))):
        i = min(range(n_shards),key=loads.__getitem__)
        loads[i] += sizes[p]
        buckets[i].append(p)
    for i, bucket in enumerate(buckets):
        lines(data/'shards'/f'{i:05d}.jsonl', (r for p in sorted(bucket) for r in pairs[p]))
    lines(data/'evaluation'/'answers.jsonl', (answers[r['id']] for r in records))
    write_json(data/'images.json',images)
    files = sorted(p for p in data.rglob('*') if p.is_file() and p.parent != data/'images')
    manifest = dict(version=VERSION, dataset_sha256=ZIP_HASH, workbook_sha256=XLS_HASH, seed=seed,
                    models=37, questions=len(records), graphs=len(images), pairs=len(pairs), shards=n_shards,
                    smoke_questions=len(pairs[min(selected,key=key)]), benchmark_questions=sum(len(pairs[p]) for p in selected),
                    benchmark_pairs=selected, counts_by_type=dict(Counter(r['tipo'] for r in records)),
                    files={p.relative_to(data).as_posix():file_hash(p) for p in files})
    write_json(data/'manifest.json', manifest)
    return manifest


def verify(data):
    manifest = json.loads((data/'manifest.json').read_text())
    for path, expected in manifest['files'].items():
        if file_hash(data/path)!=expected:
            raise ValueError(f'Dataset component modified: {path}')
    for name, info in json.loads((data/'images.json').read_text()).items():
        if file_hash(data/'images'/f'{name}.png')!=info['sha256']:
            raise ValueError(f'Dataset image modified: {name}')
    return manifest


def prepare(zip_path, xlsx, root=Path('.'), shards=32, seed=20261211):
    if file_hash(zip_path)!=ZIP_HASH or file_hash(xlsx)!=XLS_HASH:
        raise ValueError('Input checksum differs from the frozen V2 plan')
    root.mkdir(parents=True,exist_ok=True)
    data=root/'data'
    if data.exists():
        existing=verify(data)
        if (existing['dataset_sha256'],existing['workbook_sha256'],existing['seed'],existing['shards'],existing['version']) != (ZIP_HASH,XLS_HASH,seed,shards,VERSION):
            raise ValueError('Different prepared dataset at destination')
        return existing
    pending=Path(mkdtemp(prefix='.prepare-v2-',dir=root))
    try:
        manifest=prepare_dir(pending,zip_path,xlsx,shards,seed)
        pending.rename(data)
        return manifest
    finally:
        if pending.exists():
            rmtree(pending)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('prepare')
    a.add_argument('--zip',required=True,type=Path)
    a.add_argument('--xlsx',required=True,type=Path)
    a.add_argument('--root',type=Path,default=Path('.'))
    a.add_argument('--shards',type=int,default=32)
    a.add_argument('--seed',type=int,default=20261211)
    b=sub.add_parser('verify')
    b.add_argument('--data',type=Path,default=Path('data'))
    args=p.parse_args()
    result=verify(args.data) if args.action=='verify' else prepare(args.zip,args.xlsx,args.root,args.shards,args.seed)
    print(serial({k:v for k,v in result.items() if k not in ('files','benchmark_pairs','counts_by_type')}))


if __name__=='__main__':
    main()
