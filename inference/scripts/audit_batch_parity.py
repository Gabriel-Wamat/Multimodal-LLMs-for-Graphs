"""Audit the three sealed V2 batch-size pilots using saved records only."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


PILOTS = (
    ('apuana-pilot-01', 'qwen3-5-0-8b', 'BEM-00439-B-N3-1'),
    ('apuana-pilot-01', 'llava-ov-0-5b', 'BAG-01566-B-N1-3'),
    ('apuana-v2-main', 'qwen3-vl-2b', 'RAD-02075-B-N1-4'),
)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        h = sha256()
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def records(path, selected=None):
    result = {}
    with path.open(encoding='utf-8') as stream:
        for row in map(json.loads, stream):
            key = row['id']
            if selected is None or key in selected:
                if key in result:
                    raise ValueError(f'{path}: duplicate {key}')
                result[key] = row
    return result


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(root, campaign, slug, example, questions, answers, data_sha, sample_sha):
    bench = root/'runs'/campaign/slug/'bench'
    profile = read(bench/'profile.json')
    config = profile['inputs']['profile']
    check(profile['selected']['batch_size'] == 1 and profile['inputs']['dataset_sha256'] == data_sha, f'{slug}: selected profile')
    proofs = {}
    def proof(path):
        value = digest(path)
        proofs[str(path.relative_to(root))] = value
        return value
    proof(bench/'profile.json')
    runs, metrics, journals, hashes, eos_sets = [], [], [], [], []
    for size in (1, 2):
        d = bench/f'batch-{size:03d}'
        run, m = read(d/'run.json'), read(d/'metrics.json')
        jhash, mhash = proof(d/'predictions.jsonl'), proof(d/'metrics.json')
        proof(d/'run.json')
        rows = records(d/'predictions.jsonl')
        check(rows.keys() == questions.keys() and m['n'] == len(rows), f'{d}: incomplete IDs')
        check(run['mode'] == m['mode'] == 'benchmark' and run['batch_size'] == m['batch_size'] == size
              and run['items_sha256'] == sample_sha and run['run_digest'] == m['run_digest']
              and run['protocol_digest'] == m['protocol_digest'] and run['repeats'] == m['repeats'] == len(m['windows']) == 3
              and [w['n'] for w in m['windows']] == [len(rows)] * 3, f'{d}: benchmark scope')
        eos_sets_in_run = set()
        for attempt in {r['attempt'] for r in rows.values()}:
            path = d/f'attempt-{attempt}.json'
            evidence = read(path)
            check(evidence['run_digest'] == run['run_digest'] and evidence['attempt'] == attempt, f'{d}: wrong attempt')
            eos = evidence['generation_config']['eos_token_id']
            eos_sets_in_run.add(tuple(sorted(eos if isinstance(eos, list) else [eos])))
            proof(path)
        check(len(eos_sets_in_run) == 1, f'{d}: EOS configuration changed')
        for key, row in rows.items():
            check(row['run_digest'] == run['run_digest'] and row['protocol_digest'] == run['protocol_digest']
                  and row['revision'] == config['revision'] and row['model_id'] == config['repo_id']
                  and all(row[f] == questions[key][f] for f in ('image_sha256','grafico','pergunta','formato')), f'{d}: input/identity {key}')
        if size == 1:
            marker = read(d/'complete.json')
            check(m['parity_passed'] is True and marker['sha256'] == jhash and marker['metrics_sha256'] == mhash
                  and marker['run_digest'] == run['run_digest'] and marker['n'] == len(rows), f'{d}: B1 receipt')
            proof(d/'complete.json')
        check(run['worker_sha256'] == profile['inputs']['sources']['worker.py'] and
              run['protocol']['adapter_sha256'] == profile['inputs']['sources']['adapters.py'], f'{d}: unverified implementation')
        runs.append(run)
        metrics.append(m)
        journals.append(rows)
        hashes.append(jhash)
        eos_sets.append(eos_sets_in_run.pop())
    a, b = journals
    check(runs[0]['protocol_digest'] == runs[1]['protocol_digest'] and runs[1]['reference_sha256'] == hashes[0]
          and eos_sets[0] == eos_sets[1] and metrics[1]['parity_passed'] is False, f'{slug}: wrong B1 reference or B2 status')
    eos = set(eos_sets[0])
    mismatches = sorted(k for k in a if a[k]['output_token_ids'] != b[k]['output_token_ids'])
    reported = set(metrics[1]['mismatching_ids'])
    check(set(mismatches) == reported, f'{slug}: saved mismatches differ from the three-window union')
    pairs = defaultdict(list)
    for k, row in b.items():
        check(row['batch_size'] == 2, f'{slug}: B2 row batch size')
        pairs[row['attempt'],row['batch_index']].append(k)
    check(all(len(pair) == 2 for pair in pairs.values()), f'{slug}: incomplete B2 pair')
    equal_length = [k for first, second in pairs.values() if b[first]['input_tokens'] == b[second]['input_tokens'] for k in (first,second)]
    after_eos = [sum(any(t in eos for t in r['output_token_ids'][:-1]) for r in rows.values()) for rows in journals]
    same_text = [k for k in mismatches if a[k]['response'] == b[k]['response']]
    examples = []
    for k in dict.fromkeys([example] + same_text):
        check(k in mismatches and answers[k]['pergunta'] == questions[k]['pergunta'], f'{slug}: example/key provenance')
        examples.append(dict(id=k, question=questions[k]['pergunta'], answer_key=answers[k]['resposta'], equal_input_lengths=k in equal_length,
                             b1=a[k]['response'], b2=b[k]['response'], b1_tokens=a[k]['output_token_ids'], b2_tokens=b[k]['output_token_ids']))
    inputs = {f:sum(a[k][f] != b[k][f] for k in a) for f in ('input_ids_hash','input_tokens','image_sha256','parity_key')}
    result = dict(model=config['repo_id'],revision=config['revision'],protocol_digest=runs[0]['protocol_digest'],n=len(a),
                different_ids=mismatches,metrics_union_count=len(reported),same_text_among_different=len(same_text),
                same_text_with_special_among_different=sum(a[k]['response_with_special_tokens'] == b[k]['response_with_special_tokens'] for k in mismatches),
                first_generated_token_differs=sum(a[k]['output_token_ids'][0] != b[k]['output_token_ids'][0] for k in mismatches),
                eos_token_ids=sorted(eos),sequences_with_tokens_after_first_eos_b1_b2=after_eos,
                different_inputs=inputs,equal_length_rows=len(equal_length),different_among_equal_length=len(reported.intersection(equal_length)),
                b2_reference_sha256=runs[1]['reference_sha256'],implementation_sha256=profile['inputs']['sources'],sha256_by_file=proofs,examples=examples)
    if slug == 'qwen3-5-0-8b':
        # This checkpoint also emits a ChatML end-of-turn token before the configured EOS.
        def through_turn(row):
            ids = row['output_token_ids']
            return ids[:ids.index(248046) + 1] if 248046 in ids else ids
        result['chatml_end_of_turn'] = dict(token_id=248046,
            rows_with_following_tokens_b1_b2=[sum(len(through_turn(r)) < r['output_tokens'] for r in rows.values()) for rows in journals],
            differences_exclusively_after_turn=sum(through_turn(a[k]) == through_turn(b[k]) for k in mismatches))
    return result


def markdown(data):
    lines = ['# Paridade entre B1 e B2 no Dataset V2','',
             'Cada modelo respondeu às mesmas 846 perguntas em lotes de uma e de duas entradas. As diferenças de tokens do primeiro journal coincidem com a união de IDs divergentes nas três repetições do benchmark.', '',
             '| Modelo | IDs divergentes / total | Texto idêntico entre divergentes¹ | Sequências com tokens após EOS (B1/B2) | Divergentes / entradas de igual comprimento em B2 |',
             '|---|---:|---:|---:|---:|']
    for m in data['models']:
        post = '/'.join(map(str,m['sequences_with_tokens_after_first_eos_b1_b2']))
        lines.append(f"| {m['model']} | {len(m['different_ids'])}/{m['n']} | {m['same_text_among_different']}/{m['same_text_with_special_among_different']} | {post} | {m['different_among_equal_length']}/{m['equal_length_rows']} |")
    lines += ['', '¹ Primeira contagem após omitir tokens especiais na decodificação, segunda contagem com os tokens especiais preservados. O adapter corta cada sequência no primeiro EOS configurado, inclusive. Os journals guardam apenas o resultado desse corte.', '']
    chat = data['models'][0]['chatml_end_of_turn']
    lines += [f"No Qwen3.5, {chat['differences_exclusively_after_turn']} divergências ocorreram exclusivamente após o marcador de fim do turno `<|im_end|>`, distinto do EOS configurado para a geração.", '']
    for m in data['models']:
        for e in m['examples']:
            a,b = (json.dumps(e[k],ensure_ascii=False) for k in ('b1','b2'))
            lines.append(f"- **{m['model']}**, `{e['id']}`. {e['question']} B1 `{a}`, B2 `{b}`, gabarito `{e['answer_key']}`.")
    lines += ['', 'Os hashes do PNG e dos IDs de entrada sem padding coincidem em todas as comparações. Houve divergências também em pares de igual comprimento. O journal não contém os pixels processados, os position IDs efetivos, os logits ou a saída anterior ao corte em EOS. A causa numérica permanece indeterminada.', '',
              'O JSON adjacente contém os IDs divergentes, tokens dos exemplos, revisões e SHA-256 dos arquivos de origem. Cada B2 referencia o journal B1 selado. Os journals B2 são diagnósticos dos perfis rejeitados.','']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'),help='Isolated V2 experiment root')
    root = parser.parse_args().root.resolve()
    manifest = read(root/'data/manifest.json')
    sample, key = root/'data/benchmark.jsonl', root/'data/evaluation/answers.jsonl'
    for field, path in [('benchmark.jsonl',sample),('evaluation/answers.jsonl',key)]:
        check(digest(path) == manifest['files'][field], f'Changed frozen {field}')
    questions = records(sample)
    check(len(questions) == manifest['benchmark_questions'] == 846, 'Expected the frozen 846-question sample')
    answers = records(key,questions)
    check(answers.keys() == questions.keys(), 'Missing sealed answer keys')
    data = dict(benchmark_sha256=manifest['files']['benchmark.jsonl'],answers_sha256=manifest['files']['evaluation/answers.jsonl'],
                dataset_sha256=manifest['dataset_sha256'],models=[audit(root,*p,questions,answers,manifest['dataset_sha256'],manifest['files']['benchmark.jsonl']) for p in PILOTS])
    check(all(not any(m['different_inputs'].values()) for m in data['models']), 'Frozen token or image inputs differ; inspect journals')
    out = root/'reports/calibracao'
    out.mkdir(parents=True,exist_ok=True)
    for name, body in [('paridade-b1-b2.json', json.dumps(data,ensure_ascii=False,indent=2)+'\n'),('paridade-b1-b2.md', markdown(data))]:
        with NamedTemporaryFile(mode='w',dir=out,encoding='utf-8',delete=False) as temp:
            temp.write(body)
            temp.flush()
            os.fsync(temp.fileno())
        Path(temp.name).replace(out/name)


if __name__ == '__main__':
    main()
