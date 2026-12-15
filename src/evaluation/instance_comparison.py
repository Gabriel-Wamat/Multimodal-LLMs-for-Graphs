"""Export matched answers and CLIP/DINO transitions for the six full-SFT arms."""

import argparse
import csv
import json
from collections import Counter
from itertools import combinations

from src.data.pilot import ROOT, sha
from src.evaluation.control.score import normalize_binary
from src.evaluation.score import evaluate, read_jsonl
from src.evaluation.compare_alignment import contrast


def export_analysis(output, rows, models):
    def csv_file(name, records):
        with (output / name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    metadata = ('id', 'grafico', 'tipo', 'nivel', 'pergunta', 'formato', 'image', 'gabarito', 'tolerancia')
    for model in models:
        keys = (*metadata, f'{model}_resposta', f'{model}_acerto', f'{model}_motivo')
        csv_file(f'{model}.csv', [{k: row[k] for k in keys} for row in rows])
    subgroups = []
    for field in ('tipo', 'nivel', 'formato'):
        for value in sorted({row[field] for row in rows}):
            group = [row for row in rows if row[field] == value]
            entry = {'agrupamento': field, 'grupo': value, 'n': len(group)}
            for model in models:
                entry[model] = sum(row[f'{model}_acerto'] for row in group)
            subgroups.append(entry)
    csv_file('acertos_por_grupo.csv', subgroups)
    split = json.loads((ROOT / 'data/manifests/train_dev_v2/split.json').read_text())
    families = {graph: family for family, graphs in split['family_members'].items() for graph in graphs}
    comparisons = []
    for first, second in combinations(models, 2):
        changes = []
        counts = Counter()
        for row in rows:
            a, b = row[f'{first}_acerto'], row[f'{second}_acerto']
            counts[a, b] += 1
            if a != b:
                keys = (*metadata, f'{first}_resposta', f'{first}_acerto',
                        f'{first}_motivo', f'{second}_resposta',
                        f'{second}_acerto', f'{second}_motivo')
                changes.append({k: row[k] for k in keys})
        if changes:
            csv_file(f'diferencas_{first}_vs_{second}.csv', changes)
        interval = contrast({first: list(models[first].values()), second: list(models[second].values())},
                            {first: -1, second: 1}, families)
        comparisons.append({'primeiro': first, 'segundo': second,
                            'ambos_acertam': counts[1, 1], 'ambos_erram': counts[0, 0],
                            'so_primeiro': counts[1, 0], 'so_segundo': counts[0, 1],
                            'saldo_segundo': counts[0, 1] - counts[1, 0],
                            'bootstrap_por_familia': interval})
    (output / 'comparacoes.json').write_text(json.dumps(comparisons, ensure_ascii=False, indent=2) + '\n')
    csv_file('comparacoes.csv', [{k: v for k, v in row.items() if k != 'bootstrap_por_familia'} for row in comparisons])
    return subgroups, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default='graph-full-sft-v1-20261114')
    args = parser.parse_args()
    if '/' in args.prefix or '\\' in args.prefix or args.prefix.startswith('.'):
        parser.error('Use a run prefix, without directory components')
    dataset = ROOT / 'data/manifests/pilot50_v1'
    split = json.loads((dataset / 'split.json').read_text())
    for name in ('inputs', 'labels'):
        assert sha(dataset / f'{name}.jsonl') == split[f'{name}_sha256']
    labels = read_jsonl(dataset / 'labels.jsonl')
    inputs = {row['id']: row for row in read_jsonl(dataset / 'inputs.jsonl')}
    ids = [row['id'] for row in labels]
    assert len(set(ids)) == len(ids)
    models = {}
    sources = {}
    for model in ('llava', 'qwen'):
        for arm in ('clip_single', 'clip_double', 'clip_dino'):
            key = f'{model}_{arm}'
            folder = ROOT / 'results' / f'{args.prefix}-{model}-{arm}-pilot'
            complete = json.loads((folder / 'complete.json').read_text())
            run = json.loads((folder / 'run.json').read_text())
            for name in ('inputs', 'labels'):
                assert run[f'{name}_sha256'] == split[f'{name}_sha256']
            for name in ('predictions', 'metrics'):
                extension = 'jsonl' if name == 'predictions' else 'json'
                assert sha(folder / f'{name}.{extension}') == complete[f'{name}_sha256']
            predictions = read_jsonl(folder / 'predictions.jsonl')
            assert len(predictions) == len(ids)
            assert {row['id'] for row in predictions} == set(ids)
            metrics, details = evaluate(labels, normalize_binary(labels, predictions))
            assert metrics['all_records_successful']
            assert metrics == json.loads((folder / 'metrics.json').read_text())['primary_binary_aliases_v2']
            models[key] = {row['id']: row for row in details}
            sources[key] = complete
    rows = []
    transitions = {}
    for label in labels:
        item_id = label['id']
        row = {key: label[key] for key in ('id', 'grafico', 'tipo', 'nivel', 'pergunta', 'formato')}
        row.update(image=inputs[item_id]['image'], gabarito=label['resposta'],
                   tolerancia=label.get('aceita', ''))
        for model, details in models.items():
            detail = details[item_id]
            row[f'{model}_resposta'] = detail['response']
            row[f'{model}_acerto'] = int(detail['correct'])
            row[f'{model}_motivo'] = detail['reason']
        for model in ('llava', 'qwen'):
            for control in ('clip_single', 'clip_double'):
                key = f'{model}_dino_vs_{control}'
                before = models[f'{model}_{control}'][item_id]['correct']
                after = models[f'{model}_clip_dino'][item_id]['correct']
                row[key] = {(True, True): 'ambos_acertam', (False, False): 'ambos_erram',
                            (False, True): 'dino_corrige', (True, False): 'dino_piora'}[before, after]
                transitions.setdefault(key, Counter()).update([row[key]])
        rows.append(row)
    output = ROOT / 'results' / f'{args.prefix}-instances'
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'instancias.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {'questions': len(ids), 'scorer': 'primary_binary_aliases_v2',
               'sources': sources, 'transitions': transitions,
               'correct': {key: sum(r['correct'] for r in details.values())
                           for key, details in models.items()}}
    (output / 'resumo.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    export_analysis(output, rows, models)
    print(json.dumps({'output': str(output), 'transitions': transitions,
                      'correct': summary['correct']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
