import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from v2 import milestones as ms
from v2.data import file_hash,lines,write_json
from v2.models import atomic_json
from v2.storage import consolidate


def fixtures(root):
    data=root/'data'
    (data/'evaluation').mkdir(parents=True)
    ds=dict(dataset_sha256=ms.ZIP_HASH,workbook_sha256=ms.XLS_HASH,questions=2,models=4,files={})
    entries=[dict(slug=f'm{i}',repo_id=f'X/M{i}',model=f'Model{i}') for i in range(4)]
    write_json(data/'catalog.json',entries)
    ds['files']['catalog.json']=file_hash(data/'catalog.json')
    pins={r['slug']:dict(state='pinned',revision='a'*40) for r in entries}
    atomic_json(root/'manifests/registry.json',dict(catalog_sha256=ds['files']['catalog.json'],models=pins))
    labels=[dict(id=side,grafico='G'+side,par=0,lado=side,tipo='Barras',faixa='fácil',nivel='N1',formato='sim/não',
                 correcao='exata',resposta=label,pergunta_do_par=True,pergunta='?') for side,label in [('A','Sim'),('B','Não')]]
    lines(data/'evaluation/answers.jsonl',labels)
    ds['files']['evaluation/answers.jsonl']=file_hash(data/'evaluation/answers.jsonl')
    ds['files']['shards/00000.jsonl']='shard'
    atomic_json(data/'manifest.json',ds)
    return ds,entries,pins,labels


def publish(root,entry,sha,labels,campaign='one'):
    slug=entry['slug'];repo=entry['repo_id'];home=root/'runs'/campaign/slug
    bm=home/'bench';point=bm/'batch-001'
    atomic_json(point/'metrics.json',dict(run_digest='bench',parity_passed=True,throughput_questions_s=2,protocol_digest='p'))
    atomic_json(point/'complete.json',dict(run_digest='bench',metrics_sha256=file_hash(point/'metrics.json')))
    atomic_json(bm/'profile.json',dict(selected={'batch_size':1},inputs={'dataset_sha256':ms.ZIP_HASH,'profile':{'revision':sha,'repo_id':repo}}))
    shard=home/'production/00000';shard.mkdir(parents=True)
    pred=[dict(id=r['id'],grafico=r['grafico'],status='ok',response=r['resposta'],model_id=repo,revision=sha,protocol_digest='p',run_digest='prod') for r in labels]
    lines(shard/'predictions.jsonl',pred)
    atomic_json(shard/'run.json',dict(mode='production',items_sha256='shard',limit=0,run_digest='prod',protocol_digest='p'))
    atomic_json(shard/'metrics.json',dict(run_digest='prod',protocol_digest='p'))
    atomic_json(shard/'complete.json',dict(run_digest='prod',sha256=file_hash(shard/'predictions.jsonl'),metrics_sha256=file_hash(shard/'metrics.json')))
    consolidate(home/'production',home/'validated',root/'data',slug,repeats=2)
    return home/'validated'


@unittest.skipUnless(importlib.util.find_spec('pyarrow'),'Parquet integration requires pyarrow')
class MilestoneTests(unittest.TestCase):
    def test_verified_threshold_duplicate_integrity_and_ack(self):
        with TemporaryDirectory() as tmp,patch.object(ms,'EXPECTED_MODELS',4),patch.object(ms,'EXPECTED_N',2):
            root=Path(tmp);ds,entries,pins,labs=fixtures(root)
            for r in entries:
                publish(root,r,pins[r['slug']]['revision'],labs)
            extra=publish(root,entries[0],pins['m0']['revision'],labs,'two')
            state=ms.run(root)
            self.assertEqual(state['verified_count'],4)
            self.assertEqual(state['pending_delivery'],[4])
            self.assertEqual(len(state['duplicate_validations']['m0']),2)
            self.assertIn('Model3',(root/'reports/marcos/marco-04.md').read_text())
            with self.assertRaises(ValueError):
                ms.run(root,ack_count=8)
            with patch.object(ms,'audit',side_effect=AssertionError('Unexpected full read')):
                self.assertEqual(ms.run(root,ack_count=4)['acknowledged_counts'],[4])
            broken=root/'runs/one/m1/validated/predictions.parquet';broken.write_bytes(b'bad')
            state=ms.run(root)
            self.assertEqual((state['verified_count'],state['historical_count']),(3,4))
            self.assertTrue(state['integrity_alerts'])
            self.assertFalse(state['pending_delivery'])
            self.assertEqual(state['acknowledged_counts'],[4])

    def test_fake_completion_and_calibration_excluded(self):
        with TemporaryDirectory() as tmp,patch.object(ms,'EXPECTED_MODELS',4),patch.object(ms,'EXPECTED_N',2):
            root=Path(tmp);fixtures(root)
            atomic_json(root/'runs/run/m1/bench/complete.json',dict(n=2))
            self.assertEqual(ms.run(root)['verified_count'],0)
            atomic_json(root/'runs/run/m2/validated/complete.json',dict(n=2))
            state=ms.run(root)
            self.assertTrue(state['integrity_alerts'])
            self.assertEqual(state['verified_count'],0)


if __name__=='__main__':unittest.main()
