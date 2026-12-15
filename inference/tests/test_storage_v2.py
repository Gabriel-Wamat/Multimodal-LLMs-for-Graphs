import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from v2.data import file_hash, lines, write_json
from v2.storage import consolidate, grade, check_marker


class ScoringTest(unittest.TestCase):
    def test_decimal_boundaries_and_locale(self):
        label=dict(id='X',correcao='tolerância',valor=-73870.0,tol_segura=.1)
        self.assertTrue(grade(label,'−73.870')[0])
        self.assertTrue(grade(label,'−66.483')[0])
        self.assertFalse(grade(label,'−66.482')[0])
        self.assertFalse(grade(label,'O valor é −73.870')[0])
        self.assertTrue(grade({**label,'valor':0},'0')[0])
        self.assertFalse(grade({**label,'valor':0},'1')[0])

    def test_missing_and_list(self):
        label=dict(id='X',correcao='tolerância',valor=None,tol_segura=None,resposta='não há')
        self.assertTrue(grade(label,'NÃO HÁ.')[0])
        self.assertFalse(grade(label,'0')[0])
        self.assertFalse(grade(label,'')[0])
        label=dict(id='Y',correcao='exata',formato='lista',resposta='A, B')
        self.assertTrue(grade(label,'A; B')[0])
        self.assertFalse(grade(label,'B, A')[0])

    def make_model(self, root):
        data=root/'data'
        (data/'evaluation').mkdir(parents=True)
        write_json(data/'catalog.json',[{'slug':'test','repo_id':'Test/Test'}])
        labels=[dict(id=f'q{s}',grafico=f'g{s}',par=0,lado=s,tipo='barras',faixa='fácil',nivel='N2',
                     formato='sim/não',resposta=a,pergunta_do_par=True,pergunta='x?',correcao='exata')
                for s,a in [('A','Sim'),('B','Não')]]
        lines(data/'evaluation/answers.jsonl',labels)
        manifest=dict(questions=2,dataset_sha256='ds',workbook_sha256='workbook',files={'shards/00000.jsonl':'items'})
        for k in ('catalog.json','evaluation/answers.jsonl'):manifest['files'][k]=file_hash(data/k)
        write_json(data/'manifest.json',manifest)
        array=root/'array'/'shard'
        array.mkdir(parents=True)
        pred=[dict(id=r['id'],grafico=r['grafico'],response=r['resposta'],revision='a'*40,model_id='Test/Test',
                   output_token_ids=[1],protocol_digest='proto',run_digest='run') for r in labels]
        lines(array/'predictions.jsonl',pred)
        write_json(array/'run.json',dict(mode='production',items_sha256='items',limit=0,run_digest='run',protocol_digest='proto'))
        write_json(array/'metrics.json',dict(run_digest='run',protocol_digest='proto'))
        write_json(array/'complete.json',dict(run_digest='run',sha256=file_hash(array/'predictions.jsonl'),
                                             metrics_sha256=file_hash(array/'metrics.json')))
        return data,array

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'),'Parquet integration requires pyarrow')
    def test_roundtrip_recovery_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            data,arr=self.make_model(base)
            out=base/'final'
            m=consolidate(arr.parent,out,data,'test',repeats=3)
            self.assertEqual(m['n'],2)
            self.assertEqual(json.loads((out/'metrics.json').read_text())['contrastive']['accuracy'],1.0)
            self.assertEqual(consolidate(arr.parent,out,data,'test',repeats=3),m)
            with (out/'predictions.parquet').open('ab') as f:f.write(b'x')
            with self.assertRaisesRegex(ValueError,'Corrupt published'):
                check_marker(out,'test')

    def test_missing_predictions_block_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            data,arr=self.make_model(base)
            path=arr/'predictions.jsonl'
            path.write_text(path.read_text().splitlines()[0]+'\n')
            c=json.loads((arr/'complete.json').read_text())
            c['sha256']=file_hash(path)
            write_json(arr/'complete.json',c)
            with self.assertRaisesRegex(ValueError,'Incomplete model'):
                consolidate(arr.parent,base/'final',data,'test',repeats=3)
            self.assertFalse((base/'final'/'complete.json').exists())


if __name__=='__main__':
    unittest.main()
