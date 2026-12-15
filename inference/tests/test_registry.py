from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.error import HTTPError

from v2.models import atomic_json
from v2.registry import architecture_identity, build_queue, probe, resolve


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.catalog=[dict(slug='small',repo_id='Org/Small',family='Qwen',stage=1,weights_gb=1.8),
                      dict(slug='large',repo_id='Org/Large',family='Gemma',stage=3,weights_gb=240)]
        atomic_json(self.root/'data/catalog.json', self.catalog)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pin_config_only_and_immutable_retries(self):
        calls=[]
        failed=True
        def read(url,token):
            calls.append(url)
            is_large='Org/Large' in url
            revision=('b' if is_large else 'a')*40
            if '/api/models/' in url:
                return json.dumps({'sha':revision,'siblings':[{'rfilename':'model.safetensors'}]}).encode()
            self.assertTrue(url.endswith('/'+revision+'/config.json'))
            if is_large and failed:
                raise HTTPError(url,403,'Forbidden',{},BytesIO(b''))
            return b'{"model_type":"mock","architectures":["MockForConditionalGeneration"]}'

        first=probe(self.root,1,read)
        self.assertEqual(first['models']['large']['state'],'blocked')
        self.assertEqual(first['models']['large']['revision'],'b'*40)
        self.assertEqual(first['models']['small']['state'],'pinned')
        calls.clear()
        failed=False
        full=probe(self.root,1,read)
        self.assertEqual(full['models']['large']['state'],'pinned')
        self.assertEqual(len(calls),2)
        self.assertIn('/revision/'+'b'*40,calls[0])
        calls.clear()
        probe(self.root,1,read)
        self.assertEqual(calls,[])
        full_config=self.root/full['models']['small']['config_path']
        full_config.write_text('{}')
        with self.assertRaisesRegex(ValueError,'Frozen config modified'):
            probe(self.root,1,read)

    def test_custom_config_preserves_prior_registry_pins(self):
        name='LLaVAOneVision1_5_ForConditionalGeneration'
        custom={'architectures':[name], 'auto_map':{
            'AutoConfig':'configuration_llavaonevision1_5.Llavaonevision1_5Config',
            'AutoModel':'modeling_llavaonevision1_5.'+name, 'AutoModelForCausalLM':'modeling_llavaonevision1_5.'+name}}
        fixes=[('4','ae6819dedee37f667accb33cd4bed14a14eec147'),('8','e137910552d616eb0f7305147ca054311a90c542')]
        for size,sha in fixes:
            row=dict(self.catalog[0],repo_id=f'lmms-lab/LLaVA-OneVision-1.5-{size}B-Instruct')
            def reader(url,_):
                self.assertIn(sha,url)
                return json.dumps({'sha':sha} if '/api/models/' in url else custom).encode()
            repaired=resolve(self.root,row,{'state':'blocked','revision':sha},None,reader)
            self.assertEqual(repaired['revision'],sha)
            self.assertEqual(repaired['state'],'pinned')
            self.assertEqual(repaired['model_type'],name)
            self.assertEqual(repaired['model_type_source'],'auto_map.AutoModelForCausalLM')
        self.assertEqual(architecture_identity({'architectures':[name]}),(name,'architectures'))
        with self.assertRaisesRegex(ValueError,'identifiable'):
            architecture_identity({'auto_map':{'AutoConfig':'mod.OnlyConfig'}})

    def test_queue_without_submission(self):
        def read(url, token):
            return b'{"model_type":"qwen2_vl"}' if 'resolve' in url else json.dumps({'sha':'a'*40}).encode()
        probe(self.root,1,read)
        prof=self.root/'profiles.json'
        atomic_json(prof,{'small':dict(approved=True,python='/venv/model/bin/python',node='cluster-node4',gpus=1)})
        queue=build_queue(self.root,prof)
        self.assertEqual([r['state'] for r in queue],['ready_for_calibration','blocked'])
        self.assertIn('pipeline',queue[0]['argv'])
        self.assertIn('a'*40,queue[0]['argv'])
        self.assertNotIn('sbatch',queue[0]['argv'])
        self.assertEqual(queue,json.loads((self.root/'manifests/calibration-queue.json').read_text()))


if __name__=='__main__':
    unittest.main()
