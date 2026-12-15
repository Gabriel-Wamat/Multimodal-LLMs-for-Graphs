import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from v2 import dispatch,topology
from v2.data import file_hash
from v2.models import atomic_json,read


class TopologyTest(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.spec=dict(repo_id="test/model",slug="m",campaign="run",weights_gb=65,partition="short-simple",
                       qos="simple",gpus=1,campaign_gpus=4,batches=[1,2],repeats=3,revision="a"*40,
                       stage="model",cpus=2,mem="8G",time="00:30:00",python="/env/python",
                       auto_hardware=True)
        self.devices=[{"name":"RTX 3090","bytes":24*2**30,"free_bytes":23*2**30}]*3

    def test_only_suitable_free_slurm_counts_and_fit_first(self):
        nodes='NodeName=cluster-node3 State=MIXED CPUEfctv=30 CPUAlloc=0 RealMemory=126000 AllocMem=0 CfgTRES=gres/gpu=3 AllocTRES=gres/gpu=0 Partitions=short-complex,short-simple'
        parts='PartitionName=short-complex State=UP MaxTime=1-00:00:00 AllowQos=complex\nPartitionName=short-simple State=UP MaxTime=1-00:00:00 AllowQos=simple'
        topology.observed(self.root,"cluster-node3",self.devices[:1],123)
        variants=topology.variants(self.root,self.spec,nodes,parts,[],dispatch.candidates)
        self.assertEqual((variants[0]["requested_gpus"],variants[0]["partition"]),(3,"short-complex"))
        self.assertTrue(all(v["requested_gpus"]<=3 for v in variants))
        self.assertFalse(any(v["requested_gpus"]>2 and v["qos"]=="simple" for v in variants))
        legacy={**self.spec,"repo_id":"Qwen/Qwen-VL-Chat"}
        self.assertTrue(all(v["requested_gpus"]==1 for v in topology.variants(self.root,legacy,nodes,parts,[],dispatch.candidates)))

    def test_free_memory_and_fallback_on_measured_cuda_oom(self):
        with patch('v2.scheduler.scientific_inputs',return_value={}):
            self.assertIsNone(topology.preflight(self.root,self.spec,self.devices))
            key=topology.key_for(self.root,self.spec,self.devices)
            topology.reject(self.root,self.spec,key,self.devices,"smoke")
            self.assertIn("exhausted",topology.preflight(self.root,self.spec,self.devices))
            freer=[{**d,"free_bytes":24*2**30} for d in self.devices]
            self.assertIsNone(topology.preflight(self.root,self.spec,freer))
            self.assertIn("below",topology.preflight(self.root,self.spec,self.devices[:2]))

    def test_promotion_retains_independent_trials_and_commits_profile_last(self):
        inp={"x":1}
        with patch('v2.scheduler.scientific_inputs',return_value=inp):
            key=topology.key_for(self.root,self.spec,self.devices)
            changed=topology.key_for(self.root,self.spec,[{**d,"name":"GPU2"} for d in self.devices])
            self.assertNotEqual(changed,key)
            trial=topology.path_for(self.root,self.spec,key)
            point=trial/"bench/batch-001"
            atomic_json(trial/'smoke/complete.json',{"n":24})
            atomic_json(trial/'bench/profile.json',dict(inputs=inp,selected={"batch_size":1},machine={}))
            atomic_json(point/'metrics.json',dict(mode="benchmark",parity_passed=True,throughput_questions_s=1,run_digest='r',n=846))
            rows=[dict(id=str(i),model_id=self.spec["repo_id"],revision=self.spec["revision"],parity_key="k",response="yes",
                       output_token_ids=[1],input_ids_hash="a",protocol_digest="p") for i in range(846)]
            (point/'predictions.jsonl').write_text("".join(json.dumps(r)+"\n" for r in rows))
            (self.root/"data").mkdir()
            (self.root/"data/benchmark.jsonl").write_text("".join(json.dumps({"id":r["id"]})+"\n" for r in rows))
            marker=dict(n=846,run_digest='r',metrics_sha256=file_hash(point/'metrics.json'),sha256='broken')
            atomic_json(point/'complete.json',marker)
            with self.assertRaisesRegex(ValueError,'Damaged'):topology.promote(self.root,self.spec,key)
            self.assertFalse((trial.parent.parent/'bench').exists())
            marker['sha256']=file_hash(point/'predictions.jsonl');atomic_json(point/'complete.json',marker)
            topology.promote(self.root,self.spec,key)
            self.assertTrue((trial.parent.parent/'bench').is_symlink())
            self.assertEqual(read(trial.parent.parent/'hardware-profile.json')['key'],key)


    def test_production_oom_retains_partial_and_isolates_restart(self):
        base=self.root/"runs/run/m"
        point=base/"production/00001/predictions.jsonl"
        atomic_json(point,{"id":"partial"})
        spec={**self.spec,"fleet_group":"run"}
        pressure=[{**d,"free_bytes":18*2**30} for d in self.devices]
        self.assertEqual(topology.record_production_oom(self.root,spec,pressure),78)
        self.assertFalse((base/"hardware-restart.json").exists())
        self.assertEqual(topology.record_production_oom(self.root,spec,self.devices),75)
        campaign,retired=topology.continuation(self.root,"run","m",spec["revision"])
        self.assertNotEqual(campaign,"run")
        self.assertEqual(len(retired),1)
        self.assertEqual(point.read_text().strip(),'{\n  "id": "partial"\n}')
        self.assertFalse((self.root/"runs"/campaign/"m/production").exists())
        self.assertIn("previously exhausted",topology.preflight(self.root,{**spec,"excluded_shapes":[retired[0]["shape"]]},self.devices))

    def test_measured_per_device_pressure_preserves_ordinal(self):
        base=self.root/"runs/run/m"
        atomic_json(base/"bench/profile.json",dict(selected=dict(batch_size=1)))
        atomic_json(base/"bench/batch-001/metrics.json",dict(per_gpu_peak_reserved_bytes=[1,2,24*2**30],
                    resources=dict(gpus=["RTX 3090"]*3)))
        self.assertIn("below",topology.measured_pressure(base,self.devices))
