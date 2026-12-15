import os
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from v2 import dispatch


class DispatchTests(unittest.TestCase):
    def setUp(self):
        # Admission tests supply their own hardware view and cannot query the real QoS controller.
        qos=patch('v2.qos_gpu.controller_view',return_value='')
        qos.start();self.addCleanup(qos.stop)
        self.spec=dict(stage='smoke',gpus=1,partition='short-simple',qos='simple',time='04:00:00',cpus=4,mem='16G',
                       campaign='pilot',slug='x',repo_id='X/X',python='/env/bin/python')
        self.nodes='\n'.join(f'NodeName=cluster-node{i} State={s} CPUTot=64 CPUAlloc=8 RealMemory=126000 AllocMem=8000 CfgTRES=cpu=64,gres/gpu=2 AllocTRES=cpu=8,gres/gpu={g} Gres=gpu:2 Partitions=short-simple,short-complex' for i,s,g in [(3,'MIXED',1),(4,'IDLE',0),(5,'IDLE+DRAIN',0)])
        self.parts='PartitionName=short-simple State=UP MaxTime=2-00:00:00 AllowQos=simple\nPartitionName=short-complex State=UP MaxTime=2-00:00:00 AllowQos=complex'

    def test_resource_discovery_and_immediate_only(self):
        opts=dispatch.candidates(self.spec,self.nodes,self.parts,['cluster-node3'])
        self.assertEqual([r['node'] for r in opts],['cluster-node3','cluster-node4','cluster-node3','cluster-node4'])
        scale=dispatch.candidates({**self.spec,'stage':'scaling'},self.nodes,self.parts)
        self.assertEqual({r['node'] for r in scale},{'cluster-node4'})
        cmd=dispatch.immediate_cmd(Path('/v2'),self.spec,opts[0],Path('spec.json'),'unique')
        self.assertEqual(cmd[:2],['srun','--immediate=1'])
        self.assertNotIn('sbatch',cmd)
        self.assertFalse(dispatch.candidates({**self.spec,'mem':'700G'},self.nodes,self.parts))
        self.assertFalse(dispatch.candidates({**self.spec,'time':'3-00:00:00'},self.nodes,self.parts))

    def test_slurm22_allocation_and_local_gpu_guard(self):
        cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,get_device_name=lambda i:'RTX',
                             get_device_properties=lambda i:SimpleNamespace(total_memory=100))
        with patch.dict(os.environ,{'SLURM_JOB_ID':'222'}),patch('socket.gethostname',return_value='cluster-node4'),patch.object(dispatch,'query',return_value='JobId=222 JobState=RUNNING NodeList=cluster-node4 TRES=cpu=4,node=1,billing=4,gres/gpu=1'):
            self.assertEqual(dispatch.require_allocation(SimpleNamespace(cuda=cuda)),[dict(name='RTX',bytes=100)])
            with self.assertRaises(RuntimeError):
                dispatch.require_allocation(SimpleNamespace(cuda=cuda),gpu_count=2)
        with patch('socket.gethostname',return_value='laptop'):
            with self.assertRaises(RuntimeError):dispatch.require_allocation(None)
        with self.assertRaises(ValueError):
            dispatch.no_offload({**self.spec,'cpu_offload_gib':4})

    def test_cuda_unavailable_fences_node_and_preserves_next_offer(self):
        cuda=SimpleNamespace(device_count=lambda:0,is_available=lambda:False)
        torch=SimpleNamespace(cuda=cuda,__version__='2.9',version=SimpleNamespace(cuda='12.8'))
        record=dict(JobId='37111',NodeList='cluster-node3',TRES='cpu=4,gres/gpu=1',JobState='RUNNING')
        with TemporaryDirectory() as temp:
            root=Path(temp);path=root/'manifests/offers/neutral/node-work.json'
            with patch.dict(sys.modules,{'torch':torch}),patch.dict(os.environ,{'SLURM_JOB_ID':'37111','CUDA_VISIBLE_DEVICES':'0'},clear=True),patch('socket.gethostname',return_value='cluster-node3'),patch.object(dispatch,'allocation_record',return_value=record),patch.object(dispatch,'smi_status',return_value={'returncode':9,'output':'Failed to initialize NVML: Driver/library version mismatch'}),patch('v2.scheduler.run_gpu',side_effect=AssertionError("model would have loaded")),patch.object(dispatch.time,'time',return_value=1000):
                self.assertEqual(dispatch.allocated(root,self.spec,path),dispatch.INCOMPATIBLE)
            proof=json.loads(path.with_suffix('.start.json').read_text())
            self.assertEqual([proof[k] for k in ('job','host','state','category','allocated_gpus','visible_gpus','torch_cuda')],
                             ['37111','cluster-node3','incompatible','cuda_access',1,0,'12.8'])
            self.assertEqual(proof['visibility_env']['CUDA_VISIBLE_DEVICES'],'0')
            self.assertEqual(json.loads((root/proof['event']).read_text())['smi']['returncode'],9)
            with patch.object(dispatch.time,'time',return_value=1030):
                self.assertTrue(dispatch.recent_access_failure(root,self.spec,'cluster-node3',2))
                self.assertFalse(dispatch.recent_access_failure(root,self.spec,'cluster-node4',1))
                with patch('socket.gethostname',return_value='slurm-client1'),patch.dict(os.environ,{},clear=True),patch.object(dispatch,'stage_ready',return_value=(True,'ok')),patch.object(dispatch,'query',side_effect=['--immediate',self.nodes,self.parts,'cluster-node3']),patch('v2.models.claim'),patch.object(dispatch,'attempt',return_value=0) as attempt:
                    self.assertEqual(dispatch.dispatch_gpu(root,{**self.spec,'node':'cluster-node3'}),0)
                    self.assertEqual(attempt.call_args.args[2]['node'],'cluster-node4')
            with patch.object(dispatch.time,'time',return_value=1180):
                self.assertFalse(dispatch.recent_access_failure(root,self.spec,'cluster-node3',1))

    def test_unverified_allocation_remains_a_hard_error_without_hardware_claim(self):
        with TemporaryDirectory() as temp,patch.dict(sys.modules,{'torch':SimpleNamespace()}),patch.dict(os.environ,{'SLURM_JOB_ID':'37111'},clear=True),patch('socket.gethostname',return_value='cluster-node3'),patch.object(dispatch,'allocation_record',return_value={'JobState':'PENDING'}),patch.object(dispatch,'smi_status',side_effect=AssertionError("diagnostic ran without allocation")):
            root=Path(temp)
            with self.assertRaisesRegex(RuntimeError,'Slurm did not confirm'):
                dispatch.allocated(root,self.spec,root/'spec.json')
            self.assertFalse((root/'manifests/hardware').exists())

    def test_lazy_init_failure_scoped_to_runtime_and_gpu_count(self):
        def broken(_):
            raise RuntimeError('CUDA driver initialization error '+800*'x')
        cuda=SimpleNamespace(device_count=lambda:1,is_available=lambda:True,get_device_name=broken)
        gpu=SimpleNamespace(cuda=cuda,__version__='2',version=SimpleNamespace(cuda='12'))
        with TemporaryDirectory() as temp,patch.dict(sys.modules,{'torch':gpu}),patch.dict(os.environ,{'SLURM_JOB_ID':'12'},clear=True),patch('socket.gethostname',return_value='cluster-node4'),patch.object(dispatch,'allocation_record',return_value={'JobState':'RUNNING','NodeList':'cluster-node4','TRES':'gres/gpu=1'}),patch.object(dispatch,'smi_status',return_value={'returncode':0,'output':'0, RTX, GPU-abc, 550'}):
            root=Path(temp)
            self.assertEqual(dispatch.allocated(root,self.spec,root/'spec.json'),78)
            proof=json.loads((root/'spec.start.json').read_text())
            self.assertEqual(proof['phase'],'device_properties')
            self.assertEqual(proof['error_type'],'RuntimeError')
            self.assertLessEqual(len(proof['reason']),350)
            self.assertTrue(dispatch.recent_access_failure(root,self.spec,'cluster-node4',1))
            self.assertFalse(dispatch.recent_access_failure(root,{**self.spec,'python':'/other'},'cluster-node4',1))
            self.assertFalse(dispatch.recent_access_failure(root,self.spec,'cluster-node4',2))

    def test_pending_cancellation_exact_name_and_identity(self):
        with patch.object(dispatch,'query',return_value='567|unique|PENDING\n568|other|PENDING'),patch('subprocess.run') as cancel:
            self.assertTrue(dispatch.cancel_pending('unique','gwam'))
            self.assertEqual(cancel.call_args.args[0],['scancel','--user','gwam','--state=PENDING','--name','unique','567'])
        with patch.object(dispatch,'query',return_value='567|unique|RUNNING'),patch('subprocess.run') as cancel:
            self.assertFalse(dispatch.cancel_pending('unique','gwam'))
            cancel.assert_not_called()

    def test_cache_probe_uses_isolated_gpu_report_and_leaves_shards_untouched(self):
        with TemporaryDirectory() as temp, patch.dict(sys.modules,{'torch':SimpleNamespace()}), \
             patch.dict(os.environ,{'SLURM_JOB_ID':'123'},clear=True), \
             patch.object(dispatch,'require_allocation',return_value=[{'name':'RTX','bytes':100}]), \
             patch('v2.topology.memory_sample',side_effect=lambda _,d:d),patch('v2.topology.observed'), \
             patch.object(dispatch,'gpu_compatible',return_value=True),patch.object(dispatch,'stage_ready',return_value=(True,'ready')), \
             patch('v2.visual_cache_probe.main',return_value=0) as probe,patch.object(dispatch,'process_shards') as prod:
            root=Path(temp)
            for slug,prefix in [('qwen3-5-0-8b','qwen'),('qwen3-vl-2b','qwen3-vl-2b')]:
                self.assertEqual(dispatch.allocated(root,{**self.spec,'slug':slug,'stage':'visual-cache'},root/'spec.json'),0)
                probe.assert_called_with(['--root',str(root),'--slug',slug,'--sample','smoke','--out',
                                          str(root/f'reports/visual-cache/{prefix}-smoke-123')])
            prod.assert_not_called()

    def test_busy_job_falls_through_to_alternative(self):
        with TemporaryDirectory() as tmp:
            with patch('socket.gethostname',return_value='slurm-client2'),patch.dict(os.environ,{},clear=True),patch.object(dispatch,'stage_ready',return_value=(True,'ok')),patch.object(dispatch,'query',side_effect=['--immediate',self.nodes,self.parts]),patch('v2.models.claim'),patch.object(dispatch,'attempt',side_effect=[75,0]) as run:
                result=dispatch.dispatch_gpu(Path(tmp),self.spec)
                self.assertEqual(result,0)
                actual=[c.args[2]['node'] for c in run.call_args_list]
                self.assertEqual(actual,['cluster-node4','cluster-node3'])

    def test_parallel_shards_skip_busy_and_resume(self):
        from v2.models import atomic_json,lock
        with TemporaryDirectory() as temp:
            root=Path(temp)
            campaign=self.spec["campaign"];slug=self.spec["slug"]
            data=root/'data/shards';data.mkdir(parents=True)
            for i in range(3):(data/f'{i:05d}.jsonl').touch()
            prod=root/'runs'/campaign/slug/'production'
            guard=root/'manifests/dispatch'/campaign/slug/'shard-locks/00001.lock'
            emitted=[]
            def worker(spec,_):
                idx=int(os.environ['SLURM_ARRAY_TASK_ID'])
                emitted.append(idx)
                atomic_json(prod/f'{idx:05d}/complete.json',{'n':1})
                return 0
            with lock(guard):
                rc=dispatch.process_shards(root,{**self.spec,"stage":"model"},worker)
            self.assertEqual((rc,emitted),(75,[0,2]))
            rc=dispatch.process_shards(root,{**self.spec,"stage":"production","indices":[1]},worker)
            self.assertEqual((rc,emitted),(0,[0,2,1]))
            self.assertEqual(dispatch.process_shards(root,{**self.spec,"stage":"production","indices":[1]},worker),0)
            self.assertEqual(emitted,[0,2,1])

    def test_no_submission_before_prerequisite(self):
        with patch('socket.gethostname',return_value='slurm-client2'),patch.dict(os.environ,{},clear=True),patch.object(dispatch,'query',return_value='--immediate'),patch.object(dispatch,'stage_ready',return_value=(False,'not ready')),patch.object(dispatch,'attempt') as run:
            self.assertEqual(dispatch.dispatch_gpu(Path('/tmp'),self.spec),75)
            run.assert_not_called()


class AllocationIdentityTest(unittest.TestCase):
    def test_multiline_command_in_a_single_allocation(self):
        text="JobId=37532 JobState=RUNNING NodeList=cluster-node4 TRES=cpu=1 Command=python -c import json\nfrom pathlib import Path\nx=3"
        with patch.dict(os.environ,{},clear=True),patch.object(dispatch,"query",return_value=text):
            self.assertEqual(dispatch.allocation_record("37532")["JobState"],"RUNNING")
            with self.assertRaises(RuntimeError):
                dispatch.allocation_record("42")

    def test_master_is_also_the_last_array_elements_numeric_id(self):
        raw = ("JobId=36217 ArrayJobId=36217 ArrayTaskId=3 JobState=RUNNING\n"
               "JobId=36218 ArrayJobId=36217 ArrayTaskId=0 JobState=COMPLETED")
        with patch.dict(os.environ,{"SLURM_ARRAY_JOB_ID":"36217","SLURM_ARRAY_TASK_ID":"3"}),patch.object(dispatch,"query",return_value=raw) as query:
            self.assertEqual(dispatch.allocation_record("36217")["JobState"],"RUNNING")
            query.assert_called_once_with("scontrol","show","job","36217_3","-o")


if __name__=='__main__':unittest.main()
