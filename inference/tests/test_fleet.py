import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from v2 import fleet
from v2.models import atomic_json, lock, manifest_path, read


class FleetTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        (self.root/'profiles').mkdir()
        (self.root/'profiles/data-python.txt').write_text('/usr/bin/python3\n')
        self.item=dict(slug='small',stage=1,weights_gb=1,family='Qwen',repo_id='A/B')
        self.pin=dict(state='pinned',revision='a'*40,model_type='qwen3_vl')
        atomic_json(self.root/'data/catalog.json',[self.item])
        atomic_json(self.root/'manifests/registry.json',{'models':{'small':self.pin}})
        self.spec=fleet.resource_plan(self.root,self.item,self.pin)
        self.run=self.root/'runs'/self.spec['campaign']/'small'

    def test_profiles_overlays_and_roster_with_blocked_config(self):
        self.assertEqual(self.spec['repeats'],3)
        bad=fleet.resource_plan(self.root,self.item,{})
        self.assertIsNone(bad['revision'])
        custom=fleet.resource_plan(self.root,{**self.item,'repo_id':'lmms-lab/LLaVA-OneVision-1.5-8B'},self.pin)
        self.assertEqual(Path(custom['python']),self.root/'envs/custom/bin/python')
        legacy=fleet.resource_plan(self.root,{**self.item,'repo_id':'Qwen/Qwen-VL-Chat'},self.pin)
        self.assertEqual(legacy['batches'],[1])
        multi=fleet.resource_plan(self.root,{**self.item,'weights_gb':200},self.pin)
        self.assertGreaterEqual(multi['campaign_gpus'],multi['gpus'])
        atomic_json(self.run/'bench/profile.json',{'inputs':{'profile':{'revision':'stale','repo_id':'A/B'}}})
        with self.assertRaisesRegex(ValueError,'Calibration profile'):fleet.resource_plan(self.root,self.item,self.pin)

    def test_finalize_proof_before_cleanup_and_idempotent_stamp(self):
        dest=self.run/'validated'
        marker=dest/'complete.json'
        source=str(dest.relative_to(self.root))
        proof=dict(slug='small',revision=self.pin['revision'],marker_sha256='abcd')
        atomic_json(self.root/'reports/marcos/ledger.json',dict(checks={source:dict(proof=proof)}))
        atomic_json(manifest_path(self.root,'A/B'),{})
        with patch('v2.runtime_stats.report') as timing, patch('v2.storage.consolidate') as write, patch('v2.milestones.run') as audit, patch('v2.models.cleanup') as cleanup:
            audit.return_value={'not_yet_verified':['small'],'integrity_alerts':[]}
            with self.assertRaisesRegex(ValueError,'audit'):fleet.finalize(self.root,'small')
            cleanup.assert_not_called()
            timing.assert_not_called()
            self.assertFalse((self.run/'fleet-finalized.json').exists())
            audit.return_value={'not_yet_verified':[],'integrity_alerts':[]}
            fleet.finalize(self.root,'small')
            write.assert_called_with(self.run/'production',dest,self.root/'data','small')
            timing.assert_called_once_with(self.root,self.spec['campaign'],'small')
            cleanup.assert_called_once_with(self.root,'A/B',marker,'small')
            self.assertEqual(read(self.run/'fleet-finalized.json')['marker_sha256'],'abcd')

    def test_restart_lease_and_busy_not_failure(self):
        token='b'*32
        task={'slug':'small','stage':'production','token':token,'created':0}
        state={'tasks':{token:task},'models':{'small':{}}}
        with lock(self.root/fleet.TASKS/token/'owner.lock'):
            fleet.reap(self.root,state,{},100,15)
            self.assertIn(token,state['tasks'])
        fleet.reap(self.root,state,{},101,15)
        self.assertEqual(state['tasks'],{})
        row=state['models']['small']
        self.assertEqual(row['next_try'],116)
        self.assertNotIn('production_failures',row)

    def test_task_receipt_retained_across_supervisor_death(self):
        token='a'*32
        folder=self.root/fleet.TASKS/token
        atomic_json(folder/'spec.json',{'stage':'model'})
        with patch('v2.dispatch.supervise',return_value=0) as work:
            self.assertEqual(fleet.dispatch_one(self.root,token),0)
            self.assertEqual(fleet.dispatch_one(self.root,token),0)
            work.assert_called_once_with(self.root,{'stage':'model'},wait_seconds=0)

    def test_production_walltime_uses_actual_shard_sizes_and_profile(self):
        atomic_json(self.run/'bench/profile.json',{"selected":{"batch_size":1}})
        metrics={"mode":"benchmark","parity_passed":True,"load_s":12,"warmup_s":4,"n":400,"throughput_questions_s":5,
                 "windows":[{"repeat":0,"n":400,"elapsed_s":100,"host_begin_s":1200,"host_end_s":1300},
                            {"repeat":1,"n":400,"elapsed_s":60,"host_begin_s":1302,"host_end_s":1362}]}
        atomic_json(self.run/'bench/batch-001/metrics.json',metrics)
        atomic_json(self.run/'bench/batch-001/complete.json',{"attempt":"clean"})
        atomic_json(self.run/'bench/batch-001/attempt-clean.json',{"attempt":"clean"})
        directory=self.root/"data/shards"
        directory.mkdir(parents=True)
        for idx in range(4):(directory/f"{idx:05d}.jsonl").write_text("{}\n"*1600)
        est=fleet.walltime(self.root,self.spec,[0,1,2,3])
        self.assertEqual((est["questions"],est["load_and_warmup_s"]),(6400,64))
        self.assertEqual(est["requested"],"00:40:00")
        self.assertEqual(est["calibration_questions_s"],4)
        self.assertEqual(est["calibration_rate_source"],"persisted_benchmark_window")

        atomic_json(self.run/'bench/profile.json',{"selected":{"batch_size":1},"distributed_profile_sha256":"a"*64})
        est=fleet.walltime(self.root,self.spec,[0,1,2,3])
        self.assertEqual(est["calibration_questions_s"],5)
        self.assertEqual(est["calibration_rate_source"],"distributed_benchmark_without_journal_io")

    def test_subset_does_not_block_dynamic_leader(self):
        missing=list(range(10))
        self.assertIsNone(fleet.choose_indices('model',missing,[],2))
        self.assertEqual(fleet.choose_indices('production',missing,[{'indices':None}],2),[9,8])
        self.assertEqual(fleet.choose_indices('production',missing,[{'indices':[0,1]}],2),[2,3])

    def test_older_cpu_job_adopted_without_sbatch(self):
        row={}
        with patch('v2.fleet.subprocess.run') as cmd:
            fleet.cpu_submit(self.root,row,[],'fetch',self.spec,{'v2-fetch-small':'35695'},100.)
            cmd.assert_not_called()
            self.assertEqual(row['cpu_job'],'35695')

    def test_sweep_spawns_prod_replica_and_still_prefetches_other_model(self):
        def create_checkpoint(slug):
            local={**self.item,'slug':slug,'repo_id':'A/'+slug}
            path=self.root/'weights'/slug
            path.mkdir(parents=True)
            atomic_json(manifest_path(self.root,local['repo_id']),dict(state='ready',snapshot=str(path),revision=self.pin['revision']))
            return local
        small=create_checkpoint('small')
        other=create_checkpoint('other')
        upcoming={**self.item,'slug':'third','repo_id':'A/third'}
        reg={x['slug']:self.pin for x in [small,other,upcoming]}
        atomic_json(self.root/'manifests/registry.json',{'models':reg})
        token='d'*32
        state={'tasks':{token:{'slug':'small','stage':'model','indices':None,'token':token,'created':10**12}},'models':{}}
        for i in range(5):
            atomic_json(self.root/'data/shards'/f'{i:05}.jsonl',{})
        profile=self.run/'bench/profile.json'
        atomic_json(profile,{'inputs':{'profile':{'repo_id':small['repo_id'],'revision':self.pin['revision']}}})
        spawned=[]
        def launch(root,state,spec,stage,indices):
            token=spec['slug']
            state['tasks'][token]=dict(slug=token,stage=stage,indices=indices)
            spawned.append((token,stage,indices))
            return Mock()
        with patch('v2.fleet.wait_reason',return_value=None),patch('v2.fleet.available_space',return_value=True),patch('v2.fleet.subprocess.check_output',return_value=''),patch('v2.fleet.launch_gpu',side_effect=launch),patch('v2.fleet.cpu_submit') as cpu:
            done=fleet.sweep(self.root,state,[small,other,upcoming],{},15)
        self.assertFalse(done)
        self.assertEqual(spawned,[('other','model',None),('small','production',[4,3,2,1])])
        self.assertEqual(cpu.call_args.args[3],'fetch')
        self.assertEqual(cpu.call_args.args[4]['slug'],'third')

    def test_one_available_slot_rotates_back_to_old_production_replica(self):
        fresh=[{**self.item,'slug':slug,'repo_id':'A/'+slug,'weights_gb':weight}
               for slug,weight in [('larger',3),('smaller',2)]]
        items=[*fresh,self.item]
        atomic_json(self.root/'manifests/registry.json',{'models':{i['slug']:self.pin for i in items}})
        atomic_json(self.root/'manifests/fleet/settings.json',{'dispatch_slots':2,'replicas_per_model':2,'shards_per_offer':2})
        for item in items:
            atomic_json(manifest_path(self.root,item['repo_id']),{'state':'ready','snapshot':'.','revision':self.pin['revision']})
        atomic_json(self.run/'bench/profile.json',{'inputs':{'profile':{'repo_id':self.item['repo_id'],'revision':self.pin['revision']}}})
        for i in range(5):
            atomic_json(self.root/'data/shards'/f'{i:05d}.jsonl',{})
        leader='d'*32
        state={'models':{'small':{'last_offer':10}},'tasks':{leader:{'token':leader,'slug':'small','stage':'model',
                                                                    'indices':None,'created':10**12}}}
        (self.root/'logs').mkdir()
        with patch('v2.fleet.wait_reason',return_value=None),patch('v2.fleet.subprocess.check_output',return_value=''),patch('v2.fleet.subprocess.Popen',return_value=Mock(pid=123)),patch('v2.fleet.walltime',return_value={'requested':'00:20:00','exceeds_upper_bound':False}):
            for expected,stage,indices in [('smaller','model',None),('larger','model',None),('small','production',[4,3])]:
                fleet.sweep(self.root,state,items,{},15)
                self.assertEqual(len(state['tasks']),2)
                token=next(t for t in state['tasks'] if t!=leader)
                task=state['tasks'].pop(token)  # Free exactly one search slot for the next sweep.
                self.assertEqual((task['slug'],task['stage'],task['indices']),(expected,stage,indices))

    def test_download_window_includes_ready_checkpoints_between_immediate_offers(self):
        root=self.root
        second={**self.item, 'slug':'new','repo_id':'A/new'}
        items=[self.item, second]
        atomic_json(root/'manifests/registry.json',{'models':{i['slug']:self.pin for i in items}})
        atomic_json(root/'manifests/fleet/settings.json',{'prefetched_models':1})
        atomic_json(manifest_path(root,self.item['repo_id']),{'state':'ready','revision':self.pin['revision']})
        state={'tasks':{},'models':{self.item['slug']:{'next_try':10**12, 'state':'search_next_gpu'}}}
        with patch('v2.fleet.wait_reason',return_value=None),patch('v2.fleet.available_space',return_value=True),patch('v2.fleet.subprocess.check_output',return_value=''),patch('v2.fleet.cpu_submit') as submit:
            self.assertFalse(fleet.sweep(root,state,items,{},60))
            submit.assert_not_called()


if __name__=='__main__':
    unittest.main()
