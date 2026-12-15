import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from v2 import dispatch
from v2.models import atomic_json,read


class AdmissionCooldown(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.spec=dict(stage="calibrate",slug="m1",campaign="c",gpus=1,cpus=4,mem="32G",time="01:00:00")
        self.offer=dict(node="cluster-node3",partition="long-complex",qos="complex",free_gpus=1,free_cpus=28,free_ram_mib=63000,state="MIXED",gres="gpu:2")
    @staticmethod
    def refusal(root,spec,offer,admitted,denied):
        denied("srun: error: Unable to allocate resources: Immediate execution impossible, insufficient priority")
        return 75
    def test_same_shape_across_models_waits_only_45_seconds(self):
        with patch.object(dispatch,"launch_immediately",side_effect=self.refusal) as launch:
            self.assertEqual(dispatch.attempt(self.root,self.spec,self.offer),75)
            self.assertEqual(dispatch.attempt(self.root,{**self.spec,"slug":"another","campaign":"different"},self.offer),75)
            self.assertEqual(launch.call_count,1)
            path,_=dispatch.resource_shape(self.root,self.spec,self.offer)
            state=read(path);state["denied_at"]=time.time()-46;atomic_json(path,state)
            dispatch.attempt(self.root,self.spec,self.offer)
            self.assertEqual(launch.call_count,2)
    def test_each_capacity_and_shape_change_is_immediately_eligible(self):
        with patch.object(dispatch,"launch_immediately",side_effect=self.refusal) as launch:
            dispatch.attempt(self.root,self.spec,self.offer)
            for k,v in dict(node="cluster-node6",partition="short-complex",qos="simple",free_gpus=2,free_cpus=29,free_ram_mib=64000,state="IDLE",gres="gpu:3").items():
                dispatch.attempt(self.root,self.spec,{**self.offer,k:v})
            for k,v in dict(cpus=8,gpus=2,mem="64G",time="02:00:00").items():
                dispatch.attempt(self.root,{**self.spec,k:v},self.offer)
            self.assertEqual(launch.call_count,13)
    def test_capacity_round_trip_invalidates_an_earlier_denial(self):
        with patch.object(dispatch,"launch_immediately",side_effect=self.refusal) as launch:
            for available in (1,2,1):
                dispatch.attempt(self.root,self.spec,{**self.offer,"free_gpus":available})
            self.assertEqual(launch.call_count,3)
    def test_stable_priority_waits_one_recalculation_and_wakes_on_queue_change(self):
        spec={**self.spec,"priority_view":"one"}
        path,_=dispatch.resource_shape(self.root,spec,self.offer)
        with patch.object(dispatch,"launch_immediately",side_effect=self.refusal) as launch:
            dispatch.attempt(self.root,spec,self.offer)
            state=read(path)
            atomic_json(path,{**state,"denied_at":time.time()-90})
            dispatch.attempt(self.root,spec,self.offer)
            self.assertEqual(launch.call_count,1)
            dispatch.attempt(self.root,{**spec,"priority_view":"two"},self.offer)
            self.assertEqual(launch.call_count,2)
            atomic_json(path,{**read(path),"denied_at":time.time()-301})
            dispatch.attempt(self.root,{**spec,"priority_view":"two"},self.offer)
            self.assertEqual(launch.call_count,3)
            dispatch.attempt(self.root,{**spec,"priority_view":"two"},{**self.offer,"free_gpus":3})
            self.assertEqual(launch.call_count,4)
    def test_priority_views_ignore_order_and_our_transient_gpu_requests(self):
        from v2.fleet import priority_view
        entries=["13|short|complex|530|Priority|other","24|long|simple|101|Resources|job"]
        with patch("subprocess.check_output",side_effect=["\n".join(entries),"\n".join([*reversed(entries),"11|long|simple|10|None|v2-now-ff"]),""]):
            first=priority_view()
            self.assertEqual(first,priority_view())
            self.assertNotEqual(first,priority_view())
    def test_non_admission_failures_and_worker_preemptions_do_not_cool(self):
        with patch.object(dispatch,"launch_immediately",return_value=75) as launch:
            for _ in range(2): dispatch.attempt(self.root,self.spec,self.offer)
            self.assertEqual(launch.call_count,2)
        with patch.object(dispatch,"launch_immediately",return_value=1) as launch:
            for _ in range(2):dispatch.attempt(self.root,self.spec,self.offer)
            self.assertEqual(launch.call_count,2)
