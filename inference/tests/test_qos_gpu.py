"""Sanitized Slurm 22.05.3 fixture: artificial UIDs/names and numeric device counters only."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from v2 import dispatch,qos_gpu


SAMPLE="""
QOS=simple(1)
Account Limits
   1234
      MaxTRESPU=cpu=1(0),gres/gpu=10(0)
User Limits
   5678
      MaxTRESPU=cpu=48(0),gres/gpu=2(0)
   1234
      MaxTRESPU=cpu=48(8),mem=65536(0),gres/gpu=2(2)
QOS=complex(2)
Account Limits
User Limits
   1234
      MaxTRESPU=cpu=96(0),mem=512000(0),gres/gpu=4(0)
"""
SPEC={"stage":"smoke","partition":"short-simple","gpus":1,"time":"04:00:00","cpus":4,"mem":"24G"}
NODES="\n".join(f"NodeName=cluster-node{i} Partitions={parts} State=IDLE CPUTot=96 CPUAlloc=0 RealMemory=500000 AllocMem=0 CfgTRES=gres/gpu={count} AllocTRES=cpu=0" for i,parts,count in
                [(1,"short-simple,long-simple",1),(5,"short-simple,long-simple",2),(6,"short-simple,short-complex,long-complex",7)])
PARTS="\n".join(f"PartitionName={period}-{qos} AllowQos={qos} MaxTime=2-00:00:00 State=UP"
                for period in ("short","long") for qos in ("simple","complex"))


class QuotaTests(unittest.TestCase):
    def test_own_record_only_ambiguity_unknown_and_unlimited_fail_open(self):
        self.assertEqual(qos_gpu.parse(SAMPLE,1234),{"simple":{"limit":2,"used":2},"complex":{"limit":4,"used":0}})
        self.assertNotIn('complex',qos_gpu.parse(SAMPLE,5678))
        for ambiguous in ["gres/gpu=N(2)","gres/gpu=2","gres/gpu=2(2),gres/gpu=2(2)","gres/gpu=2(2)\nMaxTRESPU=gres/gpu=2(2)"]:
            result=qos_gpu.parse(SAMPLE.replace("gres/gpu=2(2)",ambiguous),1234)
            self.assertNotIn("simple",result);self.assertIn("complex",result)

    def test_no_credits_spent_on_exhausted_qos_then_simple_recovers(self):
        opts=dispatch.candidates(SPEC,NODES,PARTS)
        with tempfile.TemporaryDirectory() as t,patch.object(qos_gpu.os,"getuid",return_value=1234),patch.object(qos_gpu,"controller_view",side_effect=[SAMPLE,SAMPLE.replace("gres/gpu=2(2)","gres/gpu=2(1)")]) as rpc:
            root=Path(t)
            with patch.object(qos_gpu.time,"time",return_value=100):
                for _ in range(3):
                    got=qos_gpu.eligible(root,SPEC,opts)
                    self.assertEqual({(c["node"],c["partition"]) for c in got},{("cluster-node6","short-complex"),("cluster-node6","long-complex")})
                self.assertEqual(rpc.call_count,1)
                doc=next((root/"manifests/dispatch-cache").glob("*.json")).read_text()
                self.assertNotIn("5678",doc);self.assertNotIn("MaxTRESPU",doc)
            with patch.object(qos_gpu.time,"time",return_value=106):
                self.assertEqual(qos_gpu.eligible(root,SPEC,opts),opts)
                self.assertEqual(rpc.call_count,2)
                self.assertFalse(any(c["qos"]=="simple" for c in qos_gpu.eligible(root,{**SPEC,"stage":"scaling"},opts)))

    def test_login_dispatcher_filters_before_contacting_either_launcher(self):
        out=io.StringIO()
        with tempfile.TemporaryDirectory() as t,patch('socket.gethostname',return_value="slurm-client1"),patch.dict(os.environ,{},clear=True),patch.object(dispatch,'stage_ready',return_value=(True,'ready')),patch.object(dispatch,'query',side_effect=['--immediate',NODES,PARTS]),patch.object(qos_gpu.os,'getuid',return_value=1234),patch.object(qos_gpu,'controller_view',return_value=SAMPLE),patch.object(dispatch,'attempt',side_effect=AssertionError("GPU submission")),redirect_stdout(out):
            self.assertEqual(dispatch.dispatch_gpu(Path(t),SPEC,dry=True),0)
        self.assertEqual([(c['node'],c['qos']) for c in json.loads(out.getvalue())],
                         [('cluster-node6','complex'),('cluster-node6','complex')])

    def test_unavailable_controller_and_missing_uid_do_not_exclude_any_route(self):
        opts=dispatch.candidates(SPEC,NODES,PARTS)
        for answer in ("QOS=simple(1)\nUser Limits\n5678\nMaxTRESPU=gres/gpu=1(1)", subprocess.TimeoutExpired("scontrol",2)):
            with tempfile.TemporaryDirectory() as t,patch.object(qos_gpu.os,"getuid",return_value=1234),patch.object(qos_gpu,"controller_view",side_effect=[answer]):
                self.assertEqual(qos_gpu.eligible(Path(t),SPEC,opts),opts)

    def test_requested_multi_gpu_variant_uses_its_own_count(self):
        one={'qos':'complex','requested_gpus':1};two={'qos':'complex','requested_gpus':2}
        with patch.object(qos_gpu,'snapshot',return_value={'complex':{'limit':4,'used':3}}):
            self.assertEqual(qos_gpu.eligible(None,SPEC,[one,two]),[one])


if __name__=="__main__":unittest.main()
