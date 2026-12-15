import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch

from v2 import dispatch,gres_health,mailbox
from v2.models import atomic_json,read


class RegisteredIndices(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name);self.node="cluster-node3"
        self.offer=[{"node":self.node,"partition":p} for p in ("short-complex","long-complex")]
        self.pci="0000:2c:00.0"
        self.base=Path("manifests/hardware/nodes")/self.node
        self.ev=self.base/"cuda-access-events/37475.json"
        self.inv="reports/inventario/node3.json"
        self.event={"category":"cuda_access","state":"incompatible","host":self.node,"job":"37475","allocated_gpus":1,"at":1000,
                    "visibility_env":{"SLURM_JOB_GPUS":"1","SLURM_STEP_GPUS":"1","CUDA_VISIBLE_DEVICES":"0"},
                    "smi":{"returncode":0,"output":"Unable to determine the device handle for GPU0: 0000:2C:00.0: Unknown Error 1, NVIDIA GeForce RTX 3090"}}
        atomic_json(self.root/self.ev,self.event)
        atomic_json(self.root/self.inv,{"node":self.node,"job":"37970","gres":["AutoDetect=nvml","NodeName=cluster-node3 AutoDetect=off Name=gpu File=/dev/nvidia[1-2]"],
                    "driver":[{"Device Minor":str(i),"Bus Location":b,"GPU UUID":"GPU-hw-"+str(i)} for i,b in [(0,"0000:61:00.0"),(1,"0000:41:00.0"),(2,self.pci)]]})
        self.cfg={"gres":"gpu:2","boot_time":"stamp1","slurmd_start_time":"stamp2","inventory":self.inv,"inventory_job":"37970",
                  "faults":{"1":{"pci":self.pci,"evidence":str(self.ev)}}}
        atomic_json(self.root/gres_health.POLICY,{"nodes":{self.node:self.cfg}})
        self.row="NodeName=cluster-node3 BootTime=stamp1 SlurmdStartTime=stamp2 Gres=gpu:2 CfgTRES=cpu=64,gres/gpu=2 AllocTRES=cpu=8,gres/gpu=1"
        self.cb=Mock(side_effect=["123","JobId=123 Name=private\n  Nodes=cluster-node3 CPU_IDs=0-15 Mem=2000 GRES=gpu:1(IDX:0)"])

    def run_at(self,when,row=None,cb=None):
        return gres_health.evaluate(self.root,self.offer,row or self.row,self.cb if cb is None else cb,when)

    def test_only_bad_registered_gpu_free_exact_probe_once_across_partitions(self):
        blocked,mapping=self.run_at(1100)
        self.assertEqual(blocked,{self.node});self.assertEqual(mapping,{self.node:{1:self.pci}})
        self.assertEqual(self.run_at(1101)[0],blocked);self.assertEqual(self.cb.call_count,2)
        receipt=read(self.root/"manifests/dispatch-cache/gres-index-occupancy/cluster-node3.json")
        self.assertEqual(receipt["indices"],[0]);self.assertNotIn("private",str(receipt));self.assertNotIn("123",str(receipt))
        self.assertNotIn(2,gres_health.mapping(self.root,self.node,self.cfg))

    def test_free_healthy_gpu_overrides_same_shape_blanket_cooldown_immediately(self):
        blocked,known=self.run_at(1100)
        self.assertTrue(blocked)
        available=self.row.replace("AllocTRES=cpu=8,gres/gpu=1","AllocTRES=cpu=0")
        self.assertEqual(self.run_at(1100.01,available)[0],set());self.assertEqual(self.cb.call_count,2)
        channel=dispatch.access_log(self.root,self.node);mailbox.create(channel)
        spec={"python":"env"};mailbox.put(channel,dispatch.access_scope(spec,1),{"at":1000,"event":str(self.ev)})
        with patch.object(dispatch.time,"time",return_value=1100):
            self.assertTrue(dispatch.recent_access_failure(self.root,spec,self.node,1))
            self.assertFalse(dispatch.recent_access_failure(self.root,spec,self.node,1,known[self.node]))

    def test_occupancy_reassignment_with_same_counters_after_short_cache(self):
        self.assertEqual(self.run_at(1100)[0],{self.node})
        cb=Mock(side_effect=["200","Nodes=cluster-node3 CPU_IDs=0-15 GRES=gpu:1(IDX:1)"])
        self.assertEqual(self.run_at(1105,cb=cb)[0],set());self.assertEqual(cb.call_count,2)

    def test_repair_expiry_reboot_and_new_concrete_failure(self):
        self.assertEqual(self.run_at(2800)[0],set());self.cb.assert_not_called()
        self.assertEqual(self.run_at(1200,self.row.replace("stamp2","restart"))[0],set())
        with patch.dict(os.environ,{"SLURM_JOB_GPUS":"1","SLURM_STEP_GPUS":"1","SLURM_JOB_ID":"38000"}),patch.object(gres_health.time,"time",return_value=1300):
            def gpu(uuid):
                return SimpleNamespace(cuda=SimpleNamespace(get_device_properties=lambda _:SimpleNamespace(uuid=uuid)))
            gres_health.record_repair(self.root,self.node,gpu("GPU-hw-1"))
            self.assertFalse((self.root/self.base/"cuda-access-repairs/1.json").exists())
            gres_health.record_repair(self.root,self.node,gpu("GPU-hw-2"))
        self.assertEqual(self.run_at(1400)[0],set());self.cb.assert_not_called()
        fresh=self.base/"cuda-access-events/38111.json";atomic_json(self.root/fresh,{**self.event,"job":"38111","at":2801})
        channel=dispatch.access_log(self.root,self.node);mailbox.create(channel)
        mailbox.put(channel,"node",{"job":"38111","at":2801,"event":str(fresh)})
        self.assertEqual(self.run_at(2900)[0],{self.node})
        self.assertEqual(self.run_at(4601)[0],set())

    def test_ambiguity_missing_job_wrong_pci_mapping_and_unregistered_gpu(self):
        cb=Mock(side_effect=["123"," Nodes=cluster-node3 GRES=gpu:1"])
        self.assertEqual(self.run_at(1050,cb=cb)[0],set())
        cb=Mock(side_effect=["123"," Nodes=cluster-node3 GRES=gpu:1(IDX:2)"])
        self.assertEqual(self.run_at(1100,cb=cb)[0],set())
        self.cfg["faults"]["1"]["pci"]="0000:61:00.0"
        atomic_json(self.root/gres_health.POLICY,{"nodes":{self.node:self.cfg}})
        self.assertEqual(self.run_at(1500), (set(),{}));self.cb.assert_not_called()


if __name__=="__main__":unittest.main()
