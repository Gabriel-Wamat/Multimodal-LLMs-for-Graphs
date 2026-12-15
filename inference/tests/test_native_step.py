import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from v2 import offers
from v2.models import atomic_json


FAKE_SRUN="""#!/usr/bin/env python3
import os,sys,time
from pathlib import Path
from v2 import offers
args=sys.argv[1:]
print(args,flush=True)
assert '--jobid=37290' in args and '--gres=gpu:1' in args and '--nodelist=cluster-node3' in args
assert '--immediate=1' in args and '--exact' in args and '--export=ALL' in args
assert not any(x.startswith(('CUDA_VISIBLE_DEVICES=','--partition','--qos')) for x in args)
mode=os.environ['TEST_STEP_MODE']
if mode=='deny':
    print('srun: Communication connection failure',flush=True);sys.exit(1)
if mode=='hang':time.sleep(40);sys.exit(1)
node=args[args.index('--node')+1];folder=Path(args[args.index('--folder')+1])
assert os.environ['CUDA_VISIBLE_DEVICES']=='set-by-slurm'
offers.socket.gethostname=lambda:node
os.environ['SLURM_STEP_ID']='batch' if mode=='wrong-step' else '0'
if mode=='foreign':os.environ['SLURM_JOB_ID']='101'
sys.exit(offers.step_body(Path.cwd(),folder,'37290',node))
"""


class NativeStepTests(unittest.TestCase):
    def fixture(self,mode):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root=Path(temp.name)
        folder=root/"manifests/offers"/("v2-off-"+"a"*16)
        folder.mkdir(parents=True)
        bindir=root/"bin";bindir.mkdir()
        srun=bindir/"srun";srun.write_text(FAKE_SRUN);srun.chmod(0o755)
        scripts=root/"scripts";scripts.mkdir()
        (scripts/"despacho_gpu.sh").write_text('printf "%s %s %s" "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$CUDA_VISIBLE_DEVICES" > "$1/model-result"\nexit "$TEST_MODEL_RC"\n')
        spec={"stage":"smoke","cpus":4,"gpus":1,"python":"/model/runtime/python"}
        atomic_json(folder/"node-work.json",spec)
        env={"PATH":str(bindir)+":"+os.environ["PATH"],"PYTHONPATH":str(Path(offers.__file__).parents[1]),
             "TEST_STEP_MODE":mode,"TEST_MODEL_RC":"23" if mode=="model-fail" else "0","SLURM_JOB_ID":"37290",
             "SLURM_STEP_ID":"batch","SLURM_JOB_NAME":folder.name,"CUDA_VISIBLE_DEVICES":"set-by-slurm"}
        with patch.dict(os.environ,env),patch.object(offers.socket,"gethostname",return_value="cluster-node3"),patch.object(offers,"running",return_value=True),patch.object(offers,"STEP_START_SECONDS",.25 if mode=="hang" else 2):
            before=time.monotonic()
            rc=offers.native_step(root,folder,spec,"37290","cluster-node3",1)
            elapsed=time.monotonic()-before
        return root,folder,rc,elapsed

    def test_admitted_payload_uses_slurm_mapping_and_exact_allocation(self):
        root,folder,rc,_=self.fixture("ok")
        self.assertEqual(rc,0)
        self.assertEqual((root/"model-result").read_text(),"37290 0 set-by-slurm")
        proof=json.loads((folder/"native-step.json").read_text())
        self.assertEqual((proof["state"],proof["step"]),("finished","0"))
        self.assertIn("--jobid=37290",(folder/"native-step.log").read_text())

    def test_transport_refusal_and_stall_are_bounded_without_model(self):
        for mode in ("deny","hang","foreign","wrong-step"):
            with self.subTest(mode=mode):
                root,folder,rc,elapsed=self.fixture(mode)
                self.assertEqual(rc,78);self.assertFalse((root/"model-result").exists())
                self.assertLess(elapsed,4)
                self.assertEqual(json.loads((folder/"native-step.json").read_text())["state"],"unavailable")

    def test_post_admission_model_failure_is_preserved(self):
        root,folder,rc,_=self.fixture("model-fail")
        self.assertEqual(rc,23);self.assertTrue((root/"model-result").is_file())

    def test_policy_is_explicit_and_node4_uses_original_launcher(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);f=root/"manifests/fleet/neutral-offers.json"
            self.assertFalse(offers.step_enabled(root,"cluster-node3"))
            atomic_json(f,{"enabled":True,"native_step_nodes":["cluster-node3"]})
            self.assertTrue(offers.step_enabled(root,"cluster-node3"))
            self.assertFalse(offers.step_enabled(root,"cluster-node4"))
            atomic_json(f,{"enabled":True,"native_step_nodes":["cluster-node*"]})
            with self.assertRaises(ValueError):offers.step_enabled(root,"cluster-node3")


if __name__=="__main__":unittest.main()
