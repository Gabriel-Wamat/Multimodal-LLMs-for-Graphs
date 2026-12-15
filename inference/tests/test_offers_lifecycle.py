"""Exercise a neutral sbatch lifecycle against local fake Slurm executables."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from v2 import offers
from v2.models import atomic_json


# The fixture only runs on a temporary local filesystem. It never invokes a real scheduler or GPU.
FAKE=r"""#!/usr/bin/env python3
import json,os,subprocess,sys,time
from datetime import datetime
from pathlib import Path
kind=Path(sys.argv[0]).name; args=sys.argv[1:]
root=Path(os.environ['FAKE_ROOT']); queue=root/'state'; tagfile=root/'tag'
state=queue.read_text() if queue.exists() else ''
if kind=='sbatch':
    tag=next(x.split('=',1)[1] for x in args if x.startswith('--job-name='))
    directory=Path(args[-1]); tagfile.write_text(tag)
    if '--test-only' in args:
        print('sbatch: Job 80 to start at '+datetime.now().strftime('%Y-%m-%dT%H:%M:%S')+' using 4 processors on nodes cluster-node3 in partition long-complex',file=sys.stderr)
    else:
        assert not (directory/'work.json').exists()
        way=os.environ['FAKE_MODE']
        queue.write_text('PENDING' if way=='pending' else 'RUNNING')
        if way!='pending':
            env={**os.environ,'SLURM_JOB_ID':'88','SLURM_JOB_NAME':tag}
            with (root/'child.log').open('w') as log:
                subprocess.Popen([sys.executable,str(root/'neutral_node.py'),str(directory)],env=env,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
        print('ambiguous receipt' if way=='transient' else '88')
elif kind=='squeue':
    if state: print('88|'+tagfile.read_text()+'|'+state)
elif kind=='scancel':
    assert '--state=PENDING' in args and any(x.startswith('--user=') for x in args)
    if state=='PENDING':
        (root/'cancelled').write_text('yes')
        queue.write_text('')
elif kind=='scontrol':
    if state: print('JobState='+state+' JobName='+tagfile.read_text()+' NodeList=cluster-node3 UserId='+os.environ['USER']+'(1) TRES=cpu=4,gres/gpu=1')
"""


class NeutralIntegration(unittest.TestCase):
    def go(self,mode):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name).resolve()
        bin=root/'bin';bin.mkdir()
        for name in ('sbatch','squeue','scancel','scontrol'):
            f=bin/name;f.write_text(FAKE);f.chmod(0o755)
        (root/'scripts').mkdir()
        (root/'scripts/despacho_gpu.sh').write_text('test -f "$3" || exit 2\nprintf okay > "$1/running-model"\n')
        (root/'neutral_node.py').write_text(
            'import os,sys;from pathlib import Path;from unittest.mock import patch;from v2 import offers\n'
            'p=Path(sys.argv[1]);root=Path(os.environ["FAKE_ROOT"])\n'
            'with patch.object(offers.socket,"gethostname",return_value="cluster-node3"):\n'
            '    rc=offers.on_node(root,p)\n'
            '(root/"state").write_text("")\n'
            'raise SystemExit(rc)\n')
        env={'FAKE_MODE':mode,'FAKE_ROOT':str(root),'SLURM_JOB_ID':'','PATH':str(bin)+':'+os.environ['PATH'],
             'PYTHONPATH':str(Path(offers.__file__).parents[1]),'PYTHONDONTWRITEBYTECODE':'1',
             'USER':offers.pwd.getpwuid(os.getuid()).pw_name}
        full=dict(stage='calibrate',gpus=1,cpus=4,mem='32G',time='04:00:00',python=sys.executable,
                  partition='long-complex',slug='fixture',repo_id='fake/repository')
        res=offers.resources(full)
        node=dict(node='cluster-node3',qos='complex',partition='long-complex')
        selected=[]
        def choose():
            self.assertEqual((root/'state').read_text(),'RUNNING')
            selected.append(1)
            return full
        with patch.dict(os.environ,env),patch.object(offers.socket,'gethostname',return_value='slurm-client1'),patch.object(offers,'free_slot',return_value=True),patch.object(offers.dispatch,'stage_ready',return_value=(True,'ready')):
            rc=offers.attempt(root,res,node,enabled=True,choose_work=choose)
        folder=next((root/'manifests/offers').iterdir())
        # Give the detached guard a chance to observe completion before fixture cleanup.
        time.sleep(.3)
        return root,folder,rc,selected

    def test_granted_neutral_offer_selects_only_after_running(self):
        root,folder,rc,selected=self.go('ok')
        self.assertEqual((rc,selected),(0,[1]))
        self.assertTrue((root/'running-model').exists())
        self.assertEqual(json.loads((folder/'accepted.json').read_text())['job'],'88')

    def test_rejected_neutral_offer_never_assigns(self):
        root,folder,rc,selected=self.go('pending')
        self.assertEqual((rc,selected),(75,[]))
        self.assertTrue((root/'cancelled').exists())
        self.assertFalse((folder/'work.json').exists())

    def test_ambiguous_submit_reconciles_receipt_before_reuse(self):
        root,folder,rc,selected=self.go('transient')
        self.assertEqual((rc,selected),(0,[1]))
        self.assertTrue((folder/'uncertain.json').exists())
        self.assertEqual(json.loads((folder/'submit.json').read_text())['job'],'88')

    def test_policy_rate_and_cooldown_are_shared_between_models(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);spec={'repo_id':'fake/first','stage':'smoke','gpus':1,'cpus':4,'mem':'32G','time':'01:00:00','partition':'short-simple'}
            req=offers.resources(spec); node={'node':'cluster-node3','partition':'short-simple','qos':'simple'}
            self.assertIsNone(offers.bounded_tag(root,req,node))
            atomic_json(root/'manifests/fleet/neutral-offers.json',{'enabled':True,'max_forecasts_per_minute':1})
            self.assertTrue(offers.bounded_tag(root,req,node))
            other=offers.resources({**spec,'repo_id':'fake/second'})
            self.assertIsNone(offers.bounded_tag(root,other,node))
            self.assertIsNone(offers.bounded_tag(root,other,{**node,'node':'cluster-node4'}))


if __name__=='__main__':unittest.main()
