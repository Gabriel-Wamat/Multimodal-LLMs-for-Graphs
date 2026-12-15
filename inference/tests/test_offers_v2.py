from datetime import datetime,timedelta
from pathlib import Path
import os
import subprocess
import tempfile
from threading import Thread
import time
import unittest
from unittest.mock import patch

from v2 import offers
from v2.models import atomic_json,lock


class TestNeutralOffers(unittest.TestCase):
    def test_no_default_submission(self):
        with patch.object(offers,"exec_cmd",side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"explicit"):
                offers.attempt(Path("."),{},{})

    def test_forecast_must_be_current_and_exact_node(self):
        ts=datetime.fromisoformat("2026-12-11T12:40:18")
        txt="sbatch: Job 123 to start at 2026-12-11T12:40:18 using 4 processors on nodes cluster-node3 in partition long-complex"
        self.assertTrue(offers.now_prediction(txt,"cluster-node3",ts))
        self.assertFalse(offers.now_prediction(txt,"cluster-node6",ts))
        self.assertFalse(offers.now_prediction(txt,"cluster-node3",ts-timedelta(seconds=45)))

    def test_batch_job_arguments_are_neutral_and_deadlined(self):
        root=Path("/isolated")
        spec={"repo_id":"google/secret-model","python":"/private-model-env","stage":"calibrate",
              "time":"04:00:00","gpus":1,"mem":"32G","cpus":4}
        tag="v2-off-"+16*"a"
        cmd=offers.flags(root,spec,dict(node="cluster-node3",qos="complex",partition="long-complex"),tag,root/"offers"/tag)
        self.assertNotIn(spec["repo_id"],str(cmd))
        self.assertNotIn(spec["python"],str(cmd))
        self.assertIn("--export=NONE",cmd)
        self.assertIn("--no-requeue",cmd)
        self.assertTrue(any(x.startswith("--deadline=") for x in cmd))

    def test_pending_cancellation_is_constrained_by_state_owner_name_and_id(self):
        tag="v2-off-"+16*"a"
        with patch.object(offers,"exec_cmd",return_value=subprocess.CompletedProcess([],0,"","")) as run:
            offers.cancel_pending(tag,"123")
            args=run.call_args.args[0]
            self.assertEqual(args[0],"scancel");self.assertIn("--state=PENDING",args);self.assertEqual(args[-1],"123");self.assertIn("--name="+tag,args)
            self.assertTrue(any(a.startswith("--user=") for a in args))
            with self.assertRaises(ValueError):offers.cancel_pending("foreign", "123")

    def test_controller_disappears_and_idle_job_releases(self):
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t)/("v2-off-"+16*"a");folder.mkdir()
            env={"SLURM_JOB_ID":"7","SLURM_JOB_NAME":folder.name}
            offers.prepare(folder)
            with patch.dict(os.environ,env),patch.object(offers.socket,"gethostname",return_value="cluster-node3"),patch.object(offers,"IDLE_SECONDS",.25):
                self.assertIsNone(offers.await_assignment(folder))
                offers.announce(folder,"assignment",{"job":"7","challenge":"stale","work":{}})
                self.assertIsNone(offers.await_assignment(folder))
                with patch.object(offers,"running",return_value=True),patch.object(offers,"IDLE_SECONDS",2):
                    previous=offers.event(folder,"running")
                    def login():
                        until=time.monotonic()+1
                        proof=previous
                        while proof==previous and time.monotonic()<until:
                            time.sleep(.01);proof=offers.event(folder,"running")
                        offers.announce(folder,"assignment",{"job":"7","challenge":proof["challenge"],"work":{}})
                        ready=None
                        while not ready and time.monotonic()<until:
                            time.sleep(.01);ready=offers.event(folder,"ready")
                        if ready:offers.announce(folder,"go",ready)
                    peer=Thread(target=login);peer.start()
                    self.assertEqual(offers.await_assignment(folder)["job"],"7")
                    peer.join(2)
            self.assertTrue((folder/"accepted.json").exists())

    def test_rejection_never_dispatches_model(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);folder=root/("v2-off-"+16*"b");folder.mkdir()
            env={"SLURM_JOB_ID":"111","SLURM_JOB_NAME":folder.name}
            offers.prepare(folder)
            offers.announce(folder,"rejected",{"job":"111"})
            atomic_json(folder/"assignment.json",{"job":"111"})
            with patch.dict(os.environ,env),patch.object(offers.socket,"gethostname",return_value="cluster-node3"),patch.object(offers.subprocess,"Popen",side_effect=AssertionError):
                self.assertEqual(offers.on_node(root,folder),75)
            self.assertFalse((folder/"accepted.json").exists())


if __name__=="__main__": unittest.main()
