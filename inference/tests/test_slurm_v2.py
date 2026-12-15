import contextlib
import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from v2 import models, scheduler


class SchedulingTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()
        self.repo="org/model"
        self.sha="a"*40
        models.atomic_json(self.root/"data/catalog.json",[{"repo_id":self.repo,"slug":"model"}])
        models.atomic_json(self.root/"manifests/registry.json",{"models":{"model":{"repo_id":self.repo,"state":"pinned","revision":self.sha}}})
        models.atomic_json(self.root/"data/manifest.json",{"dataset_sha256":"zip"})
        self.args=scheduler.cli().parse_args(["submit","--root",str(self.root),"--repo-id",self.repo,"--stage","smoke"])
        self.spec=None

    def test_registry_and_dry_run(self):
        self.args.dry_run=True
        with contextlib.redirect_stdout(io.StringIO()) as out:
            scheduler.schedule(self.args)
        self.assertIn("--gres=gpu:1",out.getvalue())
        self.assertFalse((self.root/"manifests/submissions").exists())
        self.args.revision="b"*40
        with self.assertRaises(ValueError):
            scheduler.schedule(self.args)
        models.atomic_json(self.root/"manifests/registry.json",{"models":{"model":{"repo_id":self.repo,"state":"blocked","reason":"denied"}}})
        with self.assertRaisesRegex(ValueError,"denied"):
            scheduler.schedule(self.args)

    def test_dedup_and_known_rejection(self):
        self.args.stage="fetch"
        bad=subprocess.CompletedProcess(["sbatch"],1,"","sbatch: error: Batch job submission failed: Invalid qos")
        ok=subprocess.CompletedProcess(["sbatch"],0,"12345\n","")
        with patch.object(scheduler.subprocess,"run",side_effect=[bad,ok]) as run:
            with self.assertRaises(RuntimeError):
                scheduler.schedule(self.args)
            self.args.retry=True
            with contextlib.redirect_stdout(io.StringIO()):
                scheduler.schedule(self.args)
                self.args.retry=False
                scheduler.schedule(self.args)
            self.assertEqual(run.call_count,2)
        data=json.loads(next((self.root/"manifests/submissions/main").glob("*.job.json")).read_text())
        self.assertEqual([t.get("job_id") for t in data["attempts"]],[None,"12345"])

    def test_global_gpu_admission_uses_live_array_ids(self):
        folder=self.root/"submissions"
        models.atomic_json(folder/"one.job.json",{"attempts":[{"job_id":"123","gpu_slots":2}]})
        models.atomic_json(folder/"two.job.json",{"attempts":[{"job_id":"456","gpu_slots":5}]})
        reply=subprocess.CompletedProcess([],0,"123_1\n123_[2-4]\n987\n","")
        with patch.object(scheduler.subprocess,"run",return_value=reply):
            self.assertEqual(scheduler.campaign_allocation(folder,2,3,[])[1],["123"])
            self.assertFalse(scheduler.campaign_allocation(folder,1,3,[])[1])
            with self.assertRaises(ValueError):
                scheduler.campaign_allocation(folder,4,3,[])

    def test_two_independent_gpu_chains_share_two_slots(self):
        folder=self.root/"submissions"
        def entry(job,lane,parent=None):
            models.atomic_json(folder/f"{job}.spec.json",{"afterok":parent})
            models.atomic_json(folder/f"{job}.job.json",{"attempts":[{"job_id":job,"time":int(job),"gpu_slots":1,"gpu_lanes":[lane]}]})
        reply=subprocess.CompletedProcess([],0,"10\n11\n12\n13\n","")
        with patch.object(scheduler.subprocess,"run",return_value=reply):
            self.assertEqual(scheduler.campaign_allocation(folder,1,2,[]),([0],[]))
            entry("10",0)
            self.assertEqual(scheduler.campaign_allocation(folder,1,2,["10"]),([0],[]))
            entry("11",0,"10")
            self.assertEqual(scheduler.campaign_allocation(folder,1,2,[]),([1],[]))
            entry("12",1)
            self.assertEqual(scheduler.campaign_allocation(folder,1,2,["12"]),([1],[]))
            entry("13",1,"12")
            self.assertEqual(scheduler.campaign_allocation(folder,2,2,[]),([0,1],["11","13"]))

    def test_recovery_keeps_partial_shards(self):
        shard_dir=self.root/'data/shards'
        shard_dir.mkdir()
        (shard_dir/'00000.jsonl').touch()
        (shard_dir/'00001.jsonl').touch()
        spec={"root":str(self.root),"campaign":"main","slug":"model","stage":"reconcile"}
        _,_,prod,_=scheduler.paths_for(self.root,spec)
        models.atomic_json(prod/'00001/complete.json',{})
        sp=self.root/'spec.json'
        models.atomic_json(sp,spec)
        with patch.object(scheduler,"enqueue",return_value="7") as submit:
            self.assertEqual(scheduler.execute(sp),75)
            submit.assert_not_called()
            self.assertEqual(scheduler.missing_shards(self.root,spec),[0])

    def test_cleanup_validates_outputs_and_other_campaign_claim(self):
        key=models.model_key(self.repo)
        weights=self.root/".v2-cache"/"models"/key/self.sha
        weights.mkdir(parents=True)
        mp=models.manifest_path(self.root,self.repo)
        models.atomic_json(mp,{"owned":True,"state":"ready","revision":self.sha,"snapshot":str(weights.relative_to(self.root))})
        dest=self.root/"runs"/"main"/"model"/"validated"
        dest.mkdir(parents=True)
        files={}
        for n in ("predictions.jsonl","predictions.parquet","metrics.json","provenance.json"):
            (dest/n).write_bytes(b"test")
            files[n]=hashlib.sha256(b"test").hexdigest()
        proof=dest/"complete.json"
        models.atomic_json(proof,{"state":"complete","model":"model","repo_id":self.repo,"n":58607,"dataset_sha256":"zip","revision":self.sha,"protocol_digest":"d","files":files})
        (dest/"predictions.parquet").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError,"Corrupt"):
            models.cleanup(self.root,self.repo,proof,"model")
        self.assertTrue(weights.exists())
        (dest/"predictions.parquet").write_bytes(b"test")
        models.claim(self.root,self.repo,"other")
        models.cleanup(self.root,self.repo,proof,"model")
        self.assertTrue(weights.exists())
        (self.root/"manifests"/"consumers"/key/"other.json").unlink()
        models.cleanup(self.root,self.repo,proof,"model")
        self.assertFalse(weights.exists())
        self.assertEqual(models.read(mp)["state"],"released")


if __name__=="__main__":
    unittest.main()
