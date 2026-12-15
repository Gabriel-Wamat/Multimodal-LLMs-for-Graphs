import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from v2 import models


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "isolated"
        self.hub = Path(tmp.name).resolve() / "external"
        self.repo = "org/checkpoint"
        self.revision = "1"*40
        self.snapshot = self.hub / "models--org--checkpoint" / "snapshots" / self.revision
        self.snapshot.mkdir(parents=True)
        self.idx = models.manifest_path(self.root, self.repo)
        self.files = []
        for name, value in (("model.safetensors", b"weights"), ("config.json", b'{"model": 1}')):
            sha = hashlib.sha256(value).hexdigest()
            git = hashlib.sha1(b"blob "+str(len(value)).encode()+b"\0"+value).hexdigest()
            blob = self.snapshot.parents[1] / "blobs" / (sha if name.endswith("safetensors") else git)
            blob.parent.mkdir(exist_ok=True)
            blob.write_bytes(value)
            (self.snapshot / name).symlink_to(blob)
            self.files.append(dict(name=name, size=len(value), git_blob=git,
                                   sha256=sha if name.endswith("safetensors") else None))
        models.atomic_json(self.idx, dict(state="pinned", revision=self.revision, repo_id=self.repo,
                                          files=self.files, bytes=sum(f["size"] for f in self.files)))

    def fetch(self):
        return models.fetch(self.root, self.repo, self.revision)

    def test_automatic_borrow_and_stat_fast_path(self):
        missing = self.hub.parent / "missing-hub"
        with patch.dict(os.environ, {"V2_REUSE_HF_HUBS":os.pathsep.join(map(str, [missing,self.hub]))}):
            with patch.object(models, "verify_object", wraps=models.verify_object) as check:
                m = self.fetch()
                self.assertEqual(check.call_count, 2)
                self.assertFalse(m["owned"])
                self.assertEqual(m["origin"], "shared_hf_hub_snapshot")
                self.assertEqual(m["transfer_s"], 0.0)
                self.assertIsNone(m["metadata_s"])
                self.assertIsNone(m["network_bytes"])
                self.assertGreaterEqual(m["verify_s"], 0)
                self.assertEqual(Path(m["snapshot"]), self.snapshot)
                with models.lease(self.root, self.repo):
                    pass
                self.assertEqual(self.fetch(), m)
                self.assertEqual(check.call_count, 2)
                cfg = self.snapshot / "config.json"
                old = cfg.stat()
                os.utime(cfg, ns=(old.st_atime_ns, old.st_mtime_ns+1000000000))
                with models.lease(self.root, self.repo):
                    pass
                self.assertEqual(check.call_count, 3)
                self.assertEqual(check.call_args.args[1]["name"], "config.json")
                self.fetch()
                self.assertEqual(check.call_count, 3)

    def test_changed_weight_and_config_rejected_even_with_restored_mtime(self):
        with patch.dict(os.environ, {"V2_REUSE_HF_HUBS": str(self.hub)}):
            self.fetch()
        weights = self.snapshot / "model.safetensors"
        info = weights.stat()
        weights.write_bytes(b"broken!")
        os.utime(weights, ns=(info.st_atime_ns, info.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "Hash mismatch"):
            self.fetch()
        weights.write_bytes(b"weights")
        with models.lease(self.root, self.repo):
            pass
        (self.snapshot / "config.json").write_bytes(b'{"model": 2}')
        with self.assertRaisesRegex(ValueError, "Hash mismatch"):
            with models.lease(self.root, self.repo):
                self.fail("corrupt configuration received a lease")

    def test_migration_revalidates_legacy_record_and_shared_fetch(self):
        m = models.read(self.idx)
        m.update(state="ready", owned=False, snapshot=str(self.snapshot))
        models.atomic_json(self.idx, m)
        called = threading.Event()
        with models.lease(self.root, self.repo) as old_manifest:
            self.assertNotIn("transfer_s", old_manifest)
            self.assertNotIn("metadata_s", old_manifest)
            self.assertNotIn("origin", old_manifest)
            def concurrent_fetch():
                self.fetch()
                called.set()
            reader = threading.Thread(target=concurrent_fetch)
            reader.start()
            timely = called.wait(4)
        reader.join(4)
        self.assertTrue(timely)

    def test_download_records_separate_stages_without_estimated_wire_bytes(self):
        self.idx.unlink()
        siblings = [SimpleNamespace(rfilename=obj["name"], size=obj["size"], blob_id=obj["git_blob"],
                         lfs=SimpleNamespace(sha256=obj["sha256"]) if obj["sha256"] else None)
                    for obj in self.files]
        api = SimpleNamespace(model_info=lambda *args, **kwargs: SimpleNamespace(
            sha=self.revision, siblings=siblings))
        def download(**kwargs):
            dest = Path(kwargs["local_dir"])
            for item in self.files:
                (dest/item["name"]).write_bytes((self.snapshot/item["name"]).read_bytes())
        fake_hub = SimpleNamespace(HfApi=lambda: api, snapshot_download=download)
        with patch.object(models, "require_cpu_job") as guard, patch.dict(sys.modules, {"huggingface_hub":fake_hub}), patch.dict(os.environ, {"V2_REUSE_HF_HUBS":""}):
            result = models.fetch(self.root, self.repo, self.revision, reserve_gib=0)
        self.assertEqual(guard.call_count, 2)
        self.assertEqual(result["origin"], "hf_snapshot_download")
        for name in ("metadata_s", "transfer_s", "verify_s"):
            self.assertGreaterEqual(result[name], 0)
        self.assertGreaterEqual(result["fetch_verify_seconds"], sum(result[k] for k in ("metadata_s", "transfer_s", "verify_s")))
        self.assertEqual(result["local_matching_size_bytes_before_fetch"], 0)
        self.assertIsNone(result["network_bytes"])

    def test_cpu_job_guard_checks_slurm_allocation_and_device_zero(self):
        models._confirm_cpu_job.cache_clear()
        self.addCleanup(models._confirm_cpu_job.cache_clear)
        env = {"SLURM_JOB_ID": "22000"}
        cpu = "JobId=22000 JobState=RUNNING NodeList=cluster-node4 AllocTRES=cpu=8,mem=16G"
        gpu = cpu + ",gres/gpu:a100=1"
        with patch.object(models.socket, "gethostname", return_value="cluster-node4"), patch.dict(os.environ, env, clear=True):
            with patch("v2.dispatch.query", return_value=gpu):
                with self.assertRaisesRegex(RuntimeError, "refused"):
                    models.require_cpu_job()
            with patch("v2.dispatch.query", return_value=cpu):
                models.require_cpu_job()
                with patch.dict(os.environ, {"SLURM_JOB_GPUS":"0"}):
                    with self.assertRaisesRegex(RuntimeError, "refused"):
                        models.require_cpu_job()
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "CPU-only"):
            models.require_cpu_job()

    def test_gpu_job_cannot_resolve_registry_online(self):
        from v2 import registry
        with patch.object(registry, "require_cpu_job", side_effect=RuntimeError("GPU")), patch.object(registry, "build_opener") as opener:
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                registry.read_remote("https://example.invalid", None)
            opener.assert_not_called()

    def test_skip_partial_cache_and_never_modify_it(self):
        other_hub = self.hub.parent / "partial"
        partial = other_hub / self.snapshot.relative_to(self.hub)
        partial.mkdir(parents=True)
        (partial / "config.json").write_bytes(b"bad")
        env = os.pathsep.join(map(str, [other_hub, self.hub]))
        with patch.dict(os.environ, {"V2_REUSE_HF_HUBS":env}), self.assertWarns(UserWarning):
            m = self.fetch()
        self.assertFalse(m["owned"])
        self.assertEqual(Path(m["snapshot"]), self.snapshot)
        self.assertEqual(sorted(p.name for p in partial.iterdir()), ["config.json"])


if __name__ == "__main__":
    unittest.main()
