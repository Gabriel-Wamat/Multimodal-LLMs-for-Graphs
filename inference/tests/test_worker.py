import argparse
from contextlib import nullcontext
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from v2 import worker
from v2.calibration import SEALS, scientific_source


class Values(list):
    def bool(self):
        return self

    def tolist(self):
        return list(self)

    def __getitem__(self, index):
        if isinstance(index, Values):
            return Values([x for x, keep in zip(self, index) if keep])
        return super().__getitem__(index)


class Tensor(list):
    @property
    def shape(self):
        return len(self), len(self[0])

    def sum(self, dim):
        assert dim == 1
        return Values(map(sum, self))


class SimulatedAdapter:
    def __init__(self, args):
        self.fail = args.fake_oom

    def prepare(self, rows):
        return {"input_ids": Tensor(Values([13, 17]) for row in rows),
                "attention_mask": Tensor(Values([1, 1]) for row in rows)}

    def generate(self, batch):
        if self.fail and len(batch["input_ids"]) > 1:
            raise MemoryError("synthetic OOM")
        return [{"response": "42", "output_tokens": 1, "output_token_ids": [42]}
                for _ in batch["input_ids"]]

    def provenance(self):
        return {}


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.items = self.directory / "items.jsonl"
        self.items.write_text("".join(json.dumps(dict(id=f"i{i}", grafico=f"g{i//2}",
            pergunta="Q?", formato="número"))+"\n" for i in range(5)))
        self.torch = Mock()
        self.torch.cuda.device_count.return_value = 1
        self.torch.cuda.get_device_name.return_value = "fake"
        self.torch.cuda.get_device_properties.return_value = SimpleNamespace(total_memory=100)
        self.torch.cuda.max_memory_allocated.return_value = 10
        self.torch.cuda.max_memory_reserved.return_value = 15
        self.torch.cuda.OutOfMemoryError = MemoryError
        self.torch.version.cuda = "fake"
        self.args = argparse.Namespace(items=self.items, dtype="auto", mode="benchmark", out=self.directory/"ref",
             images=self.directory, snapshot=self.directory, limit=None, batch_size=1, max_new_tokens=10,
             max_batch_tokens=0, repeats=1, warmup=1, reference=None, model_id="test/mock", revision="0"*40,
             seed=42, device_map="single", attention=None, trust_remote_code=False, verified_batches=None,
             cpu_offload_gib=0, gpu_weight_gib=0, fake_oom=False)

    def run_worker(self):
        from v2.dispatch import require_allocation
        with patch.dict(sys.modules, {"torch": self.torch}), patch("v2.dispatch.require_allocation", autospec=require_allocation), patch.object(worker.worker_implementation(), "load_adapter", SimulatedAdapter), patch("signal.signal"):
            worker.execute(self.args)

    def test_guards_precede_model_construction(self):
        from v2 import adapters
        from v2.calibration import adapter_implementation
        with patch.dict(sys.modules, {"torch": self.torch}), patch.dict("os.environ", {"SLURM_JOB_ID":""}, clear=False):
            for call in (worker.execute, adapters.load_adapter, adapters.HFAdapter, adapters.LegacyQwenVL):
                with self.assertRaisesRegex(RuntimeError, "Apuana"):
                    call(self.args)
            self.assertFalse(self.args.out.exists())
        self.args.cpu_offload_gib = 8
        with self.assertRaisesRegex(ValueError, "offload"):
            adapter_implementation(self.args)
        with self.assertRaisesRegex(ValueError, "offload"):
            worker.execute(self.args)

    def test_cli_gpu_oom_has_distinct_exit_status(self):
        class OOM(RuntimeError):
            pass
        self.torch.cuda.OutOfMemoryError = OOM
        argv = ["worker", "--mode", "smoke", "--snapshot", "s", "--items", "i",
                "--images", "p", "--out", "o", "--model-id", "test/mock"]
        with patch.dict(sys.modules, {"torch":self.torch}), patch.object(sys, "argv", argv), patch("traceback.print_exc") as log:
            with patch.object(worker, "execute", side_effect=OOM("CUDA out of memory")):
                with self.assertRaises(SystemExit) as halted:
                    worker.main()
                self.assertEqual(halted.exception.code, 86)
                log.assert_called_once()
            with patch.object(worker, "execute", side_effect=OOM("CPU allocator out of memory")):
                with self.assertRaises(OOM):
                    worker.main()

    def test_scientific_identity_survives_deployment_guard(self):
        # These are the actual source SHAs stored in the original Apuana pilot profile.
        self.assertEqual({n: worker.file_sha(scientific_source(n)) for n in SEALS}, SEALS)
        self.assertEqual(worker.file_sha(worker.worker_implementation().__file__), SEALS["worker.py"])
        self.run_worker()
        run = json.loads((self.args.out/"run.json").read_text())
        self.assertEqual(run["protocol"]["adapter_sha256"], SEALS["adapters.py"])
        self.assertEqual(run["worker_sha256"], SEALS["worker.py"])
        self.assertEqual(run["protocol"]["cpu_offload_gib"], 0)

    def test_ref_and_batched_resume(self):
        self.run_worker()
        ref = self.args.out/"predictions.jsonl"
        self.args.reference = ref
        self.args.out = self.directory/"batch"
        self.args.batch_size = 2
        self.run_worker()
        result = json.loads((self.args.out/"metrics.json").read_text())
        self.assertTrue(result["parity_passed"])
        self.assertGreater(result["throughput_questions_s"], 0)
        self.assertEqual(5, result["windows"][0]["n"])
        dest = self.args.out/"predictions.jsonl"
        old_journal = dest.read_bytes()
        self.run_worker()
        self.assertEqual(old_journal, dest.read_bytes())
        (self.args.out/"complete.json").unlink()
        data = old_journal.splitlines(keepends=True)
        dest.write_bytes(b"".join(data[:2])+b'{"interrupted":')
        self.run_worker()
        recovered = [json.loads(line) for line in dest.read_text().splitlines()]
        self.assertEqual({x["id"] for x in recovered}, {"i0", "i1", "i2", "i3", "i4"})
        self.assertEqual(5, len(recovered))
        self.assertEqual(json.loads((self.args.out/"metrics.json").read_text())["windows"][0]["n"], 5)

    def test_production_admission_uses_archived_source_hashes(self):
        from v2 import scheduler
        root = self.directory
        (root/"v2").symlink_to(Path(worker.__file__).resolve().parent, target_is_directory=True)
        (root/"data").mkdir()
        (root/"data/manifest.json").write_text(json.dumps({"dataset_sha256":"fixture-data"}))
        cfg = dict(root=str(root), campaign="test", slug="mock", repo_id=self.args.model_id,
                   revision=self.args.revision, stage="production", python="synthetic", gpus=1,
                   dtype="auto", attention=None, max_new_tokens=10, max_batch_tokens=0,
                   trust_remote_code=False, cpu_offload_gib=0, gpu_weight_gib=0)
        spec = root/"spec.json"
        spec.write_text(json.dumps(cfg))
        bench = scheduler.paths_for(root, cfg)[1]
        bench.mkdir(parents=True)
        machine = {"gpus":[["fake",100]], "torch":"fake", "cuda":"fake"}
        inputs = {"dataset_sha256":"fixture-data", "profile":scheduler.profile_inputs(cfg),
                  "sources":SEALS}
        profile = dict(inputs=inputs, machine=machine, selected={"batch_size":1},
                       candidates=[{"batch_size":1}])
        (bench/"profile.json").write_text(json.dumps(profile))
        def lease(*args):
            return nullcontext(dict(revision=self.args.revision, snapshot="snapshot"))
        with patch.dict(sys.modules, {"torch":self.torch}), patch.dict("os.environ", {"SLURM_JOB_ID":"", "SLURM_ARRAY_TASK_ID":"0"}), patch.object(scheduler, "lease", lease), patch.object(scheduler, "hardware", return_value=machine), patch.object(scheduler, "worker", return_value=0) as run:
            with patch("v2.dispatch.require_allocation") as guard:
                self.assertEqual(scheduler.execute(spec), 0)
                guard.assert_called_once_with(self.torch, gpu_count=1)
            with self.assertRaisesRegex(RuntimeError, "Apuana"):
                scheduler.execute(spec)
            spec.write_text(json.dumps(dict(cfg, cpu_offload_gib=8)))
            with self.assertRaisesRegex(ValueError, "weights resident"):
                scheduler.execute(spec)
            run.assert_called_once()

    def test_production_oom_falls_back_to_validated_singletons(self):
        self.args.mode = "production"
        self.args.out = self.directory/"prod"
        self.args.fake_oom = True
        self.args.batch_size = 4
        self.args.verified_batches = "1,4"
        self.run_worker()
        result = json.loads((self.args.out/"metrics.json").read_text())
        records = [json.loads(l) for l in (self.args.out/"predictions.jsonl").read_text().splitlines()]
        self.assertEqual({r["batch_size"] for r in records}, {1})
        self.assertEqual(len(records), 5)
        self.assertEqual(result["oom_reductions"][0]["next_batch_size"], 1)

    def test_mismatch_does_not_publish_completion(self):
        self.run_worker()
        reference = self.args.out/"predictions.jsonl"
        changed = [json.loads(line) for line in reference.read_text().splitlines()]
        changed[0]["output_token_ids"] = [999]
        self.args.reference = self.directory/"divergent.jsonl"
        self.args.reference.write_text("".join(json.dumps(r)+"\n" for r in changed))
        self.args.out = self.directory/"batch"
        self.args.batch_size = 2
        with self.assertRaises(SystemExit) as error:
            self.run_worker()
        self.assertEqual(error.exception.code, 3)
        self.assertFalse((self.args.out/"complete.json").exists())


if __name__ == "__main__":
    unittest.main()
