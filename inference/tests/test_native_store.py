from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from v2 import capacity, distributed_store, milestones, native_store, scaling
from v2.adapters import PROMPT
from v2.calibration import SEALS
from v2.data import XLS_HASH, ZIP_HASH, lines
from v2.distributed_probe import REPO
from v2.models import atomic_json, read
from v2.worker import digest, file_sha
from v2.zero_reference import ze_config


class NativeCalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        checkout = Path(__file__).resolve().parents[1]
        for name in native_store.SOURCES:
            dst = self.root / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if name.startswith("envs/"):
                dst.write_text("synthetic receipt")
            else:
                shutil.copyfile(checkout / name, dst)
        self.home = self.root / "runs" / "test" / "qwen"
        self.bench = self.home / "bench"
        self.bench.mkdir(parents=True)
        self.revision = "9" * 40
        self.item = self.root / "data/benchmark.jsonl"
        self.item.parent.mkdir()
        self.rows = [dict(id=f"q{i}", grafico=f"g{i // 2}", pergunta=f"Pergunta {i}?") for i in range(846)]
        lines(self.item, self.rows)
        self.manifest = dict(
            dataset_sha256=ZIP_HASH,
            workbook_sha256=XLS_HASH,
            benchmark_questions=846,
            files={"benchmark.jsonl": file_sha(self.item)},
            questions=58607,
            shards=32,
        )
        atomic_json(self.root / "data/manifest.json", self.manifest)
        self.pin = dict(state="pinned", revision=self.revision, repo_id=REPO, slug="qwen")
        atomic_json(self.root / "manifests/registry.json", dict(models={"qwen": self.pin}))
        self.protocol = dict(
            model_id=REPO,
            revision=self.revision,
            seed=42,
            prompt=PROMPT,
            max_new_tokens=48,
            generate="greedy",
            enable_thinking=False,
            adapter_sha256=SEALS["adapters.py"],
            dtype="auto",
            attention=None,
            backend="transformers",
            cpu_offload_gib=0,
            gpu_weight_gib=0,
            trust_remote_code=False,
            reference_execution="deepspeed-zero3",
            loader_sha256=file_sha(self.root / "v2/zero_reference.py"),
            deepspeed=ze_config(),
            packages={k: "fixture" for k in ("torch", "transformers", "deepspeed", "Pillow", "tokenizers")},
        )
        self.ranks = [
            dict(
                rank=i,
                local=i % 2,
                host="cluster-node7" if i < 2 else "cluster-node9",
                uuid=f"fixture-{i}",
                name="NVIDIA A100",
                bytes=80 * 2**30,
            )
            for i in range(4)
        ]
        self.dirs = [self.home / n for n in ("oracle", "repeat-1", "repeat-2")]
        for i, d in enumerate(self.dirs):
            self.write_execution(i, d)
        self.profile_path = self.bench / "native-profile.json"

    def write_execution(self, index, directory, protocol=None, ranks=None):
        directory.mkdir(exist_ok=True)
        p = self.protocol if protocol is None else protocol
        run = dict(
            protocol=p,
            batch_size=1,
            mode="benchmark",
            resources=ranks or self.ranks,
            items_sha256=file_sha(self.item),
            limit=None,
        )
        run.update(run_digest=digest(run), protocol_digest=digest(p))
        atomic_json(directory / "run.json", run)
        rows = []
        windows = {}
        for i, q in enumerate(self.rows):
            segment, j = divmod(i, 423)
            a = f"{10 * index + segment:032x}"
            job = str(100 + 10 * index + segment)
            windows[a] = 424.0 + index
            rows.append(
                dict(
                    q,
                    attempt=a,
                    job=job,
                    completed_s=j + 1.0,
                    latency_s=0.5,
                    status="ok",
                    mode="benchmark",
                    batch_size=1,
                    model_id=REPO,
                    revision=p["revision"],
                    protocol_digest=run["protocol_digest"],
                    run_digest=run["run_digest"],
                    input_ids_hash=digest([i, 3]),
                    input_tokens=2,
                    output_token_ids=[i, 7],
                    output_tokens=2,
                    response=str(i),
                    response_with_special_tokens=f"{i} [EOS]",
                    stop_reason="eos",
                )
            )
            if j == 422:
                atomic_json(
                    directory / "windows" / f"{a}.json",
                    dict(job=job, elapsed_s=windows[a], n=423, peaks=[[20 + index, 40 + index]] * 4),
                )
        lines(directory / "predictions.jsonl", rows)
        atomic_json(
            directory / "metrics.json",
            dict(
                run_digest=run["run_digest"],
                protocol_digest=run["protocol_digest"],
                mode="benchmark",
                n=846,
                parity_passed=True,
                reference_kind="independent_native_hf_zero3_b1",
                load_s=12.0,
                warmup_s=2.0,
                throughput_questions_s=846 / sum(windows.values()),
                attempt_windows_s=windows,
                resident_weight_bytes_per_rank=[10] * 4,
                allocated_peak_bytes_per_rank=[20 + index] * 4,
                reserved_peak_bytes_per_rank=[40 + index] * 4,
            ),
        )
        self.seal(directory)

    def seal(self, directory):
        atomic_json(
            directory / "complete.json",
            dict(
                n=846,
                run_digest=read(directory / "run.json")["run_digest"],
                sha256=file_sha(directory / "predictions.jsonl"),
                metrics_sha256=file_sha(directory / "metrics.json"),
            ),
        )

    def publish(self):
        return native_store.publish(self.root, self.dirs[0], self.dirs[1:], self.bench)

    def test_publishes_auditable_profile_and_reuses_it_after_interruption(self):
        diagnostic = self.bench / "diagnostic.json"
        atomic_json(diagnostic, {"production_approved": False})
        before = file_sha(diagnostic)
        commit = native_store._commit_file

        def fail_final(source, target):
            if target.name == "profile.json":
                raise OSError("interrupted publication")
            commit(source, target)

        with patch.object(native_store, "_commit_file", side_effect=fail_final), self.assertRaises(OSError):
            self.publish()
        self.assertFalse((self.bench / "profile.json").exists())
        profile = self.publish()
        self.assertEqual(native_store.valid_profile(self.profile_path, self.root, self.revision), profile)
        self.assertEqual(self.publish(), profile)
        self.assertEqual(file_sha(diagnostic), before)
        selected, files = milestones.profile_files(self.home / "validated")
        self.assertEqual(selected["native_profile_sha256"], file_sha(self.profile_path))
        self.assertTrue(all(f.is_file() for f in files))
        rows, metrics = scaling.load_point(self.bench / "batch-001")
        scaling.assert_equivalent(rows, rows, rows, set(rows))
        self.assertEqual(metrics["protocol_digest"], profile["digest"])
        self.assertEqual(metrics["per_gpu_peak_reserved_bytes"], [42] * 4)
        self.assertEqual(metrics["windows"][0]["elapsed_s"], 848)
        self.assertEqual(rows["q423"]["completed_s"], 425)
        self.assertEqual(rows["q423"]["admitted_s"], 424.5)
        calibrated = capacity.measurement(self.root, self.home, self.pin, self.manifest, set(rows))
        self.assertEqual(calibrated["benchmark_unique_questions"], 846)
        self.assertEqual(calibrated["repeats"], 3)
        self.assertAlmostEqual(calibrated["throughput_questions_s"], 846 * 3 / (848 + 850 + 852))
        run, _, _ = distributed_store.begin(self.home / "production/00000", self.item, self.rows, profile)
        self.assertEqual(run["protocol_digest"], metrics["protocol_digest"])
        self.assertEqual(run["batch_size"], 1)

    def test_independent_executions_cannot_be_copies(self):
        self.write_execution(0, self.dirs[-1])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.publish()
        self.assertFalse((self.bench / "profile.json").exists())

    def test_detects_individual_input_output_and_both_text_divergences(self):
        directory = self.dirs[2]
        original = distributed_store.rows_from(directory / "predictions.jsonl")
        for key, wrong in [
            ("input_ids_hash", "b" * 64),
            ("output_token_ids", [55, 9]),
            ("response", "changed"),
            ("response_with_special_tokens", "changed"),
        ]:
            with self.subTest(key=key):
                changed = [*original[:-1], dict(original[-1], **{key: wrong})]
                lines(directory / "predictions.jsonl", changed)
                self.seal(directory)
                with self.assertRaisesRegex(ValueError, key):
                    self.publish()
                self.assertFalse((self.bench / "profile.json").exists())

    def test_rejects_wrong_protocol_hardware_missing_ids_and_raw_sha(self):
        directory = self.dirs[1]
        self.write_execution(1, directory, dict(self.protocol, enable_thinking=True))
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.publish()
        self.write_execution(1, directory, ranks=[dict(self.ranks[0], uuid="extra"), *self.ranks[1:]])
        with self.assertRaisesRegex(ValueError, "resources"):
            self.publish()
        self.write_execution(1, directory)
        journal = directory / "predictions.jsonl"
        journal.write_text(journal.read_text().split("\n", 1)[1])
        with self.assertRaisesRegex(ValueError, "Damaged"):
            self.publish()
        self.seal(directory)
        with self.assertRaisesRegex(ValueError, "Invalid benchmark point"):
            self.publish()

    def test_rejects_changed_windows_runtime_manifest_and_source_after_commit(self):
        self.publish()
        win = next((self.dirs[0] / "windows").glob("*.json"))
        for path in (
            win,
            self.root / "envs/zero/freeze.txt",
            self.dirs[-1] / "complete.json",
            self.root / "data/manifest.json",
            self.bench / "batch-001/run.json",
        ):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    native_store.valid_profile(self.profile_path, self.root, self.revision)
                path.write_bytes(original)

    def test_successful_vllm_is_never_replaced(self):
        mark = self.bench / "distributed-profile.json"
        atomic_json(mark, dict(independent_hf_output_parity=True, backend="vllm"))
        proof = file_sha(mark)
        with self.assertRaisesRegex(ValueError, "vLLM"):
            self.publish()
        self.assertEqual(file_sha(mark), proof)
        self.assertFalse(self.profile_path.exists())


if __name__ == "__main__":
    unittest.main()
