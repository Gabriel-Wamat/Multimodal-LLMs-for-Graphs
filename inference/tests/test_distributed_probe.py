import argparse
import json
import hashlib
import socket
import tempfile
import unittest
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from v2 import distributed_probe as dp
from v2 import distributed_store as journals
from v2 import distributed_fleet
from v2.zero_reference import ze_config, open_journal
from v2.native_generation import produce
from v2.vllm_env import cached_install_lock, locked_requirements
from v2.storage import collect
from v2.scaling import load_point, assert_equivalent
from v2.offline import reject_external


class DistributedTest(unittest.TestCase):
    def test_zero_reference_has_full_gpu_residence(self):
        cfg = ze_config()["zero_optimization"]
        self.assertEqual(cfg["stage"], 3)
        self.assertEqual(cfg["offload_param"]["device"], "none")
        self.assertEqual(cfg["offload_optimizer"]["device"], "none")
        cmd = dp.slurm_cmd(Path("/r"), "/r/python", Path("/run"), None, phase="reference")
        self.assertEqual(cmd[-1], "--zero-reference")
        self.assertIn("--immediate=1", cmd)

    def test_distributed_time_tracks_production_and_uses_partition_cap(self):
        cmd = dp.slurm_cmd(Path("/r"), "/r/p", Path("/out"), None, phase="production", time_limit="01:12:00")
        self.assertIn("--time=01:12:00", cmd)
        with self.assertRaises(ValueError):
            dp.slurm_cmd(Path("/r"), "/r/p", Path("/out"), None, time_limit="3-00:00:00")

    def test_dedicated_runtime_lock_pins_original_wheel(self):
        row = {
            "metadata": {"name": "wheel"},
            "download_info": {
                "url": "https://example.org/a.whl",
                "archive_info": {"hashes": {"sha256": "a" * 64}},
            },
        }
        self.assertEqual(
            locked_requirements([row]), "wheel @ https://example.org/a.whl --hash=sha256:" + "a" * 64 + "\n"
        )
        row["download_info"]["archive_info"]["hashes"].clear()
        with self.assertRaises(ValueError):
            locked_requirements([row])

    def test_cached_wheel_survives_offline_with_original_hash(self):
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            wheel = "https://example.org/pkg-1.0-py3-none-any.whl"
            key = hashlib.sha224(wheel.encode()).hexdigest()
            blob = folder.joinpath("http-v2", *key[:5], key + ".body")
            row = {
                "metadata": {"name": "pkg"},
                "download_info": {"url": wheel, "archive_info": {"hashes": {"sha256": "a" * 64}}},
            }
            self.assertIsNone(cached_install_lock(folder, folder, [row]))
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"fixture")
            lock = cached_install_lock(folder, folder, [row])
            self.assertIn("file://", lock.read_text())
            self.assertIn(" --hash=sha256:" + "a" * 64, lock.read_text())
            self.assertEqual((folder / "wheels/pkg-1.0-py3-none-any.whl").resolve(), blob.resolve())

    def test_native_oracle_rolls_back_uncommitted_timing_tail(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            run = {"run_digest": "r"}
            row = {"id": "a", "attempt": "abc", "run_digest": "r"}
            (out / "predictions.jsonl").write_text(json.dumps(row) + "\n")
            self.assertEqual(open_journal(out, run, [{"id": "a"}]), {})
            self.assertEqual((out / "predictions.jsonl").read_text(), "")
            (out / "windows").mkdir()
            (out / "windows/abc.json").write_text('{"n":1}')
            (out / "predictions.jsonl").write_text(json.dumps(row) + "\n")
            self.assertEqual(open_journal(out, run, [{"id": "a"}]), {"a": row})

    def test_native_route_requires_evidence_for_the_current_reference(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            oracle = root / "oracle"
            oracle.mkdir()
            bench = root / "bench"
            bench.mkdir()
            item = root / "data/benchmark.jsonl"
            item.parent.mkdir()
            item.write_text("dataset")
            (oracle / "run.json").write_text('{"run_digest":"reference"}')
            reason = dict(
                production_approved=False, revision="x", artifact_sha256=dp.file_sha(item), hf_run_digest="other"
            )
            (bench / "diagnostic.json").write_text(json.dumps(reason))
            with patch.object(distributed_fleet, "overlay", return_value=True):
                self.assertIsNone(distributed_fleet.native_reason(root, {"revision": "x"}, oracle, bench))
                reason["hf_run_digest"] = "reference"
                (bench / "diagnostic.json").write_text(json.dumps(reason))
                self.assertIn("vLLM", distributed_fleet.native_reason(root, {"revision": "x"}, oracle, bench))
                self.assertTrue((bench / "native-route.json").is_file())

    def test_native_production_commits_synthetic_shard_and_skips_completed_rows(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            out = root / "production"
            item = root / "data/shards/00000.jsonl"
            item.parent.mkdir(parents=True)
            rows = [dict(id=q, grafico="chart", image="chart.png") for q in ("a", "b")]
            item.write_text("".join(json.dumps(r) + "\n" for r in rows))
            (root / "data/manifest.json").write_text(
                json.dumps({"files": {"shards/00000.jsonl": dp.file_sha(item)}})
            )
            profile = dict(repo_id=dp.REPO, revision="9" * 40, digest="native", selected_batch=1)
            torch = SimpleNamespace(
                cuda=SimpleNamespace(
                    reset_peak_memory_stats=lambda: None,
                    max_memory_allocated=lambda: 10,
                    max_memory_reserved=lambda: 15,
                )
            )
            dist = SimpleNamespace(
                broadcast_object_list=lambda *a, **k: None,
                barrier=lambda: None,
                all_gather_object=lambda to, v: to.__setitem__(slice(None), [v] * 4),
            )
            calls = []

            def fixture(row):
                calls.append(row["id"])
                return dict(row, response="42", output_token_ids=[42]), 0.001

            with (
                patch("v2.native_generation.lock", side_effect=lambda *a, **k: nullcontext()),
                patch.object(journals, "allocation_end", return_value=9999999999),
                patch.dict("os.environ", {"SLURM_JOB_ID": "1"}),
            ):
                for i in range(2):
                    self.assertEqual(produce(root, out, [0], profile, fixture, 0, torch, dist, 1.0, 0.2, 0.02), 0)
            self.assertEqual(calls, ["a", "b"])
            committed = json.loads((out / "00000/complete.json").read_text())
            self.assertEqual(committed["n"], 2)
            self.assertEqual(committed["sha256"], dp.file_sha(out / "00000/predictions.jsonl"))

    def test_fleet_defers_download_when_distributed_runtime_missing(self):
        with tempfile.TemporaryDirectory() as t, patch.object(distributed_fleet.subprocess, "run") as slurm:
            self.assertIn("zero", distributed_fleet.admission(Path(t), {"revision": "9" * 40}))
            slurm.assert_not_called()

    def test_canonical_benchmark_points_match_auditors(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            bench = root / "run/bench"
            bench.mkdir(parents=True)
            rank = dict(local=0, devices=[{"name": "mock", "bytes": 100}])
            profile = dict(
                repo_id=dp.REPO,
                revision="9" * 40,
                ranks=[rank] * 4,
                verified_batches=[1, 2],
                selected_batch=2,
                digest="fixture",
                dataset_sha256="dataset",
                benchmark_sha256="bench",
                sources={},
                reference_run="ref",
            )
            (bench / "distributed-profile.json").write_text(json.dumps(profile))
            rows = [dict(id="q1", grafico="g")]
            outputs = [
                SimpleNamespace(
                    outputs=[SimpleNamespace(text="42", token_ids=[42], finish_reason="stop", stop_reason=None)]
                )
            ]
            clock = [dict(latency_s=1.0, admitted_s=0.0, completed_s=1.0, batch_size=1)]
            with patch.dict("os.environ", {"SLURM_JOB_ID": "42"}):
                journals.publish_calibration(
                    bench,
                    root,
                    profile,
                    rows,
                    outputs,
                    outputs,
                    clock,
                    clock,
                    [{"input_ids_hash": "known"}],
                    [{"b1_s": 2.0, "b2_s": 1.0}] * 3,
                    [[(2, 3), (3, 4)]] * 4,
                    3.0,
                    1.0,
                    SimpleNamespace(batch_decode=lambda *_a, **_k: ["42"]),
                )
            a, _ = load_point(bench / "batch-001")
            b, _ = load_point(bench / "batch-002")
            assert_equivalent(b, a, b, {"q1"})
            self.assertEqual(json.loads((bench / "profile.json").read_text())["selected"]["rate"], 1)

    def test_no_gpu_queue_or_single_node_fallback(self):
        cmd = dp.slurm_cmd(Path("/x"), "/x/python", Path("/outputs"), None)
        for arg in (
            "srun",
            "--immediate=1",
            "--ntasks-per-node=1",
            "--gres=gpu:2",
            "--nodes=2",
            "--nodelist=cluster-node7,cluster-node9",
        ):
            self.assertIn(arg, cmd)
        self.assertNotIn("sbatch", cmd)

    def test_absent_runtime_cannot_attempt_allocation(self):
        with tempfile.TemporaryDirectory() as t:
            dest = Path(t) / "out"
            args = argparse.Namespace(
                action="run", root=Path(t), out=dest, reference=None, profile=None, phase=None, shards="all"
            )
            with (
                patch("argparse.ArgumentParser.parse_args", return_value=args),
                patch("platform.system", return_value="Linux"),
                patch("socket.gethostname", return_value="slurm-client1"),
                patch.object(dp, "backend_version", return_value=None),
                patch.object(dp.subprocess, "run") as submit,
            ):
                self.assertEqual(dp.main(), 78)
                self.assertIsNone(json.loads((dest / "unavailable.json").read_text())["found"])
                submit.assert_not_called()

    def test_gpu_workers_block_http_and_external_python_sockets(self):
        with self.assertRaises(RuntimeError):
            reject_external("http.client.connect", (object(), "remote", 443))
        ipv4 = SimpleNamespace(family=socket.AF_INET)
        with self.assertRaises(RuntimeError):
            reject_external("socket.connect", (ipv4, ("8.8.8.8", 13818)))
        reject_external("socket.connect", (ipv4, ("127.0.0.1", 5001)))
        reject_external("subprocess.Popen", ("scontrol",))
        reject_external("socket.connect", (SimpleNamespace(family=socket.AF_UNIX), "/tmp/local"))

    def test_shards_resume_then_pass_campaign_collector(self):
        with tempfile.TemporaryDirectory() as t:
            work = Path(t)
            out = work / "production/00000"
            items = work / "items.jsonl"
            row = {"id": "abc", "grafico": "chart", "image": "data/images/chart.png"}
            items.write_text(json.dumps(row) + "\n")
            profile = {"repo_id": dp.REPO, "digest": "profile", "revision": "9" * 40, "selected_batch": 1}
            run, seen, done = journals.begin(out, items, [row], profile)
            self.assertFalse(done)
            generated = dict(
                row,
                run_digest=run["run_digest"],
                protocol_digest="profile",
                revision="9" * 40,
                status="ok",
                model_id=dp.REPO,
                response="42",
                output_token_ids=[42],
                attempt="attempt",
                admitted_s=0.0,
                completed_s=2.0,
            )
            journals.append(out, [generated])
            with (out / "predictions.jsonl").open("ab") as f:
                f.write(b'{"id":"interrupted')
            run, seen, done = journals.begin(out, items, [row], profile)
            self.assertEqual(seen, {"abc": generated})
            journals.finish(out, run, seen, [row], [(10, 15)] * 4, 1.0, 0.1)
            self.assertTrue(journals.begin(out, items, [row], profile)[2])
            captured = collect(work / "production", {"abc": row}, dp.REPO, {run["items_sha256"]})
            self.assertEqual(captured[0], {"abc": generated})
            self.assertEqual(captured[3], 0)


if __name__ == "__main__":
    unittest.main()
