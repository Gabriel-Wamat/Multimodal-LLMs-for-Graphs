import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory

from v2.v21 import plan, launch


class ReleaseTests(TestCase):
    def test_plan_snapshot(self):
        source = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "data").mkdir()
            (root / "manifests/v21").mkdir(parents=True)
            (root / "data/catalog.json").write_bytes((source / "catalog.json").read_bytes())
            for name in ["manifests/registry.json", "manifests/v21/overrides.json"]:
                (root / name).write_bytes((source / name).read_bytes())
            snapshot = source / "manifests/v21/plan.snapshot.json"
            self.assertEqual(plan.build(root), json.loads(snapshot.read_text()))

    def test_cancel_first_pending(self):
        args = SimpleNamespace(time="01:00:00", gpus=1, mem="40G", cpus=8, command=["python"])
        offer = dict(node="node", partition="short-simple", qos="simple")
        result = SimpleNamespace(stdout="123", stderr="", returncode=0)
        with patch.object(launch, "sh", return_value=result) as sh, patch.object(
            launch, "immediate", return_value=True
        ), patch.object(launch, "state", return_value=("PENDING", "Priority")) as state:
            job, _ = launch.try_offer(Path("."), offer, args, "test", "log")
            self.assertIsNone(job)
            state.assert_called_once_with("123")
            sh.assert_called_with(["scancel", "123"])
