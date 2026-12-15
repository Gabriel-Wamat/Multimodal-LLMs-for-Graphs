import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from v2.accounting import collect, elapsed_seconds, gpu_count


class AccountingTest(unittest.TestCase):
    def test_duration_and_allocation(self):
        self.assertEqual(elapsed_seconds("1-01:02:03"), 90123)
        self.assertEqual(elapsed_seconds("07:04"), 424)
        self.assertIsNone(elapsed_seconds("Unknown"))
        self.assertEqual(gpu_count("cpu=8,gres/gpu=2,node=1"), 2)
        self.assertIsNone(gpu_count("cpu=2,node=1"))

    def test_workdir_after_a_multiline_command(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            output=(f"JobId=14 JobName=v2-audit JobState=COMPLETED TRES=cpu=1 RunTime=00:00:02 Command=python -c import sys\n"
                    f"print(1) WorkDir={root}\n"
                    "JobId=15 JobName=unrelated WorkDir=/elsewhere JobState=RUNNING")
            with patch("v2.accounting.subprocess.run",return_value=SimpleNamespace(stdout=output)):
                records=json.loads(collect(root).read_text())["jobs"]
            self.assertEqual(set(records),{"14"})
            self.assertEqual(records["14"]["gpu_hours"],0)
