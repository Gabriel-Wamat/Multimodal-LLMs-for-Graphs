import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from v2 import telemetry


class TelemetryTests(unittest.TestCase):
    def test_nvidia_smi_restricts_gpu_and_parses_units(self):
        reply=subprocess.CompletedProcess([],0,"3, GPU-aaaa, NVIDIA A100, 81920, 1000, 42, 1200, 60, P0, 140.20\n","")
        with patch.object(telemetry.subprocess,"run",return_value=reply) as mock:
            out=telemetry.gpu_readings({"SLURM_STEP_GPUS":"3"},1)
        self.assertEqual(mock.call_args.args[0][-2:],["-i","3"])
        self.assertEqual(out["devices"][0]["sm_clock_mhz"],1200)
        self.assertEqual(out["devices"][0]["vram_used_mib"],1000)
        self.assertEqual(telemetry.gpu_readings({"SLURM_JOB_ID":"1"},1)["scope"],"unresolved")

    def test_cgroup_job_aggregate(self):
        mount=["230 229 0:30 / /sys/fs/cgroup rw - cgroup2 cgroup rw"]
        group=telemetry.proc_cgroup(1,mount,["0::/slurm/uid_4/job_123/step_batch"],"123")
        self.assertEqual(group,(Path("/sys/fs/cgroup/slurm/uid_4/job_123"),2,"job"))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            (p/"memory.current").write_text("120")
            (p/"memory.max").write_text("max")
            rec=telemetry.memory_readings((p,2,"job"))
            self.assertEqual(rec["current_bytes"],120)
            self.assertIsNone(rec["limit_bytes"])

    def test_wrapper_signal_and_exit_status(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)
            ack=path/"ready"
            log=path/"a.jsonl"
            code="import signal,sys,time;from pathlib import Path;signal.signal(signal.SIGUSR1,lambda *_:sys.exit(75));Path(sys.argv[1]).touch();time.sleep(15)"
            cmd=[sys.executable,"-m","v2.telemetry","run","--output",str(log),"--interval",".1","--",sys.executable,"-c",code,str(ack)]
            proc=subprocess.Popen(cmd)
            try:
                for _ in range(500):
                    if ack.is_file():
                        break
                    time.sleep(.01)
                self.assertTrue(ack.is_file())
                os.kill(proc.pid,signal.SIGUSR1)
                self.assertEqual(proc.wait(timeout=6),75)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            rows=[json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(rows[0]["event"],"start")
            self.assertEqual(rows[-1]["returncode"],75)
            self.assertIn(int(signal.SIGUSR1),rows[-1]["signals_received"])

    def test_embedded_sampler_preserves_original_signal_and_exception(self):
        with tempfile.TemporaryDirectory() as t:
            original=signal.getsignal(signal.SIGUSR1)
            with self.assertRaisesRegex(ValueError,"workload"):
                with telemetry.monitor(t,.1):
                    self.assertEqual(signal.getsignal(signal.SIGUSR1),original)
                    raise ValueError("workload")
            rows=[json.loads(line) for line in next(Path(t).glob("*.jsonl")).read_text().splitlines()]
            self.assertFalse(rows[-1]["completed"])

    def test_output_collision_preserves_child_exit(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"already"
            path.write_text("prior")
            result=subprocess.run([sys.executable,"-m","v2.telemetry","run","--output",str(path),"--",sys.executable,"-c","raise SystemExit(19)"],capture_output=True)
            self.assertEqual(result.returncode,19)
            self.assertEqual(path.read_text(),"prior")


if __name__=="__main__":
    unittest.main()
