import json
from pathlib import Path
import tempfile
import unittest
from v2.data import file_hash
from v2.models import atomic_json, manifest_path
from v2.runtime_stats import union_seconds, percentiles, report


class TimingTest(unittest.TestCase):
    def test_disjoint_concurrent_and_contained_jobs(self):
        self.assertEqual(union_seconds([(5,10), (0,7), (12,14), (1,2)]), 12)
        self.assertEqual(union_seconds([]), 0)
        with self.assertRaises(ValueError):
            union_seconds([(4,3)])
        self.assertEqual(percentiles([.2, .1, .3])["p95"], .3)

    def test_validated_report_accounts_for_parallelism_and_retried_graphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            model=root/"runs"/"paper"/"small"
            done=model/"validated"
            done.mkdir(parents=True)
            raw=done/"predictions.jsonl"
            rows=[dict(grafico=g,attempt=a,admitted_s=b,completed_s=e,latency_s=e-b)
                  for g,a,b,e in [("A","1",0,1),("A","1",.5,3),("B","2",1,2),("B","3",0,2)]]
            raw.write_text("".join(json.dumps(r)+"\n" for r in rows))
            atomic_json(done/"complete.json",{"n":4,"repo_id":"R/M","revision":"r","files":{"predictions.jsonl":file_hash(raw)}})
            atomic_json(done/"provenance.json",[{"metrics":{"load_s":2,"warmup_s":1,"peak_allocated_bytes":8,"peak_reserved_bytes":9}}])
            for i,(b,e) in enumerate([(10,20),(15,25)]):
                atomic_json(model/"production"/str(i)/"clock-0.json",{"started":b,"finished":e})
            atomic_json(manifest_path(root,"R/M"),{"revision":"r","state":"ready","fetch_verify_seconds":4,"bytes":100,
                        "acquisition_started_unix_s":1,"acquisition_finished_unix_s":5})
            result=report(root,"paper","small")
            self.assertEqual(result["production_wall_with_live_worker_s"],15)
            self.assertEqual(result["production_worker_process_s"],20)
            self.assertEqual(result["chart_latency_single_attempt_s"]["p50"],3)
            self.assertEqual(result["charts_spanning_retries"],1)
            self.assertEqual(result["acquisition"]["source"],"wall_clock")
