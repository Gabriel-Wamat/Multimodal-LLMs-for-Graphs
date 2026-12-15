import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from v2.capacity import (PartiallyPersistedWindow, display_report, export_calibration,
                         latency, materialize, persisted_window_rate, production_rate, projection, scaling_points)
from v2.data import file_hash, lines, write_json


class CapacityTests(unittest.TestCase):
    def test_persisted_window_validates_timing_scope(self):
        window=dict(n=2,repeat=0,elapsed_s=4,host_begin_s=100,host_end_s=104)
        m=dict(n=2,mode='benchmark',parity_passed=True,windows=[window],throughput_questions_s=1)
        self.assertEqual(persisted_window_rate(m),.5)
        native=dict(n=2,repeat=0,elapsed_s=4,attempt_windows_s={'first':1.5,'second':2.5})
        self.assertEqual(persisted_window_rate(dict(m,windows=[native])),.5)
        for invalid in (dict(window,repeat=1),dict(window,n=1),dict(window,host_end_s=106),
                        dict(window,host_begin_s=None),dict(window,elapsed_s=float('nan')),
                        dict(native,attempt_windows_s={}),dict(native,attempt_windows_s=[4]),
                        dict(n=2,repeat=0,elapsed_s=4)):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                persisted_window_rate(dict(m,windows=[invalid]))
        with self.assertRaises(ValueError):
            persisted_window_rate(dict(m,parity_passed=False))
        self.assertEqual(production_rate({'distributed_profile_sha256':'sha'},m,None),
                         (1,'distributed_benchmark_without_journal_io'))

    def test_resumed_benchmark_only_claims_full_writes_if_all_records_are_current(self):
        with TemporaryDirectory() as name:
            point=Path(name)
            m=dict(n=2,mode='benchmark',parity_passed=True,throughput_questions_s=1,
                   windows=[dict(n=2,repeat=0,elapsed_s=4,host_begin_s=100,host_end_s=104)])
            write_json(point/'complete.json',dict(attempt='current'))
            write_json(point/'attempt-current.json',dict(attempt='current'))
            self.assertEqual(production_rate({},m,point),(.5,'persisted_benchmark_window'))
            write_json(point/'attempt-prev.json',dict(attempt='prev'))
            records=[dict(id='1',attempt='current'),dict(id='2',attempt='current')]
            def seal():
                journal=point/'predictions.jsonl'
                lines(journal,records)
                write_json(point/'complete.json',dict(attempt='current',sha256=file_hash(journal)))
            seal()
            self.assertEqual(production_rate({},m,point),(.5,'persisted_benchmark_window'))
            records[0]['attempt']='prev'
            seal()
            self.assertEqual(production_rate({},m,point),(1,'generation_windows_without_full_journal'))
            with self.assertRaises(PartiallyPersistedWindow):
                persisted_window_rate(m,directory=point)
            records[0].pop('attempt')
            seal()
            with self.assertRaisesRegex(ValueError,'Invalid attempt'):
                production_rate({},m,point)
            (point/'predictions.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError,'Damaged'):
                production_rate({},m,point)

    def test_scaling_uses_two_concurrent_first_windows_for_persisted_rate(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            prof=root/'profile.json'
            write_json(prof,{'selected':{}})
            path=root/'scaling/replicas-02/job-123'
            path.mkdir(parents=True)
            write_json(path/'scaling.json',dict(job='123',benchmark_sha256='input',revision='sha',
                       profile_sha256=file_hash(prof),measured_two_gpu_rate=4/6,repeats=2,
                       input_and_output_tokens_match=True,replica_load_s=[1,1],replica_warmup_s=[2,2],processes_start_to_finish_s=10))
            hw={'gpus':['GPU'],'vram_bytes':[20]}
            merged={}
            points=[]
            for rank, splits in enumerate(((100,104,106),(101,105,106))):
                rank_dir=path/f'rank-{rank}'
                rank_dir.mkdir()
                write_json(rank_dir/'complete.json',{'attempt':'current'})
                row=dict(id=str(rank),attempt='current',revision='sha',parity_key='p',protocol_digest='d',
                         response='sim',output_token_ids=[1],input_ids_hash='i')
                rows={row['id']:row}
                windows=[dict(repeat=i,n=1,elapsed_s=b-a,host_begin_s=a,host_end_s=b)
                         for i,(a,b) in enumerate(zip(splits,splits[1:]))]
                merged.update(rows)
                points.append((rows,dict(n=1,resources=hw,mode='benchmark',parity_passed=True,windows=windows)))
            with patch('v2.capacity.load_point',side_effect=points):
                [sample]=scaling_points(root,root,prof,{'files':{'benchmark.jsonl':'input'}},merged,merged,
                                        {'resources':hw,'throughput_questions_s':1})
            self.assertAlmostEqual(sample['rate'],4/6)
            self.assertAlmostEqual(sample['persisted_throughput_questions_s'],2/5)

    def test_separate_model_reload_per_wave(self):
        p=projection(1000,32,9,1,40,2)
        self.assertEqual((p['inference_s'],p['load_and_warmup_s'],p['total_compute_wall_s']),(25,160,185))

    def test_overlapped_graph_latency(self):
        rows={'1':dict(grafico='X',latency_s=4,admitted_s=1,completed_s=5),'2':dict(grafico='X',latency_s=5,admitted_s=2,completed_s=7)}
        self.assertEqual(latency(rows)['grafico_s']['p95'],6)

    def test_unmeasured_model_not_projected(self):
        row={'model':'X','stage':3,'weights_gb':470.,'gpu_estimate':'8 de 80 GB','calibration':None,'pin_state':'pinned','notes':['multi']}
        report=display_report(dict(models=[row],shards=32,questions=58607))
        self.assertIn('sem medição',report)
        self.assertIn('excede quatro GPUs',report)
        self.assertNotIn('Inferência + overhead (h)',report)

    def test_validate_profile_and_export_technical_samples(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            data=root/'data'
            data.mkdir()
            labels=[dict(id=q,grafico='graph'+q) for q in ('1','2')]
            lines(data/'benchmark.jsonl',labels)
            cat=[dict(slug='test',repo_id='org/test',stage=1,weights_gb=1.7,model='Test',gpu_estimate='1 de 24 GB')]
            write_json(data/'catalog.json',cat)
            hashes={k:file_hash(data/k) for k in ('benchmark.jsonl','catalog.json')}
            write_json(data/'manifest.json',dict(files=hashes,benchmark_questions=2,questions=58,shards=4,dataset_sha256='source'))
            md=root/'manifests'
            md.mkdir()
            write_json(md/'registry.json',dict(catalog_sha256=hashes['catalog.json'], models={'test':dict(state='pinned',revision='sha')}))
            b=root/'runs/test-run/test/bench'
            point=b/'batch-001'
            point.mkdir(parents=True)
            model=dict(repo_id='org/test',revision='sha',dtype='auto')
            write_json(b/'profile.json',dict(inputs={'dataset_sha256':'source','profile':model},selected={'batch_size':1,'rate':1}))
            records=[dict(l,model_id='org/test',revision='sha',protocol_digest='proto',run_digest='run',attempt='current',output_token_ids=[1],input_ids_hash='i',
                          parity_key='p',response='sim',completed_s=1.2,admitted_s=1.0,latency_s=.2) for l in labels]
            lines(point/'predictions.jsonl',records)
            windows=[dict(n=2,repeat=i,elapsed_s=end-begin,host_begin_s=begin,host_end_s=end)
                     for i,(begin,end) in enumerate(((100,104),(105,106),(107,108)))]
            metrics=dict(n=2,run_digest='run',mode='benchmark',parity_passed=True,protocol_digest='proto',windows=windows,
                         resources={'gpus':['GPU']},throughput_questions_s=1,peak_allocated_bytes=1,peak_reserved_bytes=2,load_s=2,warmup_s=1)
            write_json(point/'metrics.json',metrics)
            write_json(point/'run.json',dict(run_digest='run',protocol_digest='proto',items_sha256=hashes['benchmark.jsonl'],mode='benchmark'))
            write_json(point/'complete.json',dict(n=2,run_digest='run',attempt='current',sha256=file_hash(point/'predictions.jsonl'),metrics_sha256=file_hash(point/'metrics.json')))
            report=materialize(root,['test-run','missing'])
            self.assertEqual(report['calibrated'],1)
            m=report['models'][0]['calibration']
            self.assertEqual((m['throughput_questions_s'],m['persisted_throughput_questions_s']),(1,.5))
            self.assertEqual((m['timed_questions_including_repeats'],m['total_timed_window_s']),(6,6))
            [projection]=m['estimates']
            self.assertEqual((projection['inference_s'],projection['total_compute_wall_s']),(116,128))
            self.assertEqual(projection['rate_source'],'persisted_benchmark_window')
            self.assertIn('admissão → conclusão p50/p95',display_report(report))
            if importlib.util.find_spec('pyarrow'):
                self.assertEqual(export_calibration(root,report)[0]['kind'],'calibration_only')
                refreshed=materialize(root,['test-run'])
                self.assertGreater(refreshed['models'][0]['calibration']['parquet_calibration_io']['projected_bytes_same_schema'],0)
                self.assertIn('Parquet',display_report(refreshed))
            (point/'predictions.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError,'Damaged'):
                materialize(root,['test-run'])


if __name__=='__main__':
    unittest.main()
