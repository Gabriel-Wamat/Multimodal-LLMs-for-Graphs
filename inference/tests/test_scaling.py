import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from v2.scaling import assert_equivalent, run_pair, split_pairs, window_stats


class ScalingTests(unittest.TestCase):
    def test_complete_pairs_and_load_balance(self):
        rows=[]
        sizes={}
        for pair in range(36):
            for side in ('A','B'):
                graph=f'{pair}{side}'
                sizes[graph]=dict(width=50+2*pair,height=80)
                for k in range(6+pair%6):
                    rows.append(dict(id=f'{graph}-{k}',par=pair,lado=side,grafico=graph))
        left,right=split_pairs(rows,sizes)
        self.assertEqual(len({x['par'] for x in left}),18)
        self.assertEqual(len({x['par'] for x in right}),18)
        self.assertFalse({x['par'] for x in left}&{x['par'] for x in right})
        self.assertEqual(len(left)+len(right),len(rows))

    def test_window_accounts_for_uneven_ranks(self):
        metrics=[dict(windows=[dict(n=3,host_begin_s=2,host_end_s=9)]),
                 dict(windows=[dict(n=1,host_begin_s=3,host_end_s=5)])]
        r=window_stats(metrics,[3,1],1)
        self.assertEqual(r['throughput_questions_s'],4/7)
        self.assertEqual(r['overlap_s'],2)
        metrics[1]['windows'][0].update(host_begin_s=10,host_end_s=12)
        with self.assertRaisesRegex(ValueError,'concurrently'):
            window_stats(metrics,[3,1],1)

    def test_rejects_input_or_output_change(self):
        row=dict(parity_key='p',protocol_digest='q',output_token_ids=[0],response='',input_ids_hash='T')
        golden={'q':row}
        for k,v in [('input_ids_hash','T2'),('output_token_ids',[4]),('response','x'),('protocol_digest','x')]:
            with self.assertRaises(ValueError):
                assert_equivalent({'q':{**row,k:v}},golden,golden,{'q'})
        assert_equivalent(golden,golden,golden,{'q'})

    def test_two_process_barrier(self):
        code='''from pathlib import Path
import sys,time
barrier=Path(sys.argv[2])
(barrier/('ready-'+sys.argv[4]+'.json')).write_text('{}')
while not (barrier/'go.json').exists():time.sleep(.01)
'''
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            cmd=[sys.executable,'-c',code]
            times=run_pair([cmd,cmd],[os.environ.copy(),os.environ.copy()],path,6)
            self.assertGreater(times['processes_start_to_finish_s'],times['processes_start_to_barrier_s'])
            self.assertTrue((path/'barrier/go.json').is_file())


if __name__=='__main__':
    unittest.main()
