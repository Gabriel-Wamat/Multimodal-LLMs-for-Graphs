import unittest
from v2.scorer_audit import csv_count,independent_numeric,oracle,parser_probes


class AuditTest(unittest.TestCase):
    def test_oracle_independent_locale_and_boundaries(self):
        rows={'q':dict(id='q',resposta='73.870',formato='número',valor=73870,tol_segura=.05,correcao='tolerância')}
        audit=oracle(rows)
        self.assertEqual(audit['errors'],[])
        self.assertEqual(audit['boundaries'],dict(inclusive=2,inclusive_pass=2,outside=2,outside_rejected=2))
        self.assertIsNone(independent_numeric('0.45'))

    def test_structural_checks_and_list_order(self):
        data=[{'grupo':'A'},{'grupo':'A'},{'grupo':'B'}]
        self.assertEqual(csv_count('DGR-N1-1',['grupo','x','y'],data),2)
        self.assertEqual(csv_count('DIS-N1-1',['x','y'],data),3)
        probes=parser_probes()
        self.assertFalse(next(r['accepted'] for r in probes if r['answer']=='Beta, Alfa, Gama'))
        self.assertTrue(next(r['accepted'] for r in probes if r['answer']=='Alfa; Beta; Gama'))
