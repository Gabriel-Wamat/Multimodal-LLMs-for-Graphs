import unittest
from v2.scheduler import batch_search_stop


class BatchPolicyTest(unittest.TestCase):
    def test_continue_until_saturation_or_constraint(self):
        good={"parity_passed":True}
        rates=lambda *v:[{"rate":n} for n in v]
        self.assertIsNone(batch_search_stop(rates(2,3,4.4),4,0,good))
        self.assertIsNone(batch_search_stop(rates(2,2.03),2,0,good))
        self.assertIn("less than",batch_search_stop(rates(2,2.03,2.06),4,0,good))
        self.assertIn("reference",batch_search_stop(rates(2),2,3,{"parity_passed":False}))
        self.assertIn("CUDA",batch_search_stop(rates(2),2,86,{}))
