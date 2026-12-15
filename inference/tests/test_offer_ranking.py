import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from v2 import offers
from v2.models import atomic_json, read


class Ranking(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.ledger=self.root/"manifests/fleet/neutral-probe-ledger.json"
        self.policy=self.ledger.with_name("neutral-offers.json")
        atomic_json(self.policy,{"enabled":True,"max_forecasts_per_minute":9})
        self.req={"stage":"smoke","partition":"short-simple","gpus":1,"cpus":4,"mem":"24G","time":"01:00:00"}
        self.a={"node":"cluster-node3","partition":"long-complex","qos":"complex"}
        self.b={"node":"cluster-node6","partition":"long-complex","qos":"complex"}
        self.c={"node":"cluster-node4","partition":"short-simple","qos":"simple"}
        self.extra={"node":"cluster-node9","partition":"short-complex","qos":"complex"}
        self.state={"times":[],"profiles":{},"sequence":0}
        self.now=1000000
        self.clock=patch.object(offers.time,"time",return_value=self.now)
        self.clock.start();self.addCleanup(self.clock.stop)

    def sample(self,offer,age,immediate,legacy=False):
        key=offers.quota_key(self.req,offer)
        tag="v2-off-"+key[:16]
        when=self.now-age
        row={"tag":tag,"time":when}
        shape=() if legacy else offers.route_shape(self.req,offer)
        if not legacy:row.update(route=offers.route(offer),shape=shape)
        self.state["profiles"][key]=row
        f=self.root/"manifests/offers"/tag/"forecast.json"
        timestamp=offers.datetime.fromtimestamp(when+(0 if immediate else 7200)).isoformat()
        atomic_json(f,{**offer,"text":f"Job 1 to start at {timestamp} using 4 processors on nodes "+offer["node"]})
        os.utime(f,(when,when))

    def save(self):
        atomic_json(self.ledger,self.state)

    def test_positive_routes_explored_before_deferred_with_no_extra_slurm_queries(self):
        self.sample(self.a,85,True,True);self.sample(self.b,90,True);self.sample(self.c,100,False);self.save()
        with patch.object(offers,"exec_cmd",side_effect=AssertionError("ranking made SLURM RPC")):
            self.assertEqual(offers.rank_candidates(self.root,self.req,[self.c,self.extra,self.a,self.b]),
                             [self.b,self.a,self.extra,self.c])

    def test_expired_forecast_no_longer_biases_search(self):
        self.sample(self.a,offers.FORECAST_TTL+1,True);self.save()
        self.assertEqual(offers.rank_candidates(self.root,self.req,[self.a,self.extra]),[self.extra,self.a])

    def test_exploration_token_is_checked_against_shared_budget(self):
        self.sample(self.a,84,True);self.sample(self.c,100,False);self.state["sequence"]=2;self.save()
        opts=[self.a,self.c,self.extra]
        self.assertIsNone(offers.bounded_tag(self.root,self.req,self.a,opts))
        self.assertTrue(offers.bounded_tag(self.root,self.req,self.extra,opts))
        self.assertTrue(offers.bounded_tag(self.root,self.req,self.a,opts))
        self.assertEqual(read(self.ledger)["sequence"],4)

    def test_canonical_shape_ignores_preferred_partition_for_cooldown(self):
        self.assertTrue(offers.bounded_tag(self.root,self.req,self.a))
        self.assertIsNone(offers.bounded_tag(self.root,{**self.req,"partition":"long-simple"},self.a))

    def test_misaligned_capacity_still_preserves_gpu_fit_priority(self):
        self.sample(self.a,85,True);self.save()
        probable={**self.c,"storage_floor_rank":0}
        tight={**self.a,"requested_gpus":4,"storage_floor_rank":2}
        self.assertEqual(offers.rank_candidates(self.root,self.req,[tight,probable]),[probable,tight])

    def test_quota_never_exceeds_nine_per_rolling_minute(self):
        atomic_json(self.policy,{"enabled":True,"max_forecasts_per_minute":40})
        for i in range(12):
            allowed=offers.bounded_tag(self.root,self.req,{**self.c,"node":f"n{i}"})
            self.assertEqual(bool(allowed),i<9)

    def test_pending_at_ambiguous_receipt_is_cancelled_in_first_poll(self):
        with patch.object(offers,"named_jobs",return_value=[("9","PENDING")]) as rows,patch.object(offers,"cancel_pending") as cancel:
            self.assertEqual(offers.recover_receipt(self.root,"tag"),"9")
            rows.assert_called_once_with("tag");cancel.assert_called_once_with("tag","9")


if __name__=="__main__":unittest.main()
