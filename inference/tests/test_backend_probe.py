import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from v2 import backend_probe as probe


class ProbeTests(unittest.TestCase):
    def test_sample_is_independent_of_order_and_contains_both_sides(self):
        rows = [dict(id=f"{pair}-{side}-{q}", tipo=t, faixa="fácil", par=pair,
                     lado=side, pergunta=q)
                for t, pair in (("Barras", 1), ("Linhas", 2), ("Barras", 3))
                for side in ("A", "B") for q in ("Q1", "Q2")]
        sample = probe.stratified_pairs(rows, seed=24)
        self.assertEqual(sample, probe.stratified_pairs(list(reversed(rows)), seed=24))
        self.assertEqual(len(sample), 4)
        self.assertEqual(sample[0]["pergunta"], sample[1]["pergunta"])
        self.assertEqual(sample[0]["par"], sample[1]["par"])
        with self.assertRaises(ValueError):
            probe.stratified_pairs(rows[:1], seed=24)

    def test_input_and_output_must_both_match(self):
        row = dict(id="q1", grafico="g1", image_sha256="abc")
        ref = dict(input_ids_hash=probe.digest([2, 4, 5]), output_token_ids=[31, 2], response="cinco")
        engine = SimpleNamespace(prompt_token_ids=[2, 4, 5],
             outputs=[SimpleNamespace(token_ids=[31], text="cinco", finish_reason="stop")])
        compared = probe.compare(row, ref, engine)
        self.assertTrue(compared["same_input_ids"])
        self.assertFalse(compared["same_output_ids"])
        self.assertTrue(compared["same_decoded_text"])
        engine.prompt_token_ids = None
        self.assertFalse(probe.compare(row, ref, engine)["same_input_ids"])

    def test_absent_package_returns_explicit_status(self):
        with TemporaryDirectory() as tmp, patch.object(probe, "inventory", return_value={
                    "vllm_module_present": False, "production_approved": False}):
            args = SimpleNamespace(out=Path(tmp)/"diagnostic")
            self.assertEqual(probe.supervise(args), 2)
            report = json.loads((args.out/"diagnostic.json").read_text())
            self.assertEqual(report["status"], "unavailable")
            self.assertFalse(report["production_approved"])


if __name__ == "__main__":
    unittest.main()
