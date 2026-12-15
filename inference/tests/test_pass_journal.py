import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from v2 import pass_journal as journal


class PassJournalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bench = Path(tmp.name)
        self.identity = {"revision": "abc", "source": "def"}
        self.rows = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
        self.outputs = [
            SimpleNamespace(
                prompt_token_ids=(n,),
                outputs=[
                    SimpleNamespace(token_ids=(n, 19), text=f"n={n}", stop_reason=19, finish_reason="stop")
                ],
            )
            for n in range(3)
        ]
        self.clocks = [
            dict(admitted_s=0, completed_s=1, latency_s=1, batch_size=2),
            dict(admitted_s=0, completed_s=1, latency_s=1, batch_size=2),
            dict(admitted_s=1.5, completed_s=2, latency_s=0.5, batch_size=1),
        ]
        self.sig = journal.output_signature(self.outputs)
        self.ranks = [self.sig, self.sig, self.sig, "0" * 64]

    def save(self, **kwargs):
        return journal.save_pass(
            self.bench,
            self.identity,
            0,
            2,
            self.rows,
            self.outputs,
            self.clocks,
            2.1,
            [(4, 8)] * 4,
            self.ranks,
            **kwargs,
        )

    def load(self, *, identity=None, rows=None, phase="benchmark"):
        return journal.load_pass(
            self.bench, identity or self.identity, 0, 2, self.rows if rows is None else rows, phase=phase
        )

    def test_resume_restores_sequences_clocks_and_original_rank_disagreement(self):
        self.assertIsNone(self.load())
        self.save(phase="benchmark")
        result = self.load()
        self.assertEqual(result.clocks, self.clocks)
        self.assertEqual(result.elapsed_s, 2.1)
        self.assertEqual(result.peaks_by_rank, [[4, 8]] * 4)
        self.assertEqual(result.signatures_by_rank, self.ranks)
        self.assertEqual(journal.output_signature(result.outputs), self.sig)
        seq = result.outputs[2].outputs[0]
        self.assertEqual(
            (seq.token_ids, seq.text, seq.finish_reason, seq.stop_reason), ([2, 19], "n=2", "stop", 19)
        )
        self.assertEqual(result.outputs[1].prompt_token_ids, [1])
        with self.assertRaisesRegex(ValueError, "different generated outputs"):
            self.ranks[3] = self.sig
            self.save(phase="benchmark")
        self.assertIsNone(journal.load_pass(self.bench, self.identity, 1, 2, self.rows, phase="benchmark"))

    def test_changed_identity_inputs_or_order_refuse_resume(self):
        self.save(phase="benchmark")
        for identity, rows in [
            ({"revision": "later"}, self.rows),
            (self.identity, list(reversed(self.rows))),
            (self.identity, [*self.rows[:2], {"id": "c", "changed": True}]),
        ]:
            with self.subTest(identity=identity, rows=rows), self.assertRaises(ValueError):
                self.load(identity=identity, rows=rows)

    def test_content_hash_and_explicit_row_order_are_both_checked(self):
        self.save(phase="benchmark")
        (path,) = self.bench.rglob("*.json")
        record = json.loads(path.read_text())
        record["body"]["records"].reverse()
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "Modified"):
            self.load()
        record["sha256"] = journal.digest(record["body"])
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "order or coverage"):
            self.load()

    def test_diagnostic_and_incomplete_batches_write_nothing(self):
        with self.assertRaises(ValueError):
            self.save(phase="diagnostic")
        self.assertIsNone(self.load(phase="diagnostic"))
        self.clocks.pop()
        with self.assertRaises(ValueError):
            self.save(phase="benchmark")
        self.assertEqual(list(self.bench.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
