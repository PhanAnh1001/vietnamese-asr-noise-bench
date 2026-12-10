"""Standard-library tests for the pure helpers of intent/intent_bench.py and intent/train_strong.py (no model, no data)."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "intent"))

import intent_bench as ib  # noqa: E402


class TestIntentBench(unittest.TestCase):
    def test_stratified_sample_is_capped_and_order_independent(self):
        items = [ib.Item(f"{i:04d}", f"intent{i % 3}", "s") for i in range(40)]
        first = ib.stratified_sample(items, cap=5)
        self.assertEqual(first, ib.stratified_sample(list(reversed(items)), cap=5))
        self.assertEqual(len(first), 15)

    def test_paired_bootstrap_and_verdict(self):
        base = [True] * 100
        noisy = [True] * 90 + [False] * 10
        drop, low, high = ib.paired_bootstrap_diff(base, noisy)
        self.assertAlmostEqual(drop, 0.10)
        self.assertGreater(low, 0)
        self.assertEqual(ib.verdict(0.9, drop, low, high), ib.Verdict.PASS)
        self.assertEqual(ib.verdict(0.7, drop, low, high), ib.Verdict.STOP_BASELINE)
        self.assertEqual(ib.verdict(0.9, *ib.paired_bootstrap_diff(base, base)), ib.Verdict.ROBUST)

    def test_text_free_guard(self):
        with self.assertRaises(ValueError):
            ib.assert_text_free({"x": "bật đèn phòng khách"}, ["bật đèn phòng khách"])
        ib.assert_text_free({"acc": 0.9}, ["bật đèn phòng khách"])

    def test_week2_classifier_choice_and_verdict(self):
        self.assertEqual(ib.parse_classifiers("tfidf,xlmr"), [ib.TFIDF, ib.XLMR])
        with self.assertRaises(ValueError):
            ib.parse_classifiers("bert")
        self.assertEqual(ib.week2_verdict(0.85, 0.10, 0.06, 0.14), ib.Week2Verdict.NOT_STRONGER)
        self.assertEqual(ib.week2_verdict(0.90, 0.08, 0.05, 0.11), ib.Week2Verdict.HOLDS)
        self.assertEqual(ib.week2_verdict(0.90, 0.03, 0.01, 0.05), ib.Week2Verdict.WEAKENED)
        self.assertEqual(ib.week2_verdict(0.90, 0.03, -0.01, 0.06), ib.Week2Verdict.CLASSIFIER_DEPENDENT)

    def test_saved_transcripts_round_trip_and_reject_other_sample(self):
        hyps = {cell: ["bật đèn"] for cell in ib.CELL_SNR_DB}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.json"
            ib.save_transcripts(path, "abc", hyps)
            self.assertEqual(ib.load_transcripts(path, "abc"), hyps)
            with self.assertRaises(ValueError):
                ib.load_transcripts(path, "other")

    def test_split_dev_is_stratified_disjoint_and_seeded(self):
        import train_strong as ts
        labels = [i % 4 for i in range(200)] + [9]  # label 9 has one sentence -> stays in train
        train_idx, dev_idx = ts.split_dev(labels)
        self.assertEqual(sorted(train_idx + dev_idx), list(range(201)))
        self.assertEqual([sum(labels[i] == k for i in dev_idx) for k in (0, 1, 2, 3, 9)], [5, 5, 5, 5, 0])
        self.assertEqual((train_idx, dev_idx), ts.split_dev(labels))


if __name__ == "__main__":
    unittest.main()
