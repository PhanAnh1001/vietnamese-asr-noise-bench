"""Standard-library tests for the pure helpers of dialect/dialect_bench.py (no model, no data)."""
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dialect"))

import dialect_bench as db  # noqa: E402


def records(region, provinces, speakers_per_province, per_speaker, seconds=10.0):
    return [db.Record(f"{region}-{p}-{s}-{k}", region, f"P{p}", f"{region}{p}_{s}", seconds)
            for p in range(provinces) for s in range(speakers_per_province) for k in range(per_speaker)]


class SelectTest(unittest.TestCase):
    def test_spreads_provinces_one_per_speaker_and_skips_long(self):
        pool = [r for g in db.REGIONS for r in records(g, 3, 4, 2)]
        pool.append(db.Record("long", "North", "P0", "longspk", 31.0))
        chosen = db.select_sample(pool, per_region=6)
        self.assertEqual(chosen, db.select_sample(pool, per_region=6))  # deterministic
        north = [r for r in chosen if r.region == "North"]
        self.assertEqual(Counter(r.province for r in north), {"P0": 2, "P1": 2, "P2": 2})
        self.assertEqual(max(Counter(r.speaker for r in chosen).values()), 1)
        self.assertNotIn("long", {r.key for r in chosen})

    def test_falls_back_to_two_per_speaker(self):
        pool = [r for g in db.REGIONS for r in records(g, 1, 3, 3)]
        chosen = db.select_sample(pool, per_region=5)
        self.assertEqual(max(Counter(r.speaker for r in chosen).values()), 2)
        with self.assertRaises(ValueError):
            db.select_sample(pool, per_region=7)


class AggregateTest(unittest.TestCase):
    def test_gap_delta_and_verdicts(self):
        rows = []
        base = {"North": 10, "Central": 20, "South": 15}
        bump = {"North": 0, "Central": 10, "South": 0}  # Central widens by 10 pt in noise
        for g in db.REGIONS:
            for s in range(8):
                for c in db.CELLS:
                    e = base[g] + (bump[g] if c.snr_db else 0) + (s % 3)
                    rows.append(db.Row(f"{g}{s}", g, f"{g}{s}", c.name, e, 100))
        out = db.aggregate(rows, resamples=200)
        self.assertTrue(out["checkpoint"]["passed"])
        self.assertEqual(out["gaps"]["Central-North"]["pink_5db"]["verdict"], "widens")
        self.assertAlmostEqual(out["gaps"]["Central-North"]["pink_5db"]["delta_vs_clean_pt"], 10.0)
        self.assertEqual(out["gaps"]["South-North"]["pink_10db"]["verdict"], "equal")

    def test_verdict_rule(self):
        self.assertEqual(db.verdict(2.5, [-0.5, 5.0]), db.Verdict.UNCLEAR)
        self.assertEqual(db.verdict(-1.5, [-3.0, -0.1]), db.Verdict.UNCLEAR)


if __name__ == "__main__":
    unittest.main()
