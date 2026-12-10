import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vad"))

from run_vad import score_cell  # noqa: E402
from vad_bench import (Segment, count_false_alarms, end_latency_s, is_missed, is_missed_v2,  # noqa: E402
                       merge_segments)


class VadScoringTest(unittest.TestCase):
    def test_miss_v1_needs_one_segment_over_half_v2_uses_union(self):
        split = [Segment(1.0, 1.9, 2.2), Segment(2.5, 3.0, 3.3)]  # 1.4 s of 2 s, single pieces < 50 %
        self.assertTrue(is_missed(split, 1.0, 3.0))
        self.assertFalse(is_missed_v2(split, 1.0, 3.0))

    def test_latency_uses_decision_time_of_best_segment(self):
        segs = [Segment(0.2, 0.4, 0.7), Segment(1.0, 3.1, 3.4)]
        self.assertAlmostEqual(end_latency_s(segs, 1.0, 3.0), 0.4)
        self.assertIsNone(end_latency_s([], 1.0, 3.0))

    def test_false_alarms_count_segments_of_at_least_200ms(self):
        segs = [Segment(0.0, 0.19, 0.5), Segment(1.0, 1.2, 1.5), Segment(2.0, 2.5, 2.8)]
        self.assertEqual(count_false_alarms(segs), 2)

    def test_merge_joins_gaps_under_300ms_and_waits_the_gap(self):
        merged = merge_segments([Segment(1.0, 1.9, 2.0), Segment(2.1, 3.0, 3.1), Segment(3.4, 3.6, 3.7)])
        self.assertEqual([(m.start_s, m.end_s) for m in merged], [(1.0, 3.0), (3.4, 3.6)])
        self.assertAlmostEqual(merged[0].decided_s, 3.3)

    def test_score_cell_counts_clip_end_as_censored(self):
        items = [{"start_s": 1.0, "end_s": 2.0, "audio_s": 4.0}, {"start_s": 1.0, "end_s": 2.0, "audio_s": 4.0}]
        per_item = [[[1.0, 2.0, 2.1]], [[1.0, 4.0, 4.0]]]  # second never closes before the clip ends
        m = score_cell(items, per_item, hour_raw=[[0.0, 36.0, 36.0]])
        self.assertEqual((m["misses"], m["latency_censored_at_audio_end"]), (0, 1))
        self.assertIsNone(m["latency_p95_s"])
        self.assertAlmostEqual(m["noise_speech_fraction"], 0.01)


if __name__ == "__main__":
    unittest.main()
