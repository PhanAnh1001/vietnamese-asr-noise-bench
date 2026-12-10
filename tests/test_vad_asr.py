import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vad"))

from vad_asr import Span, cut, delta_verdict, parse_condition, vad_spans  # noqa: E402


class VadCutTest(unittest.TestCase):
    def test_spans_merge_short_gaps_and_clip_to_window(self):
        raw = [[0.2, 0.5, 0.8], [2.0, 2.9, 3.0], [3.1, 4.0, 4.3], [6.5, 7.0, 7.2]]
        self.assertEqual(vad_spans(raw, start_s=2.0, end_s=4.0, window_s=1.0), [Span(2.0, 4.0)])

    def test_cut_concatenates_spans_and_empty_gives_empty(self):
        audio = list(range(10))
        self.assertEqual(cut(audio, [Span(0.1, 0.3), Span(0.6, 0.7)], rate=10), [1, 2, 6])
        self.assertEqual(cut(audio, [], rate=10), [])

    def test_pad_clips_to_file_joins_overlaps_and_nowin_keeps_all(self):
        raw = [[0.1, 0.5, 0.6], [1.0, 1.5, 1.6], [8.0, 9.9, 9.9]]
        spans = vad_spans(raw, 1.0, 1.5, window_s=None, pad_s=0.3, duration_s=10.0)
        self.assertEqual([(round(s.start_s, 6), round(s.end_s, 6)) for s in spans], [(0.0, 1.8), (7.7, 10.0)])
        c = parse_condition("webrtc_mode2_nowin")
        self.assertEqual((c.vad, c.pad_ms, c.window), ("webrtc_mode2", 0, False))
        self.assertEqual(parse_condition("ten_vad_pad300").pad_ms, 300)
        self.assertRaises(ValueError, parse_condition, "unknown_vad")
        self.assertEqual([delta_verdict(d) for d in (0.0, 2.67, 3.5)], ["CLOSE_TO_LABEL", "BORDERLINE", "WORSE"])


if __name__ == "__main__":
    unittest.main()
