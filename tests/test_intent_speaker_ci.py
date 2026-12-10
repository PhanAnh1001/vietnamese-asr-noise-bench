"""Speaker-cluster paired bootstrap of intent/intent_bench.py (stdlib only)."""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "intent"))

import intent_bench as ib  # noqa: E402


def _flags(seed: int, n: int, p: float) -> list[bool]:
    rng = random.Random(seed)
    return [rng.random() < p for _ in range(n)]


class TestSpeakerBootstrap(unittest.TestCase):
    def test_speaker_one_sentence_each_matches_sentence_ci(self):
        base, other = _flags(1, 400, 0.85), _flags(2, 400, 0.70)
        by_sentence = ib.paired_bootstrap_diff(base, other, resamples=2000)
        by_speaker = ib.paired_bootstrap_diff_by_speaker(base, other, [str(i) for i in range(400)])
        self.assertAlmostEqual(by_sentence[0], by_speaker[0])
        self.assertAlmostEqual(by_sentence[2] - by_sentence[1], by_speaker[2] - by_speaker[1], delta=0.01)

    def test_speaker_correlated_errors_widen_ci_and_seed_is_deterministic(self):
        # 20 speakers x 20 sentences; noise hurts half the speakers on every sentence, the rest not at all.
        speakers = [str(i // 20) for i in range(400)]
        base = [True] * 400
        other = [int(s) % 2 == 0 for s in speakers]
        sent = ib.paired_bootstrap_diff(base, other)
        spk = ib.paired_bootstrap_diff_by_speaker(base, other, speakers)
        self.assertGreater(spk[2] - spk[1], 2 * (sent[2] - sent[1]))
        self.assertEqual(spk, ib.paired_bootstrap_diff_by_speaker(base, other, speakers))


if __name__ == "__main__":
    unittest.main()
