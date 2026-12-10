import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import noise  # noqa: E402
from dataset import DatasetError, Utterance, select_utterances, verify_archive  # noqa: E402
from wer import normalize_text, wer  # noqa: E402

SNR_TOLERANCE_DB = 0.1
LENGTH = 16000


def _tone(seed: int) -> list[float]:
    return [0.5 * x for x in noise.white_noise(LENGTH, seed)]


class NoiseTest(unittest.TestCase):
    def test_mix_hits_target_snr_for_each_kind(self):
        clean = _tone(1)
        speakers = [_tone(10 + i) for i in range(noise.BABBLE_SPEAKER_COUNT)]
        sources = {
            noise.NoiseKind.WHITE: noise.white_noise(LENGTH, 2),
            noise.NoiseKind.PINK: noise.pink_noise(LENGTH, 3),
            noise.NoiseKind.BABBLE: noise.babble_noise(speakers, LENGTH),
        }
        for kind, source in sources.items():
            for snr in noise.SNR_LEVELS_DB:
                with self.subTest(kind=kind, snr=snr):
                    mixed = noise.mix_at_snr(clean, source, snr)
                    residual = [m - c for m, c in zip(mixed, clean)]
                    self.assertLessEqual(abs(noise.measure_snr_db(clean, residual) - snr), SNR_TOLERANCE_DB)


class WerTest(unittest.TestCase):
    def test_wer_matches_hand_computed_pairs(self):
        cases = [
            ("con mèo đi ngủ", "con mèo đi ngủ", 0.0),
            ("con mèo đi ngủ", "con mèo ngủ", 1 / 4),           # 1 deletion
            ("quay sang trái", "quay sang phải", 1 / 3),         # 1 substitution
            ("hát một bài", "hát một bài nữa đi", 2 / 3),        # 2 insertions
            ("tiến lên năm bước", "lên năm bước", 1 / 4),         # 1 deletion at start
        ]
        for ref, hyp, expected in cases:
            with self.subTest(ref=ref, hyp=hyp):
                self.assertAlmostEqual(wer(ref, hyp), expected)

    def test_normalize_keeps_tone_marks(self):
        decomposed = "Mà, má? MÃ!"  # NFD input with punctuation
        self.assertEqual(normalize_text(decomposed), "mà má mã")
        self.assertNotEqual(normalize_text("má"), normalize_text("ma"))

    def test_empty_hypothesis_counts_all_words(self):
        self.assertEqual(wer("con mèo đi ngủ", ""), 1.0)


class DatasetTest(unittest.TestCase):
    def test_selection_is_seeded_and_balanced(self):
        utts = [Utterance(f"S{s:02d}_{i:03d}", f"S{s:02d}", "câu") for s in range(20) for i in range(10)]
        first = select_utterances(utts, seed=7)
        self.assertEqual(first, select_utterances(list(reversed(utts)), seed=7))
        counts = {}
        for u in first:
            counts[u.speaker] = counts.get(u.speaker, 0) + 1
        self.assertEqual((len(first), set(counts.values())), (100, {5}))

    def test_missing_or_bad_hash_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vivos.tar.gz"
            with self.assertRaisesRegex(DatasetError, "not found"):
                verify_archive(path, "0" * 64)
            path.write_bytes(b"x")
            with self.assertRaisesRegex(DatasetError, "mismatch"):
                verify_archive(path, "0" * 64)


if __name__ == "__main__":
    unittest.main()
