"""Speaker-cluster paired bootstrap of vad/vad_asr.py and the summary of vad/speaker_ci.py (stdlib only)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vad"))

import speaker_ci  # noqa: E402
from vad_asr import paired_bootstrap, paired_bootstrap_by_speaker  # noqa: E402

N = 40
WORDS = [10] * N
ERR_B = [1] * N


class VadSpeakerBootstrapTest(unittest.TestCase):
    def test_one_sentence_per_speaker_close_to_sentence_ci(self):
        err_a = [3 if i % 4 == 0 else 1 for i in range(N)]
        sent = paired_bootstrap(err_a, ERR_B, WORDS)
        spk = paired_bootstrap_by_speaker(err_a, ERR_B, WORDS, [f"s{i}" for i in range(N)])
        for a, b in zip(sent, spk):
            self.assertAlmostEqual(a, b, delta=0.01)

    def test_correlated_speakers_widen_ci_and_seed_is_deterministic(self):
        speakers = [f"s{i // 10}" for i in range(N)]
        err_a = [3 if i < 10 else 1 for i in range(N)]  # all extra errors come from one speaker
        lo_s, hi_s = paired_bootstrap(err_a, ERR_B, WORDS)
        lo_k, hi_k = paired_bootstrap_by_speaker(err_a, ERR_B, WORDS, speakers)
        self.assertGreater(hi_k - lo_k, hi_s - lo_s)
        self.assertEqual((lo_k, hi_k), paired_bootstrap_by_speaker(err_a, ERR_B, WORDS, speakers))

    def test_summary_has_aggregates_only(self):
        data = {"speakers": [f"s{i // 4}" for i in range(N)],
                "conditions": {"label": [[1, 10]] * N, "silero": [[2, 10]] * N}}
        res = speaker_ci.summarise(data)
        row = res["conditions"]["silero"]
        self.assertEqual((res["speakers"], row["errors"]), (10, 2 * N))
        self.assertAlmostEqual(row["delta_pp"], 10.0)
        self.assertNotIn("s0", str(res))


if __name__ == "__main__":
    unittest.main()
