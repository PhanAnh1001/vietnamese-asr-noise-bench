import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_asr  # noqa: E402
import run_fulltest  # noqa: E402
from run_asr import Score  # noqa: E402
from test_run_asr import REFERENCE, _fake_vivos  # noqa: E402


class SpeakerBootstrapTest(unittest.TestCase):
    def test_speaker_ci_is_wider_than_sentence_ci_when_speakers_differ(self):
        # 4 speakers x 10 sentences: two speakers make no errors, two make 5 per 10 words.
        speakers = [f"S{i}" for i in range(4) for _ in range(10)]
        scores = [Score(0 if i < 20 else 5, 10) for i in range(40)]
        grouped = run_asr.group_by_speaker(speakers, scores)
        low, high = run_asr.bootstrap_ci_by_speaker(grouped, resamples=500, seed=1)
        s_low, s_high = run_asr.bootstrap_ci(scores, resamples=500, seed=1)
        self.assertTrue(low <= 0.25 <= high)
        self.assertGreater(high - low, s_high - s_low)
        self.assertEqual((low, high), run_asr.bootstrap_ci_by_speaker(grouped, 500, 1))

    def test_identical_speakers_give_point_interval(self):
        grouped = {"A": [Score(1, 10)], "B": [Score(2, 20)]}
        self.assertEqual(run_asr.bootstrap_ci_by_speaker(grouped, resamples=50), (0.1, 0.1))


class RunFulltestTest(unittest.TestCase):
    def test_full_test_result_has_aggregates_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_vivos(root)
            run_asr.cmd_select(root, root / "selection.json")
            cells = run_asr.select_cells(["clean", "babble_5db"])
            result = run_fulltest.run_full(root, root / "selection.json", root / "out",
                                           {"fake": lambda s, r: REFERENCE}, cells, limit=4,
                                           hyp_out=root / "hyp.json", batch_size=2, threads=3)
            rows = result["metrics"]["results"]
            self.assertEqual([(r["model"], r["cell"]) for r in rows], [("fake", "clean"), ("fake", "babble_5db")])
            self.assertEqual((rows[0]["wer"], rows[0]["ci95_speaker_high"], result["threads"]), (0.0, 0.0, 3))
            self.assertNotIn(REFERENCE, (root / "out" / "result.json").read_text(encoding="utf-8"))
            self.assertNotIn(REFERENCE, (root / "out" / "progress.jsonl").read_text(encoding="utf-8"))
            hyp_lines = (root / "hyp.json").read_text(encoding="utf-8").splitlines()
            self.assertEqual(sum(len(json.loads(x)["fake/clean"]) for x in hyp_lines), 4)

    def test_resume_skips_scored_sentences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_vivos(root)
            run_asr.cmd_select(root, root / "selection.json")
            cells = run_asr.select_cells(["clean"])
            args = (root, root / "selection.json", root / "out")
            run_fulltest.run_full(*args, {"m": lambda s, r: REFERENCE}, cells, limit=2, batch_size=2)
            calls = []
            result = run_fulltest.run_full(*args, {"m": lambda s, r: calls.append(1) or ""}, cells, limit=5,
                                           resume=True, batch_size=2)
            row = result["metrics"]["results"][0]
            self.assertEqual((len(calls), result["metrics"]["resumed_from"], row["scored_utterances"]), (3, 2, 5))
            self.assertAlmostEqual(row["wer"], 3 / 5)


if __name__ == "__main__":
    unittest.main()
