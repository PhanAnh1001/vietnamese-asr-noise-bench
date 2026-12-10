import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import noise  # noqa: E402
import run_asr  # noqa: E402
from dataset import DatasetError  # noqa: E402

RATE = 16000
SHORT_SAMPLES = 1600  # 0.1 s keeps the stdlib noise mixing fast
TEST_SPEAKERS = [f"VIVOSDEV{i:02d}" for i in range(1, 6)]
TRAIN_SPEAKERS = [f"VIVOSSPK{i:02d}" for i in range(1, 6)]
REFERENCE = "xin chao ban nho"  # ASCII on purpose; diacritics are covered in test_noise_wer


def _write_split(root: Path, split: str, speakers: list[str], per_speaker: int) -> None:
    lines = []
    for speaker in speakers:
        (root / split / "waves" / speaker).mkdir(parents=True)
        for k in range(per_speaker):
            utt = f"{speaker}_R{k:03d}"
            lines.append(f"{utt} {REFERENCE}")
            samples = [0.3 * x for x in noise.white_noise(SHORT_SAMPLES, k + len(lines))]
            run_asr.write_wav(root / split / "waves" / speaker / f"{utt}.wav", samples, RATE)
    (root / split / "prompts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fake_vivos(root: Path) -> None:
    _write_split(root, "test", TEST_SPEAKERS, 20)
    _write_split(root, "train", TRAIN_SPEAKERS, 1)


class RunAsrTest(unittest.TestCase):
    def test_bootstrap_ci_contains_point_estimate(self):
        scores = [run_asr.Score(e, 10) for e in (0, 1, 2, 5, 3, 0, 4, 1)]
        low, high = run_asr.bootstrap_ci(scores)
        self.assertLess(low, run_asr.corpus_wer(scores))
        self.assertGreater(high, run_asr.corpus_wer(scores))
        self.assertEqual((low, high), run_asr.bootstrap_ci(scores))

    def test_result_schema_has_ten_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_vivos(root)
            selection = root / "selection.json"
            run_asr.cmd_select(root, selection)
            data = json.loads(selection.read_text(encoding="utf-8"))
            self.assertEqual(len(data["items"]), 100)
            self.assertEqual(len(data["babble_sources"]), noise.BABBLE_SPEAKER_COUNT)
            result = run_asr.cmd_run(root, selection, root / "runs" / "fake", lambda s, r: REFERENCE,
                                     "cpu", limit=3)
            for key in ("run_id", "started_at", "git_commit", "machine", "backend", "threads",
                        "packages", "seed", "inputs_sha256", "metrics", "status", "errors"):
                self.assertIn(key, result)
            cells = result["metrics"]["cells"]
            self.assertEqual(len(cells), 10)
            self.assertEqual(cells[0]["wer"], 0.0)
            self.assertEqual(len(cells[0]["utterances"]), 3)
            self.assertTrue((root / "runs" / "fake" / "result.json").is_file())

    def test_empty_hypothesis_counts_all_words(self):
        scores = [run_asr.score(REFERENCE, ""), run_asr.score(REFERENCE, REFERENCE)]
        self.assertEqual(run_asr.corpus_wer(scores), 0.5)

    def test_unknown_cell_is_rejected(self):
        with self.assertRaisesRegex(DatasetError, "unknown cell"):
            run_asr.select_cells(["pink_99db"])
        self.assertEqual([c.name for c in run_asr.select_cells(["pink_10db"])], ["pink_10db"])


if __name__ == "__main__":
    unittest.main()
