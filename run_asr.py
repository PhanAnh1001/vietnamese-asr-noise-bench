"""PhoWhisper-small WER on VIVOS test sentences across noise kinds and SNR levels.

Heavy packages (transformers, numpy) are imported only inside the functions that need them,
so `--help` and the unit tests run with the Python standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import wave
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import noise  # noqa: E402
from dataset import DEFAULT_SEED, DatasetError, Utterance, select_utterances  # noqa: E402
from wer import normalize_text, word_edit_distance  # noqa: E402

Recognizer = Callable[[Sequence[float], int], str]

SELECTION_VERSION = 1
MODEL_ID = "vinai/PhoWhisper-small"
# Hugging Face commit used for the published run; pinned so a model update cannot silently change results.
MODEL_REVISION = "a86b604c346caf7148c37512eafe783a16420adb"
# PhoWhisper ships forced_decoder_ids with the language slot empty, so the pipeline would detect the
# language per clip; noisy clips can be detected as another language. The robot always decodes Vietnamese.
DECODE_OPTIONS = {"language": "vi", "task": "transcribe"}
TARGET_SAMPLE_RATE = 16_000  # PhoWhisper (Whisper) expects 16 kHz input.
PCM_16_MAX = 32767
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = DEFAULT_SEED
CONFIDENCE_LOW_PCT, CONFIDENCE_HIGH_PCT = 2.5, 97.5  # 95% percentile interval
JIWER_CHECK_COUNT = 10
CLEAN_CELL = "clean"
PROMPTS_FILE = "prompts.txt"
WAVES_DIR = "waves"
TEST_SPLIT, TRAIN_SPLIT = "test", "train"
RESULT_FILE = "result.json"


@dataclass(frozen=True)
class Cell:
    name: str
    kind: noise.NoiseKind | None = None
    snr_db: int | None = None


CELLS: tuple[Cell, ...] = (Cell(CLEAN_CELL),) + tuple(
    Cell(f"{kind.value}_{snr}db", kind, snr) for kind in noise.NoiseKind for snr in noise.SNR_LEVELS_DB
)


# ---------- data loading ----------

def speaker_of(utterance_id: str) -> str:
    return utterance_id.split("_", 1)[0]


def read_prompts(vivos: Path, split: str) -> list[Utterance]:
    path = vivos / split / PROMPTS_FILE
    if not path.is_file():
        raise DatasetError(f"VIVOS prompts not found: {path}")
    utterances = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        utt_id, _, text = line.strip().partition(" ")
        utterances.append(Utterance(utt_id, speaker_of(utt_id), text.strip()))
    return utterances


def wav_path(vivos: Path, split: str, utterance_id: str) -> Path:
    return vivos / split / WAVES_DIR / speaker_of(utterance_id) / f"{utterance_id}.wav"


def read_wav(path: Path) -> tuple[list[float], int]:
    """Read a 16-bit mono PCM wav as floats in [-1, 1]."""
    if not path.is_file():
        raise DatasetError(f"audio file not found: {path}")
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise DatasetError(f"expected 16-bit mono wav: {path}")
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    count = len(raw) // 2
    ints = memoryview(raw).cast("h")[:count]
    return [x / PCM_16_MAX for x in ints], rate


def write_wav(path: Path, samples: Sequence[float], sample_rate: int) -> None:
    clipped = [max(-PCM_16_MAX, min(PCM_16_MAX, int(round(x * PCM_16_MAX)))) for x in samples]
    data = b"".join(v.to_bytes(2, "little", signed=True) for v in clipped)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(data)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resample_linear(samples: Sequence[float], source_rate: int, target_rate: int = TARGET_SAMPLE_RATE) -> list[float]:
    if source_rate == target_rate:
        return list(samples)
    length = int(len(samples) * target_rate / source_rate)
    step = source_rate / target_rate
    out = []
    last = len(samples) - 1
    for i in range(length):
        pos = i * step
        left = min(int(pos), last)
        right = min(left + 1, last)
        frac = pos - left
        out.append(samples[left] * (1.0 - frac) + samples[right] * frac)
    return out


# ---------- scoring ----------

@dataclass(frozen=True)
class Score:
    errors: int
    ref_words: int


def score(reference: str, hypothesis: str) -> Score:
    """Empty hypothesis -> every reference word is an error."""
    ref = normalize_text(reference).split()
    if not ref:
        raise ValueError("reference has no words after normalisation")
    return Score(word_edit_distance(ref, normalize_text(hypothesis).split()), len(ref))


def corpus_wer(scores: Sequence[Score]) -> float:
    return sum(s.errors for s in scores) / sum(s.ref_words for s in scores)


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    pos = (len(sorted_values) - 1) * pct / 100.0
    low, high = math.floor(pos), math.ceil(pos)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (pos - low)


def bootstrap_ci(scores: Sequence[Score], resamples: int = BOOTSTRAP_RESAMPLES,
                 seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """95% percentile interval of corpus WER, resampling sentences with replacement."""
    rng = random.Random(seed)
    n = len(scores)
    values = sorted(corpus_wer([scores[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    return _percentile(values, CONFIDENCE_LOW_PCT), _percentile(values, CONFIDENCE_HIGH_PCT)



# Speaker-level (cluster) bootstrap. Sentences of one speaker share voice and recording conditions, so their
# errors are correlated and resampling sentences gives too narrow an interval. Ported from speaker_ci.py of an
# internal lab; same algorithm and defaults.
SPEAKER_RESAMPLES = 2000  # more than the sentence bootstrap: few clusters (19 VIVOS test speakers) make noisier percentiles
SPEAKER_SEED = 20261211  # fixed so the published interval is reproducible
SPEAKER_CI_METHOD = "cluster bootstrap by speaker, percentile 95%"


def group_by_speaker(speakers: Sequence[str], scores: Sequence[Score]) -> dict[str, list[Score]]:
    """Pair sentence scores with the speaker of the sentence at the same position."""
    if len(speakers) != len(scores):
        raise DatasetError(f"{len(scores)} scores for {len(speakers)} sentences")
    grouped: dict[str, list[Score]] = {}
    for speaker, item in zip(speakers, scores):
        grouped.setdefault(speaker, []).append(item)
    return grouped


def bootstrap_ci_by_speaker(scores_by_speaker: Mapping[str, Sequence[Score]], resamples: int = SPEAKER_RESAMPLES,
                            seed: int = SPEAKER_SEED) -> tuple[float, float]:
    """Resample speakers with replacement; WER of one resample = total errors / total reference words."""
    if not scores_by_speaker:
        raise ValueError("no speakers")
    totals = [(sum(s.errors for s in v), sum(s.ref_words for s in v)) for _, v in sorted(scores_by_speaker.items())]
    rng = random.Random(seed)
    n = len(totals)
    values = []
    for _ in range(resamples):
        picks = [totals[rng.randrange(n)] for _ in range(n)]
        values.append(sum(e for e, _ in picks) / sum(w for _, w in picks))
    values.sort()
    return _percentile(values, CONFIDENCE_LOW_PCT), _percentile(values, CONFIDENCE_HIGH_PCT)

# ---------- noise ----------

def noise_seed(index: int, kind: noise.NoiseKind) -> int:
    """Stable per-(utterance index, kind) seed derived from DEFAULT_SEED."""
    digest = hashlib.sha256(f"{DEFAULT_SEED}:{index}:{kind.value}".encode()).hexdigest()
    return int(digest[:12], 16)


def make_noise(kind: noise.NoiseKind, length: int, seed: int, babble: Sequence[Sequence[float]]) -> list[float]:
    if kind is noise.NoiseKind.WHITE:
        return noise.white_noise(length, seed)
    if kind is noise.NoiseKind.PINK:
        return noise.pink_noise(length, seed)
    rng = random.Random(seed)  # rotate each babble source so utterances get different overlap
    rotated = []
    for src in babble:
        offset = rng.randrange(len(src))
        rotated.append(list(src[offset:]) + list(src[:offset]))
    return noise.babble_noise(rotated, length)


def cell_audio(cell: Cell, index: int, clean: Sequence[float], babble: Sequence[Sequence[float]]) -> list[float]:
    if cell.kind is None:
        return list(clean)
    noisy = make_noise(cell.kind, len(clean), noise_seed(index, cell.kind), babble)
    return noise.mix_at_snr(clean, noisy, cell.snr_db)


# ---------- metadata ----------

def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def package_versions(names: Sequence[str]) -> dict[str, str]:
    from importlib import metadata

    versions = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def base_result(run_id: str, backend: str, inputs_sha256: str) -> dict:
    return {
        "run_id": run_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "machine": platform.machine(),
        "backend": backend,
        "threads": os.cpu_count(),
        "packages": package_versions(("transformers", "torch", "numpy", "jiwer")),
        "seed": DEFAULT_SEED,
        "inputs_sha256": inputs_sha256,
        "metrics": {},
        "status": "ok",
        "errors": [],
    }


def write_result(out_dir: Path, result: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / RESULT_FILE
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


# ---------- model ----------

def create_recognizer(device: str) -> Recognizer:
    """Load PhoWhisper-small once; the returned callable takes 16 kHz samples."""
    import numpy as np
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model=MODEL_ID, revision=MODEL_REVISION, device=device)

    def recognize(samples: Sequence[float], sample_rate: int) -> str:
        if sample_rate != TARGET_SAMPLE_RATE:
            samples, sample_rate = resample_linear(samples, sample_rate), TARGET_SAMPLE_RATE
        array = np.asarray(samples, dtype=np.float32)
        return asr({"raw": array, "sampling_rate": sample_rate}, generate_kwargs=dict(DECODE_OPTIONS))["text"]

    return recognize


def jiwer_check(pairs: Sequence[tuple[str, str]]) -> dict:
    try:
        import jiwer
    except ImportError:
        return {"available": False}
    refs = [normalize_text(r) for r, _ in pairs]
    hyps = [normalize_text(h) for _, h in pairs]
    ours = corpus_wer([score(r, h) for r, h in pairs])
    theirs = float(jiwer.wer(refs, hyps))
    return {"available": True, "count": len(pairs), "ours": ours, "jiwer": theirs, "difference": ours - theirs}


# ---------- commands ----------

def cmd_select(vivos: Path, out: Path) -> dict:
    tests = read_prompts(vivos, TEST_SPLIT)
    chosen = select_utterances(tests)
    test_speakers = {u.speaker for u in tests}
    by_speaker: dict[str, Utterance] = {}
    for utt in sorted(read_prompts(vivos, TRAIN_SPLIT), key=lambda u: u.utterance_id):
        if utt.speaker in test_speakers:
            continue
        best = by_speaker.get(utt.speaker)
        if best is None or len(utt.transcript.split()) > len(best.transcript.split()):
            by_speaker[utt.speaker] = utt
    if len(by_speaker) < noise.BABBLE_SPEAKER_COUNT:
        raise DatasetError(f"need {noise.BABBLE_SPEAKER_COUNT} train speakers for babble, got {len(by_speaker)}")
    babble_speakers = random.Random(DEFAULT_SEED).sample(sorted(by_speaker), noise.BABBLE_SPEAKER_COUNT)
    selection = {
        "version": SELECTION_VERSION,
        "seed": DEFAULT_SEED,
        "items": [asdict(u) for u in chosen],
        "babble_sources": [{"utterance_id": by_speaker[s].utterance_id, "speaker": s} for s in sorted(babble_speakers)],
    }
    out.write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return selection


def _cell_metrics(scores: Sequence[Score]) -> dict:
    low, high = bootstrap_ci(scores)
    return {"wer": corpus_wer(scores), "ci95_low": low, "ci95_high": high,
            "errors": sum(s.errors for s in scores), "ref_words": sum(s.ref_words for s in scores)}


def select_cells(names: Sequence[str] | None) -> tuple[Cell, ...]:
    """Return the requested cells in canonical order; None means all cells."""
    if not names:
        return CELLS
    known = {c.name for c in CELLS}
    unknown = sorted(set(names) - known)
    if unknown:
        raise DatasetError(f"unknown cell(s) {unknown}; choose from {sorted(known)}")
    return tuple(c for c in CELLS if c.name in names)


def cmd_run(vivos: Path, selection_path: Path, out_dir: Path, recognizer: Recognizer,
            backend: str, limit: int | None = None, cell_names: Sequence[str] | None = None) -> dict:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    items = [Utterance(**item) for item in selection["items"]][:limit]
    babble = []
    for src in selection["babble_sources"]:
        samples, rate = read_wav(wav_path(vivos, TRAIN_SPLIT, src["utterance_id"]))
        babble.append(resample_linear(samples, rate))
    result = base_result(out_dir.name, backend, sha256_file(selection_path))
    cells: dict[str, dict] = {}
    run_cells = select_cells(cell_names)
    for cell in run_cells:
        cells[cell.name] = {"kind": cell.kind.value if cell.kind else None, "snr_db": cell.snr_db,
                            "scores": [], "utterances": [], "seconds": 0.0}
    for index, utt in enumerate(items):
        samples, rate = read_wav(wav_path(vivos, TEST_SPLIT, utt.utterance_id))
        clean = resample_linear(samples, rate)
        for cell in run_cells:
            audio = cell_audio(cell, index, clean, babble)
            start = time.perf_counter()
            hypothesis = recognizer(audio, TARGET_SAMPLE_RATE)
            entry = cells[cell.name]
            entry["seconds"] += time.perf_counter() - start
            entry["scores"].append(score(utt.transcript, hypothesis))
            entry["utterances"].append({"utterance_id": utt.utterance_id, "hypothesis": hypothesis})
    check_cell = cells.get(CLEAN_CELL) or next(iter(cells.values()))
    clean_pairs = [(u.transcript, e["hypothesis"]) for u, e in
                   zip(items[:JIWER_CHECK_COUNT], check_cell["utterances"])]
    result["metrics"] = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "decode_options": DECODE_OPTIONS,
        "utterance_count": len(items),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "cells": [{"cell": name, "kind": e["kind"], "snr_db": e["snr_db"], "asr_seconds": e["seconds"],
                   **_cell_metrics(e["scores"]), "utterances": e["utterances"]} for name, e in cells.items()],
        "jiwer_check": jiwer_check(clean_pairs),
    }
    write_result(out_dir, result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PhoWhisper-small WER on VIVOS under synthetic noise")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("select", help="pick the 100 test sentences and 4 babble sources by seed")
    p.add_argument("--vivos", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("run", help="run PhoWhisper-small on the noise cells")
    p.add_argument("--vivos", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--limit", type=int, help="only the first N selected sentences (smoke test)")
    p.add_argument("--cells", nargs="+", help=f"subset of cells, e.g. pink_10db; default all {len(CELLS)}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "select":
            cmd_select(args.vivos, args.out)
        else:
            cmd_run(args.vivos, args.selection, args.out, create_recognizer(args.device), args.device,
                    args.limit, args.cells)
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
