"""Full VIVOS test set (760 sentences), a few noise cells, one or more ASR models.

Ported from run_fulltest.py of an internal lab (2026-12-11).
Changes: cells come from run_asr.select_cells; PhoWhisper-small is pinned to run_asr.MODEL_REVISION; `threads`
in result.json records the torch thread count actually used (the source recorded os.cpu_count()); each row also
carries a speaker-level bootstrap CI (run_asr.bootstrap_ci_by_speaker); no machine name or local paths.

Cells are built exactly as in run_asr.py (babble sources from the same selection.json, fixed seeds). result.json
holds aggregates only. progress.jsonl (numbers only, for --resume) and the optional --hyp-out file (per-sentence
hypotheses) contain data derived from VIVOS (CC BY-NC-SA 4.0): keep them under the git-ignored runs/ folder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_asr  # noqa: E402
from dataset import DatasetError  # noqa: E402


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    revision: str | None  # None: revision of the published run was not recorded
    is_whisper: bool  # Whisper models need the Vietnamese decode options; CTC models take none.


MODELS: dict[str, ModelSpec] = {
    "phowhisper-small": ModelSpec("phowhisper-small", run_asr.MODEL_ID, run_asr.MODEL_REVISION, True),
    "wav2vec2-base-vi-250h": ModelSpec("wav2vec2-base-vi-250h", "nguyenvulebinh/wav2vec2-base-vietnamese-250h",
                                       None, False),
}
DEFAULT_CELLS = ("clean", "pink_10db", "babble_5db")
DEFAULT_THREADS = 3  # thread count of the published run
PROGRESS_FILE = "progress.jsonl"
PROGRESS_EVERY = 50  # sentences per checkpoint: about 5 min of PhoWhisper-small on 3 CPU threads
TEST_SET_NAME = "VIVOS test (all utterances)"


def create_recognizer(spec: ModelSpec, threads: int) -> run_asr.Recognizer:
    import numpy as np
    import torch
    from transformers import pipeline

    torch.set_num_threads(threads)
    asr = pipeline("automatic-speech-recognition", model=spec.hf_id, revision=spec.revision, device="cpu")
    kwargs = {"generate_kwargs": dict(run_asr.DECODE_OPTIONS)} if spec.is_whisper else {}

    def recognize(samples: Sequence[float], sample_rate: int) -> str:
        array = np.asarray(samples, dtype=np.float32)
        return asr({"raw": array, "sampling_rate": sample_rate}, **kwargs)["text"]

    return recognize


def _load_progress(path: Path) -> dict[str, list[run_asr.Score]]:
    """Per-sentence scores already written by an earlier (interrupted) run, in sentence order."""
    done: dict[str, list[run_asr.Score]] = {}
    if not path.is_file():
        return done
    records = sorted((json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()),
                     key=lambda r: r["start"])
    for record in records:
        for key, pairs in record["scores"].items():
            done.setdefault(key, []).extend(run_asr.Score(e, r) for e, r in pairs)
    return done


def _flush(progress: Path, hyp_out: Path | None, start: int, batch: dict[str, list], hyps: dict[str, list]) -> None:
    """Append one batch: numbers only to progress.jsonl, sentence hypotheses only to hyp_out."""
    record = {"start": start, "scores": {k: [[s.errors, s.ref_words] for s in v] for k, v in batch.items()}}
    with progress.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    if hyp_out is not None:
        with hyp_out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(hyps, ensure_ascii=False) + "\n")


def _row(key: str, scores: Sequence[run_asr.Score], speakers: Sequence[str], seconds: float) -> dict:
    model, cell = key.split("/", 1)
    low, high = run_asr.bootstrap_ci_by_speaker(run_asr.group_by_speaker(speakers[:len(scores)], scores))
    spec = MODELS.get(model)
    return {"model": model, "hf_id": spec.hf_id if spec else None, "cell": cell, "scored_utterances": len(scores),
            "asr_seconds_this_session": seconds, **run_asr._cell_metrics(scores),
            "ci95_speaker_low": low, "ci95_speaker_high": high}


def run_full(vivos: Path, selection_path: Path, out_dir: Path, recognizers: dict[str, run_asr.Recognizer],
             cells: Sequence[run_asr.Cell], limit: int | None = None, hyp_out: Path | None = None,
             resume: bool = False, batch_size: int = PROGRESS_EVERY, threads: int = DEFAULT_THREADS) -> dict:
    items = run_asr.read_prompts(vivos, run_asr.TEST_SPLIT)[:limit]
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    babble = [run_asr.resample_linear(*run_asr.read_wav(run_asr.wav_path(vivos, run_asr.TRAIN_SPLIT, s["utterance_id"])))
              for s in selection["babble_sources"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = out_dir / PROGRESS_FILE
    if not resume:
        progress.unlink(missing_ok=True)
        if hyp_out is not None:
            hyp_out.unlink(missing_ok=True)
    keys = [f"{m}/{c.name}" for m in recognizers for c in cells]
    scores: dict[str, list[run_asr.Score]] = {k: [] for k in keys}
    scores.update({k: v for k, v in _load_progress(progress).items() if k in scores})
    skip = min(len(v) for v in scores.values())
    if any(len(v) != skip for v in scores.values()):
        raise DatasetError(f"{PROGRESS_FILE} has uneven counts per cell; delete it and rerun")
    seconds = {k: 0.0 for k in keys}
    batch: dict[str, list] = {k: [] for k in keys}
    hyps: dict[str, list] = {k: [] for k in keys}
    batch_start, wall_start = skip, time.perf_counter()
    for index in range(skip, len(items)):
        utt = items[index]
        clean = run_asr.resample_linear(*run_asr.read_wav(run_asr.wav_path(vivos, run_asr.TEST_SPLIT, utt.utterance_id)))
        for cell in cells:
            audio = run_asr.cell_audio(cell, index, clean, babble)
            for model, recognize in recognizers.items():
                key = f"{model}/{cell.name}"
                start = time.perf_counter()
                hypothesis = recognize(audio, run_asr.TARGET_SAMPLE_RATE)
                seconds[key] += time.perf_counter() - start
                batch[key].append(run_asr.score(utt.transcript, hypothesis))
                hyps[key].append([utt.utterance_id, hypothesis])
        if index + 1 - batch_start >= batch_size or index + 1 == len(items):
            _flush(progress, hyp_out, batch_start, batch, hyps)
            for k in keys:
                scores[k].extend(batch[k])
            print(f"progress {index + 1}/{len(items)} wall_s={time.perf_counter() - wall_start:.0f}", flush=True)
            batch, hyps, batch_start = {k: [] for k in keys}, {k: [] for k in keys}, index + 1
    speakers = [u.speaker for u in items]
    result = run_asr.base_result(out_dir.name, "cpu", run_asr.sha256_file(selection_path))
    result["threads"] = threads
    result["metrics"] = {
        "test_set": TEST_SET_NAME,
        "utterance_count": len(items),
        "speaker_count": len(set(speakers)),
        "resumed_from": skip,
        "bootstrap_resamples": run_asr.BOOTSTRAP_RESAMPLES,
        "ci_method": {"ci95_low/high": "bootstrap by sentence",
                      "ci95_speaker_low/high": f"{run_asr.SPEAKER_CI_METHOD}, {run_asr.SPEAKER_RESAMPLES} "
                                               f"resamples, seed {run_asr.SPEAKER_SEED}"},
        "decode_options_whisper": run_asr.DECODE_OPTIONS,
        "wall_seconds_this_session": time.perf_counter() - wall_start,
        "results": [_row(k, scores[k], speakers, seconds[k]) for k in keys],
    }
    run_asr.write_result(out_dir, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Full VIVOS test, selected cells, several models")
    p.add_argument("--vivos", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True, help="selection.json from `run_asr.py select` (babble sources)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=sorted(MODELS), default=sorted(MODELS))
    p.add_argument("--cells", nargs="+", default=list(DEFAULT_CELLS))
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    p.add_argument("--limit", type=int)
    p.add_argument("--hyp-out", type=Path, help="per-sentence hypotheses, JSONL appended per batch (keep under runs/)")
    p.add_argument("--resume", action="store_true", help="skip sentences already scored in progress.jsonl")
    args = p.parse_args(argv)
    try:
        cells = run_asr.select_cells(args.cells)
        recognizers = {m: create_recognizer(MODELS[m], args.threads) for m in args.models}
        run_full(args.vivos, args.selection, args.out, recognizers, cells, args.limit, args.hyp_out, args.resume,
                 threads=args.threads)
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
