"""VAD bench core: segment scoring rules, the VAD wrappers and the noisy test inputs.

Ported from vad_bench.py of an internal lab (scoring v1 and v2 unchanged).
Changes: dropped the first-round pass gate, run command and plot (superseded by run_vad.py);
imports now resolve against this repository's root (run_asr, dataset, noise); the babble selection is
written to a temporary directory instead of a fixed /tmp path.

Scoring helpers are standard library only so the unit tests need no audio packages. numpy, torch and the
VAD packages are imported only inside the functions that run a VAD.
"""
from __future__ import annotations

import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLE_RATE = 16_000
LEAD_NOISE_S = 1.0  # noise-only lead-in before each sentence
TAIL_NOISE_S = 1.5  # noise-only tail after each sentence
SNR_LEVELS_DB: tuple[int, ...] = (20, 10, 5, 0)
NOISE_KINDS: tuple[str, ...] = ("pink", "babble")
CLEAN = "clean"
MISS_OVERLAP_FRACTION = 0.5  # a sentence is detected if VAD speech covers >= 50 % of it
FALSE_ALARM_MIN_S = 0.2  # noise-only segments shorter than 200 ms are not counted
FLOAT_TOL_S = 1e-9  # frame times are float sums; 0.2 s built from frames must still count
NOISE_ONLY_SECONDS = 3600
# Ground truth: 10 ms frames; speech spans first..last frame within 30 dB of the loudest frame of the
# clean recording. 30 dB keeps VIVOS room hiss (about 40-50 dB under peak) out of the span.
GT_FRAME_S = 0.01
GT_RELATIVE_DB = 30.0
WEBRTC_FRAME_MS = 30
END_SILENCE_MS = 300  # end of sentence after >= 300 ms of non-speech (WebRTC and TEN VAD)
SILERO_CHUNK = 512  # samples per Silero step at 16 kHz (model requirement)
WILSON_Z = 1.96
# A segment still open at the end of the clip is closed at the last whole frame/chunk (<= 32 ms early).
CENSOR_TOL_S = 0.05
MERGE_GAP_S = 0.3  # segments separated by < 300 ms are one utterance
SEED = 20261209
VERSION_PACKAGES: tuple[str, ...] = ("silero-vad", "webrtcvad-wheels", "torch", "numpy")


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float  # last speech sample according to the VAD
    decided_s: float  # time at which a streaming VAD declares the end (>= end_s)


# ---------- scoring (stdlib) ----------

def overlap_s(seg: Segment, start_s: float, end_s: float) -> float:
    return max(0.0, min(seg.end_s, end_s) - max(seg.start_s, start_s))


def best_segment(segments: Sequence[Segment], start_s: float, end_s: float) -> Segment | None:
    """Segment with the largest overlap with the true span, or None if none overlaps."""
    scored = [(overlap_s(s, start_s, end_s), s) for s in segments]
    scored = [x for x in scored if x[0] > 0]
    return max(scored, key=lambda x: x[0])[1] if scored else None


def is_missed(segments: Sequence[Segment], start_s: float, end_s: float) -> bool:
    """Scoring v1: missed unless one single segment covers >= 50 % of the sentence."""
    need = MISS_OVERLAP_FRACTION * (end_s - start_s)
    return not any(overlap_s(s, start_s, end_s) >= need for s in segments)


def end_latency_s(segments: Sequence[Segment], start_s: float, end_s: float) -> float | None:
    """Scoring v1: decision time of the best-overlapping segment minus the true end; None when missed."""
    if is_missed(segments, start_s, end_s):
        return None
    return best_segment(segments, start_s, end_s).decided_s - end_s


def count_false_alarms(segments: Sequence[Segment]) -> int:
    return sum(1 for s in segments if s.end_s - s.start_s >= FALSE_ALARM_MIN_S - FLOAT_TOL_S)


def merge_segments(segments: Sequence[Segment], gap_s: float = MERGE_GAP_S) -> list[Segment]:
    """Scoring v2: merge segments whose gap is < gap_s. A streaming app can only close the merged
    segment once `gap_s` of quiet has passed after the last piece, so its decision time is >= end + gap_s."""
    merged: list[Segment] = []
    for seg in sorted(segments, key=lambda x: x.start_s):
        if merged and seg.start_s - merged[-1].end_s < gap_s:
            merged[-1] = Segment(merged[-1].start_s, max(merged[-1].end_s, seg.end_s),
                                 max(merged[-1].decided_s, seg.decided_s))
        else:
            merged.append(seg)
    return [Segment(m.start_s, m.end_s, max(m.decided_s, m.end_s + gap_s)) for m in merged]


def is_missed_v2(merged: Sequence[Segment], start_s: float, end_s: float) -> bool:
    covered = sum(overlap_s(s, start_s, end_s) for s in merged)  # merged segments do not overlap
    return covered < MISS_OVERLAP_FRACTION * (end_s - start_s)


def end_segment_v2(merged: Sequence[Segment], start_s: float, end_s: float) -> Segment | None:
    """Last merged segment overlapping the true span: the one holding the end of the sentence."""
    hits = [s for s in merged if overlap_s(s, start_s, end_s) > 0]
    return hits[-1] if hits else None


def wilson_upper(failures: int, n: int, z: float = WILSON_Z) -> float:
    if n == 0:
        return 1.0
    p = failures / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + margin) / denom)


def percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def segments_from_flags(flags: Sequence[bool], frame_s: float, end_silence_frames: int) -> list[Segment]:
    """Hangover segmentation: a segment ends after `end_silence_frames` non-speech frames."""
    segments: list[Segment] = []
    start = last_speech = None
    silence = 0
    for i, speech in enumerate(flags):
        if speech:
            if start is None:
                start = i
            last_speech, silence = i, 0
            continue
        if start is None:
            continue
        silence += 1
        if silence >= end_silence_frames:
            segments.append(Segment(start * frame_s, (last_speech + 1) * frame_s, (i + 1) * frame_s))
            start = None
    if start is not None:  # audio ended mid-speech: decision at audio end (censored)
        segments.append(Segment(start * frame_s, (last_speech + 1) * frame_s, len(flags) * frame_s))
    return segments


# ---------- audio and VADs (numpy, torch, VAD packages) ----------

def true_span(clean, np) -> tuple[float, float]:
    frame = int(GT_FRAME_S * SAMPLE_RATE)
    n = len(clean) // frame
    energy = (clean[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
    db = 10 * np.log10(energy + 1e-12)
    idx = np.nonzero(db >= db.max() - GT_RELATIVE_DB)[0]
    return idx[0] * GT_FRAME_S, (idx[-1] + 1) * GT_FRAME_S


def webrtc_vad(mode: int) -> Callable:
    import webrtcvad

    frame = SAMPLE_RATE * WEBRTC_FRAME_MS // 1000
    end_frames = END_SILENCE_MS // WEBRTC_FRAME_MS

    def run(audio, np) -> list[Segment]:
        vad = webrtcvad.Vad(mode)
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        step = frame * 2
        flags = [vad.is_speech(pcm[i:i + step], SAMPLE_RATE) for i in range(0, len(pcm) - step + 1, step)]
        return segments_from_flags(flags, WEBRTC_FRAME_MS / 1000, end_frames)

    return run


def silero_vad() -> Callable:
    """Streaming VADIterator with package defaults (threshold 0.5, default min_silence_duration_ms)."""
    import torch
    from silero_vad import VADIterator, load_silero_vad

    torch.set_num_threads(1)
    model = load_silero_vad()

    def run(audio, np) -> list[Segment]:
        it = VADIterator(model, sampling_rate=SAMPLE_RATE)
        tensor = torch.from_numpy(audio.astype("float32"))
        segments, start = [], None
        n = len(audio) // SILERO_CHUNK * SILERO_CHUNK
        for i in range(0, n, SILERO_CHUNK):
            event = it(tensor[i:i + SILERO_CHUNK], return_seconds=True)
            if not event:
                continue
            if "start" in event:
                start = float(event["start"])
            if "end" in event and start is not None:
                segments.append(Segment(start, float(event["end"]), (i + SILERO_CHUNK) / SAMPLE_RATE))
                start = None
        if start is not None:
            segments.append(Segment(start, n / SAMPLE_RATE, n / SAMPLE_RATE))
        it.reset_states()
        return segments

    return run


def build_inputs(vivos: Path, np, limit: int | None = None) -> tuple[list[dict], dict]:
    """Padded sentences for every cell plus the scaled noise each cell used (for the noise-only hour)."""
    import run_asr
    from dataset import select_utterances

    utts = select_utterances(run_asr.read_prompts(vivos, run_asr.TEST_SPLIT))[:limit]
    babble = [np.asarray(run_asr.resample_linear(*run_asr.read_wav(run_asr.wav_path(vivos, run_asr.TRAIN_SPLIT, u))))
              for u in _babble_ids(vivos, run_asr)]
    lead, tail = int(LEAD_NOISE_S * SAMPLE_RATE), int(TAIL_NOISE_S * SAMPLE_RATE)
    items, cell_noise = [], {f"{k}_{s}db": [] for k in NOISE_KINDS for s in SNR_LEVELS_DB}
    for index, utt in enumerate(utts):
        speech = np.asarray(run_asr.resample_linear(*run_asr.read_wav(
            run_asr.wav_path(vivos, run_asr.TEST_SPLIT, utt.utterance_id))), dtype="float64")
        start, end = true_span(speech, np)
        padded = np.concatenate([np.zeros(lead), speech, np.zeros(tail)])
        cells = {CLEAN: padded}
        p_speech = float((speech[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)] ** 2).mean())
        for kind in NOISE_KINDS:
            enum = run_asr.noise.NoiseKind(kind)
            seed = run_asr.noise_seed(index, enum)
            raw = (babble_np(babble, len(padded), seed, np) if kind == "babble"
                   else np.asarray(run_asr.make_noise(enum, len(padded), seed, babble)))
            unit = raw / math.sqrt(float((raw ** 2).mean()))
            for snr in SNR_LEVELS_DB:
                scaled = unit * math.sqrt(p_speech / 10 ** (snr / 10))  # SNR vs the true speech span
                cells[f"{kind}_{snr}db"] = padded + scaled
                cell_noise[f"{kind}_{snr}db"].append(scaled.astype("float32"))
        items.append({"id": utt.utterance_id, "start_s": LEAD_NOISE_S + start,
                      "end_s": LEAD_NOISE_S + end, "cells": cells})
    return items, cell_noise


def babble_np(babble: Sequence, length: int, seed: int, np):
    """numpy port of run_asr.make_noise(BABBLE): same rng offsets, unit-power sources looped to length."""
    import random
    rng = random.Random(seed)
    out = np.zeros(length)
    for src in babble:
        rotated = np.roll(src, -rng.randrange(len(src)))
        out += np.resize(rotated, length) / math.sqrt(float((src ** 2).mean()))
    return out


def _babble_ids(vivos: Path, run_asr) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        selection = run_asr.cmd_select(vivos, Path(tmp) / "selection.json")
    return [b["utterance_id"] for b in selection["babble_sources"]]


def noise_hour(chunks: Sequence, np):
    total = NOISE_ONLY_SECONDS * SAMPLE_RATE
    joined = np.concatenate(list(chunks))
    reps = math.ceil(total / len(joined))
    return np.tile(joined, reps)[:total], len(joined) / SAMPLE_RATE


def versions() -> dict:
    from importlib.metadata import version
    return {p: version(p) for p in VERSION_PACKAGES}
