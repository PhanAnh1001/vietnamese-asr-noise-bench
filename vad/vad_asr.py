"""WER after cutting the noisy audio by VAD segments, compared with cutting by the ground-truth label.

Ported from vad_asr.py of an internal lab.
Changes: imports resolve against this repository (run_asr, vad_bench); the two runs' named verdicts are
replaced by one generic rule (`delta_verdict`) using the same thresholds fixed before the run.

Audio for pink 5 dB is rebuilt exactly as `vad_bench.build_inputs` does (same selection, padding, noise
seed and SNR rule). VAD segments are not recomputed: they come from `run_vad.py collect`. PhoWhisper-small
and WER scoring are reused from run_asr. Cutting and the paired bootstrap are standard library only.
Conditions are named `label` or `<vad>[_pad<ms>][_nowin]`, e.g. `ten_vad_pad300`, `webrtc_mode2_nowin`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vad_bench as vb  # noqa: E402  (also puts the repository root on sys.path)

CELL = "pink_5db"
NOISE_KIND, SNR_DB = "pink", 5
WINDOW_S = 1.0  # VAD segments are kept only inside the true sentence span +- 1 s (caps extra noise)
LABEL = "label"
VADS: tuple[str, ...] = ("silero", "ten_vad", "webrtc_mode2", "webrtc_mode3")
DEFAULT_CONDITIONS: tuple[str, ...] = (LABEL, "silero", "ten_vad", "webrtc_mode2")
CLOSE_MAX_PP, FAR_MIN_PP = 1.0, 3.0  # WER(VAD) - WER(label), percentage points, fixed before the run
BOOTSTRAP_RESAMPLES = 1000
CI_LOW_PCT, CI_HIGH_PCT = 2.5, 97.5
START_MATCH_TOL_S = 1e-6  # rebuilt true span must equal the one stored with the segments
PAD_TAG, NOWIN_TAG = "_pad", "_nowin"
MS_PER_S = 1000
PP_PER_UNIT = 100


@dataclass(frozen=True)
class Span:
    start_s: float
    end_s: float


@dataclass(frozen=True)
class Condition:
    name: str
    vad: str
    pad_ms: int = 0
    window: bool = True


def pad_spans(spans: Sequence[Span], pad_s: float, duration_s: float) -> list[Span]:
    """Widen each span by pad_s on both ends, clip to [0, duration], join spans that now touch/overlap."""
    out: list[Span] = []
    for sp in sorted(spans, key=lambda x: x.start_s):
        cur = Span(max(0.0, sp.start_s - pad_s), min(duration_s, sp.end_s + pad_s))
        if out and cur.start_s <= out[-1].end_s:
            out[-1] = Span(out[-1].start_s, max(out[-1].end_s, cur.end_s))
        else:
            out.append(cur)
    return out


def vad_spans(raw: Sequence[Sequence[float]], start_s: float, end_s: float,
              window_s: float | None = WINDOW_S, pad_s: float = 0.0,
              duration_s: float = math.inf) -> list[Span]:
    """Merged VAD segments (< 300 ms gaps joined), optionally padded, then clipped to
    [start - w, end + w]; window_s=None keeps every segment of the whole noise-padded file."""
    merged = [Span(m.start_s, m.end_s) for m in vb.merge_segments([vb.Segment(*x) for x in raw])]
    if pad_s > 0:
        merged = pad_spans(merged, pad_s, duration_s)
    if window_s is None:
        return merged
    lo, hi = start_s - window_s, end_s + window_s
    return [Span(max(m.start_s, lo), min(m.end_s, hi)) for m in merged if min(m.end_s, hi) > max(m.start_s, lo)]


def parse_condition(name: str) -> Condition:
    if name == LABEL:
        return Condition(LABEL, LABEL)
    rest, window = (name[:-len(NOWIN_TAG)], False) if name.endswith(NOWIN_TAG) else (name, True)
    pad_ms = 0
    if PAD_TAG in rest:
        rest, ms = rest.rsplit(PAD_TAG, 1)
        pad_ms = int(ms)
    if rest not in VADS:
        raise ValueError(f"unknown VAD in condition {name!r}")
    return Condition(name, rest, pad_ms, window)


def cut(audio: Sequence[float], spans: Sequence[Span], rate: int = vb.SAMPLE_RATE) -> list[float]:
    """Concatenate the samples of each span in order; no spans gives empty audio."""
    out: list[float] = []
    for span in spans:
        out.extend(audio[int(round(span.start_s * rate)):int(round(span.end_s * rate))])
    return out


def paired_bootstrap(errors_a: Sequence[int], errors_b: Sequence[int], words: Sequence[int],
                     resamples: int = BOOTSTRAP_RESAMPLES, seed: int = vb.SEED) -> tuple[float, float]:
    """95 % percentile interval of corpus WER(a) - WER(b), resampling sentences (same draw for both)."""
    rng = random.Random(seed)
    n = len(words)
    diffs = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        w = sum(words[i] for i in idx)
        diffs.append((sum(errors_a[i] for i in idx) - sum(errors_b[i] for i in idx)) / w)
    diffs.sort()
    return vb.percentile(diffs, CI_LOW_PCT), vb.percentile(diffs, CI_HIGH_PCT)


SPEAKER_RESAMPLES = 2000  # only ~19 clusters, so more draws than the sentence bootstrap to steady the tails
SPEAKER_SEED = 20261211  # fixed so the published interval is reproducible


def paired_bootstrap_by_speaker(errors_a: Sequence[int], errors_b: Sequence[int], words: Sequence[int],
                                speakers: Sequence[str], resamples: int = SPEAKER_RESAMPLES,
                                seed: int = SPEAKER_SEED) -> tuple[float, float]:
    """95 % percentile interval of corpus WER(a) - WER(b), resampling whole speakers with replacement
    (same draw for both sides), because sentences of one speaker share voice and recording."""
    if not (len(errors_a) == len(errors_b) == len(words) == len(speakers)):
        raise ValueError("per-sentence lists differ in length")
    totals: dict[str, list[int]] = {}
    for spk, ea, eb, w in zip(speakers, errors_a, errors_b, words):
        t = totals.setdefault(spk, [0, 0, 0])
        t[0], t[1], t[2] = t[0] + ea, t[1] + eb, t[2] + w
    clusters = [totals[k] for k in sorted(totals)]
    rng = random.Random(seed)
    n = len(clusters)
    diffs = []
    for _ in range(resamples):
        picks = [clusters[rng.randrange(n)] for _ in range(n)]
        diffs.append((sum(p[0] for p in picks) - sum(p[1] for p in picks)) / sum(p[2] for p in picks))
    diffs.sort()
    return vb.percentile(diffs, CI_LOW_PCT), vb.percentile(diffs, CI_HIGH_PCT)


def delta_verdict(delta_pp: float) -> str:
    if delta_pp <= CLOSE_MAX_PP:
        return "CLOSE_TO_LABEL"
    return "WORSE" if delta_pp > FAR_MIN_PP else "BORDERLINE"


# ---------- full run (numpy, transformers) ----------

def pink_items(vivos: Path, np) -> list[dict]:
    """Pink 5 dB part of vad_bench.build_inputs (babble omitted): same audio, same true span."""
    import run_asr
    from dataset import select_utterances
    utts = select_utterances(run_asr.read_prompts(vivos, run_asr.TEST_SPLIT))
    lead, tail = int(vb.LEAD_NOISE_S * vb.SAMPLE_RATE), int(vb.TAIL_NOISE_S * vb.SAMPLE_RATE)
    items = []
    for index, utt in enumerate(utts):
        speech = np.asarray(run_asr.resample_linear(*run_asr.read_wav(
            run_asr.wav_path(vivos, run_asr.TEST_SPLIT, utt.utterance_id))), dtype="float64")
        start, end = vb.true_span(speech, np)
        padded = np.concatenate([np.zeros(lead), speech, np.zeros(tail)])
        p_speech = float((speech[int(start * vb.SAMPLE_RATE):int(end * vb.SAMPLE_RATE)] ** 2).mean())
        enum = run_asr.noise.NoiseKind(NOISE_KIND)
        raw = np.asarray(run_asr.make_noise(enum, len(padded), run_asr.noise_seed(index, enum), []))
        unit = raw / math.sqrt(float((raw ** 2).mean()))
        noisy = (padded + unit * math.sqrt(p_speech / 10 ** (SNR_DB / 10))).astype("float32")
        items.append({"id": utt.utterance_id, "speaker": utt.speaker, "ref": utt.transcript, "start_s": vb.LEAD_NOISE_S + start,
                      "end_s": vb.LEAD_NOISE_S + end, "audio": noisy})
    return items


def build_conditions(names: Sequence[str], seg: dict, items: list[dict]) -> dict[str, list[list[Span]]]:
    conditions = {LABEL: [[Span(i["start_s"], i["end_s"])] for i in items]}
    for c in map(parse_condition, names):
        if c.vad == LABEL:
            continue
        conditions[c.name] = [
            vad_spans(raw, i["start_s"], i["end_s"], WINDOW_S if c.window else None, c.pad_ms / MS_PER_S,
                      len(i["audio"]) / vb.SAMPLE_RATE)
            for raw, i in zip(seg["segments"][c.vad][CELL], items)]
    return conditions


def write_per_sentence(path: Path, items: list, scores: dict) -> None:
    """Speaker and (errors, words) per sentence for the speaker bootstrap; no text or sentence ID. Keep the
    file under the git-ignored runs/ (VIVOS is CC BY-NC-SA; speaker IDs are not published)."""
    data = {"speakers": [i["speaker"] for i in items],
            "conditions": {name: [[s.errors, s.ref_words] for s in sc] for name, sc in scores.items()}}
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(data, handle)


def run(vivos: Path, segments_path: Path, out: Path, threads: int, names: Sequence[str],
        per_sentence: Path | None = None) -> dict:
    import numpy as np
    import torch
    import run_asr
    torch.set_num_threads(threads)
    t_start = time.time()
    with gzip.open(segments_path, "rt", encoding="utf-8") as handle:
        seg = json.load(handle)
    items = pink_items(vivos, np)
    for item, stored in zip(items, seg["items"], strict=True):
        if item["id"] != stored["id"] or abs(item["start_s"] - stored["start_s"]) > START_MATCH_TOL_S:
            raise SystemExit(f"rebuilt input differs from the stored segments at {item['id']}")
    recognize = run_asr.create_recognizer("cpu")
    conditions = build_conditions(names, seg, items)
    scores: dict[str, list] = {name: [] for name in conditions}
    busy = {name: 0.0 for name in conditions}
    for k, item in enumerate(items):  # interleave conditions per sentence so machine load hits all alike
        for name, spans in conditions.items():
            audio = cut(item["audio"].tolist(), spans[k])
            t0 = time.perf_counter()
            hyp = recognize(audio, vb.SAMPLE_RATE) if audio else ""
            busy[name] += time.perf_counter() - t0
            scores[name].append(run_asr.score(item["ref"], hyp))
        print(json.dumps({"done": k + 1}), flush=True)
    if per_sentence is not None:
        write_per_sentence(per_sentence, items, scores)
    res = summarise(scores, conditions, busy, threads)
    res["meta"].update(date=time.strftime("%Y-%m-%d %H:%M %z"), wall_s=time.time() - t_start,
                       segments_meta_date=seg["meta"]["date"])
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")  # aggregates only (VIVOS licence)
    return res


def summarise(scores: dict, conditions: dict, busy: dict, threads: int) -> dict:
    import run_asr
    words = [s.ref_words for s in scores[LABEL]]
    label_err = [s.errors for s in scores[LABEL]]
    res: dict = {"cell": CELL, "n": len(words), "conditions": {}}
    for name, sc in scores.items():
        m = {"wer": run_asr.corpus_wer(sc), "errors": sum(s.errors for s in sc), "ref_words": sum(words),
             "empty_cuts": sum(1 for spans in conditions[name] if not spans),
             "audio_s": sum(sum(sp.end_s - sp.start_s for sp in spans) for spans in conditions[name]),
             "asr_s": busy[name]}
        if name != LABEL:
            lo, hi = paired_bootstrap([s.errors for s in sc], label_err, words)
            delta = PP_PER_UNIT * (m["wer"] - res["conditions"][LABEL]["wer"])
            m.update(delta_pp=delta, delta_ci95_pp=[PP_PER_UNIT * lo, PP_PER_UNIT * hi],
                     verdict=delta_verdict(delta))
        res["conditions"][name] = m
    res["meta"] = {"torch_threads": threads, "model": run_asr.MODEL_ID, "decode": run_asr.DECODE_OPTIONS,
                   "versions": {p: version(p) for p in ("transformers", "torch", "numpy")},
                   "window_s": WINDOW_S, "merge_gap_s": vb.MERGE_GAP_S, "bootstrap": BOOTSTRAP_RESAMPLES,
                   "seed": vb.SEED}
    return res


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vivos", type=Path, required=True)
    p.add_argument("--segments", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS),
                   help="label and/or <vad>[_pad<ms>][_nowin]")
    p.add_argument("--per-sentence", type=Path,
                   help="gz JSON of speaker and errors/words per sentence for vad/speaker_ci.py (keep under runs/)")
    a = p.parse_args(argv)
    for name in a.conditions:
        parse_condition(name)  # fail before the slow model load
    res = run(a.vivos, a.segments, a.out, a.threads, a.conditions, a.per_sentence)
    print(json.dumps({k: v.get("delta_pp") for k, v in res["conditions"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
