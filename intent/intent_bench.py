"""Vietnamese intent accuracy after PhoWhisper-small ASR under pink noise (Speech-MASSIVE vi-VN validation).

Ported from intent_bench.py of an internal lab.
Changes: imports resolve against this repository's root (run_asr, noise, wer); machine-specific paths and
host names dropped; `env.machine` records the platform instead of a host label.

Pure helpers (sampling, paired bootstrap, verdict, text-free check) use the standard library only, so the unit
tests need no model or data. Heavy packages (pyarrow, sklearn, soundfile, torch, transformers) are imported
inside the functions that need them. Speech-MASSIVE is CC BY-NC-SA 4.0: the output JSON holds aggregate numbers only, never sentence text.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run_asr, noise, wer live at the repository root

SAMPLE_SEED = 20261211
PER_INTENT_CAP = 10  # at most 10 sentences per intent -> 600 sentences over MASSIVE's 60 intents
SAMPLE_TARGET = 600
BOOTSTRAP_RESAMPLES = 1000
CI_LOW_PCT, CI_HIGH_PCT = 2.5, 97.5
BASELINE_MIN_ACC = 0.80  # pre-registered: classifier must reach 80 % on gold transcripts
PASS_MIN_DROP = 0.05  # pre-registered: >= 5 points drop clean -> pink 5 dB with CI excluding 0
ROBUST_MAX_DROP = 0.02  # pre-registered: < 2 points drop with CI containing 0 -> "robust"
CLEAN, PINK10, PINK5 = "clean", "pink_10db", "pink_5db"
CELL_SNR_DB: dict[str, int | None] = {CLEAN: None, PINK10: 10, PINK5: 5}
TFIDF, XLMR = "tfidf", "xlmr"
CLASSIFIERS = (TFIDF, XLMR)
WEEK1_GOLD_ACC = 0.8379  # TF-IDF accuracy on gold text (results/intent/results_tfidf.json), the reference
STRONGER_MARGIN = 0.02  # pre-registered: a "stronger" classifier beats week 1 on gold text by >= 2 points
# Character 2-5 grams catch tone-marked syllable pieces; word 1-2 grams catch phrases.
CHAR_NGRAM, WORD_NGRAM = (2, 5), (1, 2)
LOGREG_C, LOGREG_MAX_ITER = 10.0, 2000


@dataclass(frozen=True)
class Item:
    item_id: str
    intent: str
    scenario: str


class Verdict:
    STOP_BASELINE = "stop_baseline_below_80pct"
    PASS = "pass_drop_ge_5pt_ci_excludes_0"
    ROBUST = "robust_drop_lt_2pt_ci_contains_0"
    INCONCLUSIVE = "inconclusive"


def stratified_sample(items: Sequence[Item], cap: int = PER_INTENT_CAP, seed: int = SAMPLE_SEED) -> list[Item]:
    """Up to `cap` items per intent, chosen by a seeded shuffle of id-sorted items; order-independent."""
    by_intent: dict[str, list[Item]] = defaultdict(list)
    for item in sorted(items, key=lambda it: it.item_id):
        by_intent[item.intent].append(item)
    rng = random.Random(seed)
    chosen: list[Item] = []
    for intent in sorted(by_intent):
        group = by_intent[intent]
        rng.shuffle(group)
        chosen.extend(group[:cap])
    return sorted(chosen, key=lambda it: it.item_id)


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    pos = (len(sorted_values) - 1) * pct / 100.0
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (pos - low)


def paired_bootstrap_diff(base: Sequence[bool], other: Sequence[bool], resamples: int = BOOTSTRAP_RESAMPLES,
                          seed: int = SAMPLE_SEED) -> tuple[float, float, float]:
    """(acc(base) - acc(other), CI low, CI high), resampling sentences jointly in both cells."""
    if len(base) != len(other) or not base:
        raise ValueError("paired cells need the same non-zero length")
    n = len(base)
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(base[i] - other[i] for i in idx) / n)
    diffs.sort()
    return (sum(base) - sum(other)) / n, _percentile(diffs, CI_LOW_PCT), _percentile(diffs, CI_HIGH_PCT)


SPEAKER_RESAMPLES = 2000  # only ~30 speaker clusters, so more resamples keep the percentiles stable


def paired_bootstrap_diff_by_speaker(base: Sequence[bool], other: Sequence[bool], speakers: Sequence[str],
                                     resamples: int = SPEAKER_RESAMPLES,
                                     seed: int = SAMPLE_SEED) -> tuple[float, float, float]:
    """(acc(base) - acc(other), CI low, CI high), resampling whole speakers with replacement.

    Sentences of one speaker share voice and recording, so their errors correlate; a sentence bootstrap is
    too narrow. Both cells use the same speaker draw (paired), and the same seed gives the same draws for
    every pair of cells.
    """
    if not (len(base) == len(other) == len(speakers)) or not base:
        raise ValueError("paired cells and speakers need the same non-zero length")
    sums: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # speaker -> [sum(base - other), n sentences]
    for b, o, spk in zip(base, other, speakers):
        sums[spk][0] += int(b) - int(o)
        sums[spk][1] += 1
    clusters = [sums[spk] for spk in sorted(sums)]
    k = len(clusters)
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        picks = [clusters[rng.randrange(k)] for _ in range(k)]
        diffs.append(sum(d for d, _ in picks) / sum(n for _, n in picks))
    diffs.sort()
    return ((sum(base) - sum(other)) / len(base), _percentile(diffs, CI_LOW_PCT),
            _percentile(diffs, CI_HIGH_PCT))



def verdict(baseline_acc: float, drop: float, ci_low: float, ci_high: float) -> str:
    if baseline_acc < BASELINE_MIN_ACC:
        return Verdict.STOP_BASELINE
    if drop >= PASS_MIN_DROP and ci_low > 0:
        return Verdict.PASS
    if drop < ROBUST_MAX_DROP and ci_low <= 0 <= ci_high:
        return Verdict.ROBUST
    return Verdict.INCONCLUSIVE


class Week2Verdict:
    NOT_STRONGER = "not_stronger_gold_below_week1_plus_2pt"
    HOLDS = "conclusion_holds_drop_ge_5pt_ci_excludes_0"
    WEAKENED = "weakened"
    CLASSIFIER_DEPENDENT = "classifier_dependent_drop_lt_2pt_or_ci_contains_0"


def week2_verdict(strong_gold_acc: float, drop: float, ci_low: float, ci_high: float) -> str:
    """Pre-registered week-2 rule: does the week-1 noise drop survive a stronger classifier?"""
    if strong_gold_acc < WEEK1_GOLD_ACC + STRONGER_MARGIN - 1e-9:
        return Week2Verdict.NOT_STRONGER
    if drop < ROBUST_MAX_DROP or ci_low <= 0 <= ci_high:
        return Week2Verdict.CLASSIFIER_DEPENDENT
    if drop >= PASS_MIN_DROP:
        return Week2Verdict.HOLDS
    return Week2Verdict.WEAKENED


def parse_classifiers(spec: str) -> list[str]:
    names = [n.strip() for n in spec.split(",") if n.strip()]
    unknown = sorted(set(names) - set(CLASSIFIERS))
    if not names or unknown:
        raise ValueError(f"classifiers must be a subset of {CLASSIFIERS}, got {spec!r}")
    return names


def save_transcripts(path: Path, ids_sha256: str, hyps: dict[str, list[str]]) -> None:
    """Local ASR cache (Speech-MASSIVE is CC BY-NC-SA); git-ignored under runs/, never publish it."""
    path.write_text(json.dumps({"ids_sha256": ids_sha256, "cells": hyps}, ensure_ascii=False), encoding="utf-8")


def load_transcripts(path: Path, ids_sha256: str) -> dict[str, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["ids_sha256"] != ids_sha256 or set(data["cells"]) != set(CELL_SNR_DB):
        raise ValueError("saved transcripts belong to another sample")
    return data["cells"]


def accuracy(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags)


def by_scenario(items: Sequence[Item], flags: Sequence[bool]) -> dict[str, float]:
    groups: dict[str, list[bool]] = defaultdict(list)
    for item, flag in zip(items, flags):
        groups[item.scenario].append(flag)
    return {name: round(accuracy(groups[name]), 4) for name in sorted(groups)}


def assert_text_free(result: dict, sentences: Iterable[str]) -> None:
    """Fail if any sentence (gold or ASR) leaks into the serialised result (licence guard)."""
    dumped = json.dumps(result, ensure_ascii=False)
    for sentence in sentences:
        if sentence and len(sentence) > 3 and sentence in dumped:
            raise ValueError("result JSON contains sentence text")


def text_hash(texts: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()


# ---------- pipeline (needs data and models) ----------

def _load_parquet(paths: Sequence[Path], columns: Sequence[str]) -> list[dict]:
    import pyarrow.parquet as pq
    rows: list[dict] = []
    for path in paths:
        rows.extend(pq.read_table(path, columns=list(columns)).to_pylist())
    return rows


def _massive_intent_names(path: Path) -> list[str]:
    import pyarrow.parquet as pq
    meta = json.loads(pq.read_schema(path).metadata[b"huggingface"])
    return meta["info"]["features"]["intent"]["names"]


def train_classifier(train_path: Path) -> Callable[[Sequence[str]], list[str]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.feature_extraction.text import TfidfVectorizer
    from wer import normalize_text

    names = _massive_intent_names(train_path)
    rows = _load_parquet([train_path], ["utt", "intent"])
    features = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=CHAR_NGRAM, sublinear_tf=True),
        TfidfVectorizer(analyzer="word", ngram_range=WORD_NGRAM, sublinear_tf=True))
    model = make_pipeline(features, LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER))
    model.fit([normalize_text(r["utt"]) for r in rows], [names[r["intent"]] for r in rows])
    return lambda texts: list(model.predict([normalize_text(t) for t in texts]))


def _decode_audio(raw: bytes) -> tuple[list[float], int]:
    import soundfile as sf
    data, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return data.mean(axis=1).tolist(), rate


def _noise_seed(item_id: str) -> int:
    return int(hashlib.sha256(f"{SAMPLE_SEED}:{item_id}:pink".encode()).hexdigest()[:12], 16)


TFIDF_INFO = {"kind": "tfidf_char_wb_2_5+word_1_2+logreg", "C": LOGREG_C,
              "train": "MASSIVE 1.1 vi-VN train (CC BY 4.0)"}


def _strong_info(model_dir: Path) -> dict:
    info_path = model_dir / "train_info.json"
    return json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {"kind": XLMR}


def _load_strong(model_dir: Path) -> Callable[[Sequence[str]], list[str]]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_strong import load_classifier
    return load_classifier(model_dir)


def _wer(gold_texts: Sequence[str], texts: Sequence[str]) -> float:
    from wer import normalize_text, word_edit_distance
    errors = sum(word_edit_distance(normalize_text(g).split(), normalize_text(h).split())
                 for g, h in zip(gold_texts, texts))
    return round(errors / sum(len(normalize_text(g).split()) for g in gold_texts), 4)


def _recognize_all(items: Sequence[Item], audio: dict[str, bytes], started: float) -> dict[str, list[str]]:
    import torch
    import noise
    import run_asr
    recognize = run_asr.create_recognizer("mps" if torch.backends.mps.is_available() else "cpu")
    hyps: dict[str, list[str]] = {cell: [] for cell in CELL_SNR_DB}
    for n, it in enumerate(items):
        clean, rate = _decode_audio(audio[it.item_id])
        if rate != run_asr.TARGET_SAMPLE_RATE:
            clean, rate = run_asr.resample_linear(clean, rate), run_asr.TARGET_SAMPLE_RATE
        pink = noise.pink_noise(len(clean), _noise_seed(it.item_id))
        for cell, snr in CELL_SNR_DB.items():
            signal = clean if snr is None else noise.mix_at_snr(clean, pink, snr)
            hyps[cell].append(recognize(signal, rate))
        if n % 50 == 0:
            print(f"{n}/{len(items)} {time.time() - started:.0f}s", flush=True)
    return hyps


def evaluate(items: Sequence[Item], truth: Sequence[str], classify: Callable[[Sequence[str]], list[str]],
             gold_texts: Sequence[str], hyps: dict[str, list[str]], wer: dict[str, float]) -> dict:
    """Accuracy per cell, paired drops vs clean, ASR cost and the week-1 verdict for one classifier."""
    gold_flags = [p == t for p, t in zip(classify(gold_texts), truth)]
    cells, flags = {}, {}
    for cell, texts in hyps.items():
        flags[cell] = [p == t for p, t in zip(classify(texts), truth)]
        cells[cell] = {"snr_db": CELL_SNR_DB[cell], "intent_accuracy": round(accuracy(flags[cell]), 4),
                       "wer": wer[cell], "by_scenario": by_scenario(items, flags[cell]),
                       "transcripts_sha256": text_hash(texts)}
    for cell in (PINK10, PINK5):
        drop, low, high = paired_bootstrap_diff(flags[CLEAN], flags[cell])
        cells[cell]["drop_vs_clean"] = {"points": round(drop, 4), "ci95": [round(low, 4), round(high, 4)]}
    cost, cost_low, cost_high = paired_bootstrap_diff(gold_flags, flags[CLEAN])
    baseline = accuracy(gold_flags)
    pink5 = cells[PINK5]["drop_vs_clean"]
    return {"baseline_gold_text": {"intent_accuracy": round(baseline, 4), "by_scenario": by_scenario(items, gold_flags)},
            "asr_cost_gold_minus_clean": {"points": round(cost, 4), "ci95": [round(cost_low, 4), round(cost_high, 4)]},
            "cells": cells, "verdict": verdict(baseline, pink5["points"], *pink5["ci95"])}


def run(data_dir: Path, out_path: Path, threads: int, limit: int | None, classifiers: Sequence[str] = (TFIDF,),
        transcripts: Path | None = None, xlmr_dir: Path | None = None) -> dict:
    import torch
    import run_asr
    classifiers = list(classifiers)

    started = time.time()
    torch.set_num_threads(threads)
    sm_paths = sorted(data_dir.glob("sm-val-*.parquet"))
    meta = _load_parquet(sm_paths, ["id", "intent_str", "scenario_str", "utt"])
    items = stratified_sample([Item(r["id"], r["intent_str"], r["scenario_str"]) for r in meta])
    if limit:
        items = items[:limit]
    gold = {r["id"]: r["utt"] for r in meta}
    wanted = {it.item_id for it in items}
    ids_sha256 = text_hash([it.item_id for it in items])
    gold_texts = [gold[it.item_id] for it in items]
    reused = bool(transcripts and transcripts.exists())
    if reused:
        hyps = load_transcripts(transcripts, ids_sha256)
    else:
        audio = {r["id"]: r["audio"]["bytes"] for r in _load_parquet(sm_paths, ["id", "audio"]) if r["id"] in wanted}
        hyps = _recognize_all(items, audio, started)
        if transcripts:
            save_transcripts(transcripts, ids_sha256, hyps)
    truth = [it.intent for it in items]
    wer = {cell: _wer(gold_texts, texts) for cell, texts in hyps.items()}
    evals = {}
    for name in classifiers:
        classify = (train_classifier(data_dir / "massive-train.parquet") if name == TFIDF
                    else _load_strong(xlmr_dir))
        evals[name] = evaluate(items, truth, classify, gold_texts, hyps, wer)
    common = {
        "question": "intent accuracy after PhoWhisper-small ASR under pink noise, Speech-MASSIVE vi-VN validation",
        "n_sentences": len(items), "n_intents": len({it.intent for it in items}),
        "sample": {"seed": SAMPLE_SEED, "per_intent_cap": PER_INTENT_CAP, "ids_sha256": ids_sha256},
        "asr": {"model": run_asr.MODEL_ID, "decode": run_asr.DECODE_OPTIONS, "threads": threads},
    }
    if classifiers == [TFIDF]:
        result = {**common, "classifier": TFIDF_INFO, **evals[TFIDF]}
    else:
        result = {**common, "classifiers": evals}
        if XLMR in evals:
            strong = evals[XLMR]
            pink5 = strong["cells"][PINK5]["drop_vs_clean"]
            strong["classifier"] = _strong_info(xlmr_dir)
            result["week2_verdict"] = week2_verdict(strong["baseline_gold_text"]["intent_accuracy"],
                                                    pink5["points"], *pink5["ci95"])
            result["week2_criteria"] = {"week1_gold_acc": WEEK1_GOLD_ACC, "stronger_margin": STRONGER_MARGIN,
                                        "holds_min_drop": PASS_MIN_DROP, "dependent_max_drop": ROBUST_MAX_DROP}
        if TFIDF in evals:
            evals[TFIDF]["classifier"] = TFIDF_INFO
    result["criteria"] = {"baseline_min": BASELINE_MIN_ACC, "pass_min_drop": PASS_MIN_DROP,
                          "robust_max_drop": ROBUST_MAX_DROP, "bootstrap_resamples": BOOTSTRAP_RESAMPLES}
    result["env"] = {"machine": platform.platform(terse=True), "packages": run_asr.package_versions(("transformers", "torch", "scikit-learn",
                                                                            "pyarrow", "soundfile")),
                     "commit": run_asr.git_commit(), "transcripts_reused": bool(transcripts and reused),
                     "elapsed_s": round(time.time() - started)}
    assert_text_free(result, gold_texts + [t for texts in hyps.values() for t in texts])
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="folder with sm-val-*.parquet, massive-train.parquet")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="smoke run on the first N sampled sentences")
    parser.add_argument("--classifiers", default=TFIDF, help=f"comma list from {CLASSIFIERS}; default = tfidf only")
    parser.add_argument("--transcripts", type=Path, default=None,
                        help="local ASR cache: reused if present, written otherwise (never commit it)")
    parser.add_argument("--xlmr-dir", type=Path, default=None, help="fine-tuned model folder from train_strong.py")
    args = parser.parse_args(argv)
    result = run(args.data, args.out, args.threads, args.limit, parse_classifiers(args.classifiers),
                 args.transcripts, args.xlmr_dir)
    print(json.dumps({k: result.get(k) for k in ("n_sentences", "verdict", "week2_verdict")}))


if __name__ == "__main__":
    main()
