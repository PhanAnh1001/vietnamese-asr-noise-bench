"""Speaker-level 95 % CI for the intent-under-noise bench, re-scored on cached transcripts.

Ported from an internal lab. Re-classifies the cached ASR transcripts (no new ASR, no training), keeps
per-sentence correctness and speaker ids local (Speech-MASSIVE is CC BY-NC-SA; --flags-out belongs under the
git-ignored runs/), and writes aggregates only:
point estimates, sentence-level CI and speaker-cluster CI for the 5 dB drop and the ASR cost.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import intent_bench as ib  # noqa: E402

SPEAKER_COLUMN = "speaker_id"
CI_METHOD = "paired cluster bootstrap by speaker, percentile 95%"


def _interval(name: str, base: Sequence[bool], other: Sequence[bool], speakers: Sequence[str]) -> dict:
    point, s_low, s_high = ib.paired_bootstrap_diff(base, other)
    _, k_low, k_high = ib.paired_bootstrap_diff_by_speaker(base, other, speakers)
    return {"name": name, "points": round(point, 4), "ci95_sentence": [round(s_low, 4), round(s_high, 4)],
            "ci95_speaker": [round(k_low, 4), round(k_high, 4)]}


def score(flags: dict[str, list[bool]], speakers: Sequence[str]) -> dict:
    """flags: gold/clean/pink_10db/pink_5db correctness per sentence, same order as speakers."""
    drop5 = _interval("drop_clean_minus_pink5", flags[ib.CLEAN], flags[ib.PINK5], speakers)
    drop10 = _interval("drop_clean_minus_pink10", flags[ib.CLEAN], flags[ib.PINK10], speakers)
    cost = _interval("asr_cost_gold_minus_clean", flags["gold"], flags[ib.CLEAN], speakers)
    baseline = ib.accuracy(flags["gold"])
    return {"accuracy": {cell: round(ib.accuracy(f), 4) for cell, f in flags.items()},
            "intervals": [drop5, drop10, cost],
            "verdict_sentence_ci": ib.verdict(baseline, drop5["points"], *drop5["ci95_sentence"]),
            "verdict_speaker_ci": ib.verdict(baseline, drop5["points"], *drop5["ci95_speaker"])}


def run(data_dir: Path, transcripts: Path, xlmr_dir: Path, out_path: Path, flags_path: Path) -> dict:
    started = time.time()
    meta = ib._load_parquet(sorted(data_dir.glob("sm-val-*.parquet")),
                            ["id", "intent_str", "scenario_str", "utt", SPEAKER_COLUMN])
    items = ib.stratified_sample([ib.Item(r["id"], r["intent_str"], r["scenario_str"]) for r in meta])
    by_id = {r["id"]: r for r in meta}
    hyps = ib.load_transcripts(transcripts, ib.text_hash([it.item_id for it in items]))
    truth = [it.intent for it in items]
    speakers = [str(by_id[it.item_id][SPEAKER_COLUMN]) for it in items]
    texts = {"gold": [by_id[it.item_id]["utt"] for it in items], **hyps}
    classifiers = {ib.TFIDF: ib.train_classifier(data_dir / "massive-train.parquet"),
                   ib.XLMR: ib._load_strong(xlmr_dir)}
    flags = {name: {cell: [p == t for p, t in zip(classify(t_cell), truth)] for cell, t_cell in texts.items()}
             for name, classify in classifiers.items()}
    flags_path.write_text(json.dumps({"speakers": speakers, "flags": flags}), encoding="utf-8")  # local only, never published
    result = {"question": "speaker-level CI, intent accuracy after ASR under pink noise (Speech-MASSIVE vi-VN val)",
              "n_sentences": len(items), "n_speakers": len(set(speakers)),
              "sentences_per_speaker": sorted(speakers.count(s) for s in set(speakers)),
              "ci_method": CI_METHOD, "speaker_resamples": ib.SPEAKER_RESAMPLES,
              "sentence_resamples": ib.BOOTSTRAP_RESAMPLES, "seed": ib.SAMPLE_SEED,
              "transcripts": "cached transcripts (same as results_xlmr.json)", "xlmr_model": str(xlmr_dir.name),
              "classifiers": {name: score(f, speakers) for name, f in flags.items()},
              "elapsed_s": round(time.time() - started)}
    ib.assert_text_free(result, texts["gold"] + [t for cell in hyps.values() for t in cell])
    dumped = json.dumps(result)
    if any(f'"{it.item_id}"' in dumped for it in items):  # ids are numeric, so match them only as JSON strings
        raise ValueError("result JSON contains a sentence id")
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--transcripts", type=Path, required=True)
    p.add_argument("--xlmr-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--flags-out", type=Path, required=True, help="per-sentence flags; keep local, do not publish")
    a = p.parse_args(argv)
    r = run(a.data, a.transcripts, a.xlmr_dir, a.out, a.flags_out)
    print(json.dumps({"n_speakers": r["n_speakers"], "elapsed_s": r["elapsed_s"]}))


if __name__ == "__main__":
    main()
