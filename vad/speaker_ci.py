"""Speaker-level 95 % CI for the WER-after-VAD-cut stage (WER after VAD cut minus WER after label cut).

Ported from an internal lab. Reads the per-sentence file written by `vad_asr.py --per-sentence` (speaker and
errors/words only; keep it under the git-ignored runs/, VIVOS is CC BY-NC-SA) and writes aggregates only:
WER, delta, the sentence-bootstrap CI, the speaker-cluster CI and the fixed verdict for each condition.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vad_asr as va  # noqa: E402

CI_METHOD = "paired cluster bootstrap by speaker, percentile 95%"


def _excludes_zero(ci: Sequence[float]) -> bool:
    return ci[0] > 0 or ci[1] < 0


def condition_rows(data: dict) -> dict:
    speakers = data["speakers"]
    label = data["conditions"][va.LABEL]
    words = [w for _, w in label]
    label_err = [e for e, _ in label]
    base = sum(label_err) / sum(words)
    rows = {}
    for name, pairs in data["conditions"].items():
        if name == va.LABEL:
            continue
        err = [e for e, _ in pairs]
        if [w for _, w in pairs] != words:
            raise ValueError(f"reference words differ for {name}")
        lo_s, hi_s = va.paired_bootstrap(err, label_err, words)
        lo_k, hi_k = va.paired_bootstrap_by_speaker(err, label_err, words, speakers)
        delta = va.PP_PER_UNIT * (sum(err) / sum(words) - base)
        sent = [va.PP_PER_UNIT * lo_s, va.PP_PER_UNIT * hi_s]
        spk = [va.PP_PER_UNIT * lo_k, va.PP_PER_UNIT * hi_k]
        rows[name] = {"wer": sum(err) / sum(words), "errors": sum(err), "delta_pp": delta,
                      "verdict": va.delta_verdict(delta),
                      "ci95_sentence_pp": sent, "ci95_speaker_pp": spk,
                      "ci_excludes_zero_sentence": _excludes_zero(sent),
                      "ci_excludes_zero_speaker": _excludes_zero(spk)}
    return rows


def summarise(data: dict) -> dict:
    label = data["conditions"][va.LABEL]
    return {"cell": va.CELL, "n": len(label), "speakers": len(set(data["speakers"])),
            "label": {"errors": sum(e for e, _ in label), "ref_words": sum(w for _, w in label)},
            "conditions": condition_rows(data),
            "meta": {"ci_method": CI_METHOD,
                     "sentence_bootstrap": {"resamples": va.BOOTSTRAP_RESAMPLES, "seed": va.vb.SEED},
                     "speaker_bootstrap": {"resamples": va.SPEAKER_RESAMPLES, "seed": va.SPEAKER_SEED}}}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-sentence", type=Path, required=True, nargs="+",
                   help="one or more files from vad_asr.py --per-sentence (same 100 sentences)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    merged: dict = {}
    for path in a.per_sentence:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            part = json.load(handle)
        if merged and part["speakers"] != merged["speakers"]:
            raise SystemExit(f"{path} covers different sentences")
        merged.setdefault("speakers", part["speakers"])
        merged.setdefault("conditions", {}).update(part["conditions"])
    res = summarise(merged)
    a.out.write_text(json.dumps(res, indent=2) + "\n")  # aggregates only (VIVOS licence)
    print(json.dumps({k: v["ci95_speaker_pp"] for k, v in res["conditions"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
