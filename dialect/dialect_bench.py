"""PhoWhisper-small WER on ViMD test by dialect region x pink-noise SNR.

Ported from dialect_bench.py of an internal lab.
Changes: imports resolve against this repository's root (run_asr, noise); machine-specific paths dropped.

Pure helpers (selection, aggregation, speaker bootstrap, verdict) use the standard library only, so the unit tests
need no model or data. Heavy packages (pyarrow, soundfile, numpy, torch, transformers) are imported only inside the
commands that need them. ViMD is CC BY-NC-ND 4.0: per-utterance data (selection, scores, hypotheses) stays in the
work directory; only `aggregate` output (region x cell totals) is published.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # run_asr, noise live at the repository root

import noise  # noqa: E402
from run_asr import (  # noqa: E402
    CONFIDENCE_HIGH_PCT, CONFIDENCE_LOW_PCT, DECODE_OPTIONS, MODEL_ID, TARGET_SAMPLE_RATE,
    Score, _percentile, corpus_wer, create_recognizer, resample_linear, score,
)

SEED = 0
PER_REGION = 150
MAX_PER_SPEAKER = 2  # at most 1-2 records per speaker; 1 is tried first
# Whisper sees a 30 s window; longer clips would need chunking, so they are excluded instead.
MAX_SECONDS = 30.0
BOOTSTRAP_RESAMPLES = 2000
PROGRESS_EVERY = 50
DETERMINISM_COUNT = 10
TORCH_THREADS = 3  # the published run used 3 CPU threads
REGIONS: tuple[str, ...] = ("North", "Central", "South")
BASE_REGION = "North"
# Pre-registered thresholds, WER percentage points.
CHECKPOINT_MIN_GAP_PT = 3.0
WIDEN_MIN_PT = 2.0
EQUAL_MAX_PT = 1.0
PAPER_PHOWHISPER_BASE_GAP_PT = 9.2  # ViMD paper Table 7, w/o fine-tuning: Central 24.15 - North 14.96


@dataclass(frozen=True)
class Cell:
    name: str
    snr_db: int | None


CLEAN = Cell("clean", None)
CELLS: tuple[Cell, ...] = (CLEAN, Cell("pink_10db", 10), Cell("pink_5db", 5))


class Verdict(str, Enum):
    WIDENS = "widens"
    EQUAL = "equal"
    UNCLEAR = "unclear"


@dataclass(frozen=True)
class Record:
    key: str
    region: str
    province: str
    speaker: str
    seconds: float


@dataclass(frozen=True)
class Row:
    """One scored (record, cell); `region`/`speaker` drive aggregation and clustering."""
    key: str
    region: str
    speaker: str
    cell: str
    errors: int
    ref_words: int


# ---------- selection ----------

def select_sample(records: Sequence[Record], per_region: int = PER_REGION, seed: int = SEED,
                  max_seconds: float = MAX_SECONDS) -> list[Record]:
    """Per region: shuffle, then round-robin across provinces, preferring unseen speakers."""
    rng = random.Random(seed)
    chosen: list[Record] = []
    for region in REGIONS:
        pool = sorted((r for r in records if r.region == region and r.seconds <= max_seconds),
                      key=lambda r: r.key)
        rng.shuffle(pool)
        picked: list[Record] = []
        for cap in range(1, MAX_PER_SPEAKER + 1):
            picked = _round_robin(pool, per_region, cap, picked)
            if len(picked) >= per_region:
                break
        if len(picked) < per_region:
            raise ValueError(f"{region}: only {len(picked)} records available, need {per_region}")
        chosen.extend(picked)
    return chosen


def _round_robin(pool: Sequence[Record], target: int, speaker_cap: int, start: list[Record]) -> list[Record]:
    """Take one record per province per round until `target`; skip taken keys and full speakers."""
    picked = list(start)
    taken = {r.key for r in picked}
    per_speaker: dict[str, int] = defaultdict(int)
    for r in picked:
        per_speaker[r.speaker] += 1
    by_province: dict[str, list[Record]] = defaultdict(list)
    for r in pool:
        by_province[r.province].append(r)
    queues = [list(by_province[p]) for p in sorted(by_province)]
    while len(picked) < target:
        progressed = False
        for queue in queues:
            while queue and (queue[0].key in taken or per_speaker[queue[0].speaker] >= speaker_cap):
                queue.pop(0)
            if not queue or len(picked) >= target:
                continue
            r = queue.pop(0)
            picked.append(r)
            taken.add(r.key)
            per_speaker[r.speaker] += 1
            progressed = True
        if not progressed:
            break
    return picked


# ---------- aggregation ----------

def region_wer(rows: Iterable[Row], region: str, cell: str) -> tuple[float, int, int]:
    errs = words = 0
    for r in rows:
        if r.region == region and r.cell == cell:
            errs += r.errors
            words += r.ref_words
    return 100.0 * errs / words, errs, words


def _cluster_totals(rows: Sequence[Row]) -> dict[str, dict[str, dict[str, tuple[int, int]]]]:
    """region -> speaker -> cell -> (errors, words)."""
    out: dict[str, dict[str, dict[str, list[int]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for r in rows:
        acc = out[r.region][r.speaker][r.cell]
        acc[0] += r.errors
        acc[1] += r.ref_words
    return {g: {s: {c: tuple(v) for c, v in cells.items()} for s, cells in spk.items()} for g, spk in out.items()}


def bootstrap(rows: Sequence[Row], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED) -> list[dict[str, dict[str, float]]]:
    """Resample speakers with replacement inside each region; same draw applies to all cells (paired)."""
    totals = _cluster_totals(rows)
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        draw: dict[str, dict[str, float]] = {}
        for region in REGIONS:
            speakers = sorted(totals[region])
            sample = [speakers[rng.randrange(len(speakers))] for _ in speakers]
            draw[region] = {}
            for cell in CELLS:
                e = sum(totals[region][s][cell.name][0] for s in sample)
                w = sum(totals[region][s][cell.name][1] for s in sample)
                draw[region][cell.name] = 100.0 * e / w
        draws.append(draw)
    return draws


def ci(values: Sequence[float]) -> list[float]:
    ordered = sorted(values)
    return [_percentile(ordered, CONFIDENCE_LOW_PCT), _percentile(ordered, CONFIDENCE_HIGH_PCT)]


def verdict(delta_pt: float, ci95: Sequence[float]) -> Verdict:
    """Pre-registered rule on (gap in noise) - (gap when clean)."""
    if delta_pt >= WIDEN_MIN_PT and not (ci95[0] <= 0.0 <= ci95[1]):
        return Verdict.WIDENS
    if abs(delta_pt) < EQUAL_MAX_PT:
        return Verdict.EQUAL
    return Verdict.UNCLEAR


def aggregate(rows: Sequence[Row], resamples: int = BOOTSTRAP_RESAMPLES) -> dict:
    draws = bootstrap(rows, resamples)
    table = {}
    for region in REGIONS:
        table[region] = {}
        for cell in CELLS:
            w, e, n = region_wer(rows, region, cell.name)
            table[region][cell.name] = {"wer_pct": w, "errors": e, "ref_words": n,
                                        "ci95_pct": ci([d[region][cell.name] for d in draws])}
    gaps = {}
    for region in REGIONS:
        if region == BASE_REGION:
            continue
        def gap(d: dict, c: str) -> float:
            return d[region][c] - d[BASE_REGION][c]
        point = {c.name: table[region][c.name]["wer_pct"] - table[BASE_REGION][c.name]["wer_pct"] for c in CELLS}
        entry = {}
        for cell in CELLS:
            item = {"gap_pt": point[cell.name], "gap_ci95_pt": ci([gap(d, cell.name) for d in draws])}
            if cell is not CLEAN:
                delta = point[cell.name] - point[CLEAN.name]
                dci = ci([gap(d, cell.name) - gap(d, CLEAN.name) for d in draws])
                item.update({"delta_vs_clean_pt": delta, "delta_ci95_pt": dci, "verdict": verdict(delta, dci).value})
            entry[cell.name] = item
        gaps[f"{region}-{BASE_REGION}"] = entry
    clean_gap = gaps[f"Central-{BASE_REGION}"][CLEAN.name]["gap_pt"]
    return {
        "model": MODEL_ID, "decode_options": DECODE_OPTIONS, "seed": SEED,
        "bootstrap": {"resamples": resamples, "unit": "speaker, within region, paired across cells"},
        "thresholds_pt": {"checkpoint_min_gap": CHECKPOINT_MIN_GAP_PT, "widen_min": WIDEN_MIN_PT, "equal_max": EQUAL_MAX_PT},
        "records_per_region": {g: len({r.key for r in rows if r.region == g}) for g in REGIONS},
        "speakers_per_region": {g: len({r.speaker for r in rows if r.region == g}) for g in REGIONS},
        "wer_table": table,
        "checkpoint": {"central_minus_north_clean_pt": clean_gap, "passed": clean_gap >= CHECKPOINT_MIN_GAP_PT,
                       "paper_phowhisper_base_pt": PAPER_PHOWHISPER_BASE_GAP_PT},
        "gaps": gaps,
    }


# ---------- commands that need data and models (heavy imports inside) ----------

def _parquets(data: Path) -> list[Path]:
    return sorted(data.glob("test-*.parquet"))


def _decode(audio_bytes: bytes) -> tuple[list[float], int]:
    import soundfile as sf

    samples, rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    return samples.mean(axis=1).tolist(), rate


def cmd_select(data: Path, out: Path, per_region: int) -> None:
    import pyarrow.parquet as pq
    import soundfile as sf

    records = []
    for path in _parquets(data):
        t = pq.read_table(path, columns=["region", "province_name", "speakerID", "filename", "audio"])
        for region, prov, spk, name, audio in zip(*(t.column(c).to_pylist() for c in t.column_names)):
            info = sf.info(io.BytesIO(audio["bytes"]))
            records.append(Record(f"{path.name}:{name}", region, prov, spk, info.frames / info.samplerate))
    chosen = select_sample(records, per_region)
    summary = {g: {"available": sum(r.region == g for r in records),
                   "over_30s": sum(r.region == g and r.seconds > MAX_SECONDS for r in records)} for g in REGIONS}
    out.write_text(json.dumps({"seed": SEED, "per_region": per_region, "pool": summary,
                               "total_records": len(records), "items": [asdict(r) for r in chosen]},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary))


def _load_items(data: Path, items: Sequence[Record]) -> dict[str, tuple[str, bytes]]:
    import pyarrow.parquet as pq

    wanted = defaultdict(set)
    for r in items:
        f, name = r.key.split(":", 1)
        wanted[f].add(name)
    out = {}
    for f, names in wanted.items():
        t = pq.read_table(data / f, columns=["filename", "text", "audio"])
        for name, text, audio in zip(*(t.column(c).to_pylist() for c in t.column_names)):
            if name in names:
                out[f"{f}:{name}"] = (text, audio["bytes"])
    return out


def interleave_regions(items: Sequence[Record]) -> list[Record]:
    """North, Central, South, North, ... so a run stopped early stays balanced across regions."""
    queues = [[r for r in items if r.region == g] for g in REGIONS]
    return [q[i] for i in range(max(map(len, queues), default=0)) for q in queues if i < len(q)]


def pink_seed(key: str) -> int:
    """Per-record seed; 10 dB and 5 dB share the same noise waveform, only the gain differs."""
    return int(hashlib.sha256(f"{SEED}:{key}:pink".encode()).hexdigest()[:12], 16)


def cell_audio(cell: Cell, key: str, clean: Sequence[float]) -> list[float]:
    if cell.snr_db is None:
        return list(clean)
    return noise.mix_at_snr(clean, noise.pink_noise(len(clean), pink_seed(key)), cell.snr_db)


def cmd_run(data: Path, selection: Path, scores_path: Path, limit: int | None, cells: Sequence[Cell]) -> None:
    import torch

    torch.set_num_threads(TORCH_THREADS)
    items = [Record(**r) for r in json.loads(selection.read_text(encoding="utf-8"))["items"]][:limit]
    done = set()
    if scores_path.exists():
        done = {(j["key"], j["cell"]) for j in map(json.loads, scores_path.read_text(encoding="utf-8").splitlines())}
    todo = interleave_regions([r for r in items if any((r.key, c.name) not in done for c in cells)])
    payload = _load_items(data, todo)
    recognize = create_recognizer("cpu")
    start = time.time()
    with scores_path.open("a", encoding="utf-8") as fh:
        for i, rec in enumerate(todo, 1):
            text, audio = payload[rec.key]
            samples, rate = _decode(audio)
            clean = resample_linear(samples, rate)
            for cell in cells:
                if (rec.key, cell.name) in done:
                    continue
                hyp = recognize(cell_audio(cell, rec.key, clean), TARGET_SAMPLE_RATE)
                s = score(text, hyp)
                fh.write(json.dumps({**asdict(Row(rec.key, rec.region, rec.speaker, cell.name, s.errors, s.ref_words)),
                                     "hyp_sha256": hashlib.sha256(hyp.encode()).hexdigest(), "hyp": hyp},
                                    ensure_ascii=False) + "\n")
            fh.flush()
            if i % PROGRESS_EVERY == 0 or i == len(todo):
                print(f"{time.strftime('%H:%M:%S')} {i}/{len(todo)} elapsed {time.time() - start:.0f}s", flush=True)


def read_rows(scores_path: Path) -> list[Row]:
    fields = Row.__dataclass_fields__
    return [Row(**{k: j[k] for k in fields}) for j in map(json.loads, scores_path.read_text(encoding="utf-8").splitlines())]


def cmd_aggregate(scores_path: Path, out: Path, extra: Path | None) -> None:
    result = aggregate(read_rows(scores_path))
    if extra and extra.exists():
        result["run"] = json.loads(extra.read_text(encoding="utf-8"))
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ViMD dialect x pink noise WER (PhoWhisper-small)")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select")
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--per-region", type=int, default=PER_REGION)
    s = sub.add_parser("run")
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--selection", type=Path, required=True)
    s.add_argument("--scores", type=Path, required=True)
    s.add_argument("--limit", type=int)
    s.add_argument("--clean-only", action="store_true")
    s = sub.add_parser("aggregate")
    s.add_argument("--scores", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--run-info", type=Path)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.command == "select":
        cmd_select(a.data, a.out, a.per_region)
    elif a.command == "run":
        cmd_run(a.data, a.selection, a.scores, a.limit, (CLEAN,) if a.clean_only else CELLS)
    else:
        cmd_aggregate(a.scores, a.out, a.run_info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
