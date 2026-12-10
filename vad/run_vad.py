"""Run four VADs on the noisy VIVOS inputs, save raw segments once, score them, plot the result.

Ported from week2.py of an internal lab.
Changes: VAD rules and constants come from vad_bench in this folder; the pass/fail gate is kept as
`criteria` (fixed before the published run); plot labels are in English.

  collect  (numpy, torch, VAD packages) -> <out>/segments.json.gz (per-sentence segments; contains no
           VIVOS audio or text but is per-utterance, so it is not published; regenerate it with this command)
  score    (standard library)           -> aggregate JSON, e.g. results/vad/vad_bench.json
  plot     (matplotlib)                 -> PNG
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vad_bench as vb  # noqa: E402  (also puts the repository root on sys.path)

# Criteria fixed before the published run, at pink noise 5 dB.
CRITERIA_CELL = "pink_5db"
MISS_MAX, MISS_WILSON_UB_MAX = 0.10, 0.15
LATENCY_P95_MAX_S = 0.8
NOISE_SPEECH_FRACTION_MAX = 0.05
TEN_HOP = 256  # 16 ms at 16 kHz, the TEN VAD default hop
TEN_THRESHOLD = 0.5  # package default
WEBRTC_MODES: tuple[int, ...] = (2, 3)
SEGMENTS_FILE = "segments.json.gz"
INF = float("inf")


def ten_vad() -> Callable:
    """TEN VAD frame flags turned into segments with the same 300 ms hangover as WebRTC."""
    from ten_vad import TenVad

    end_frames = round(vb.END_SILENCE_MS / 1000 * vb.SAMPLE_RATE / TEN_HOP)

    def run(audio, np) -> list[vb.Segment]:
        vad = TenVad(TEN_HOP, TEN_THRESHOLD)
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        flags = [bool(vad.process(pcm[i:i + TEN_HOP])[1]) for i in range(0, len(pcm) - TEN_HOP + 1, TEN_HOP)]
        return vb.segments_from_flags(flags, TEN_HOP / vb.SAMPLE_RATE, end_frames)

    return run


def _segs(segments: Sequence[vb.Segment]) -> list[list[float]]:
    return [[round(s.start_s, 4), round(s.end_s, 4), round(s.decided_s, 4)] for s in segments]


def collect(vivos: Path, out: Path, limit: int | None) -> None:
    import numpy as np

    t_start = time.time()
    items, cell_noise = vb.build_inputs(vivos, np, limit)
    vads = {"silero": vb.silero_vad(), **{f"webrtc_mode{m}": vb.webrtc_vad(m) for m in WEBRTC_MODES}}
    try:
        vads["ten_vad"] = ten_vad()
    except ImportError as exc:
        print(json.dumps({"ten_vad": f"skipped: {exc}"}), flush=True)
    cells = [vb.CLEAN] + list(cell_noise)
    data = {"items": [{"id": i["id"], "start_s": i["start_s"], "end_s": i["end_s"],
                       "audio_s": len(i["cells"][vb.CLEAN]) / vb.SAMPLE_RATE} for i in items],
            "segments": {}, "hour": {}, "speed": {}}
    for name, vad in vads.items():
        busy = audio_s = 0.0
        for cell in cells:
            per_item = []
            for item in items:
                audio = item["cells"][cell].astype("float32")
                t0 = time.perf_counter()
                per_item.append(_segs(vad(audio, np)))
                busy += time.perf_counter() - t0
                audio_s += len(audio) / vb.SAMPLE_RATE
            data["segments"].setdefault(name, {})[cell] = per_item
            if cell != vb.CLEAN:
                hour, _ = vb.noise_hour(cell_noise[cell], np)
                t0 = time.perf_counter()
                data["hour"].setdefault(name, {})[cell] = _segs(vad(hour, np))
                busy += time.perf_counter() - t0
                audio_s += vb.NOISE_ONLY_SECONDS
            print(json.dumps({"vad": name, "cell": cell, "busy_s": round(busy, 1)}), flush=True)
        data["speed"][name] = {"cpu_s_per_audio_s": busy / audio_s, "audio_s": audio_s}
    versions = vb.versions()
    if "ten_vad" in vads:
        versions["ten-vad"] = version("ten-vad")
    data["meta"] = {"date": time.strftime("%Y-%m-%d %H:%M %z"), "wall_s": time.time() - t_start,
                    "versions": versions, "seed": vb.SEED, "n_sentences": len(items), "torch_threads": 1,
                    "ten_vad": {"hop": TEN_HOP, "threshold": TEN_THRESHOLD, "end_silence_ms": vb.END_SILENCE_MS}}
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / SEGMENTS_FILE, "wt", encoding="utf-8") as handle:
        json.dump(data, handle)


def _to_segments(raw: Sequence[Sequence[float]]) -> list[vb.Segment]:
    return [vb.Segment(*x) for x in raw]


def score_cell(items: list[dict], per_item: list, hour_raw: list | None) -> dict:
    """Scoring v2. A sentence whose end is only decided at clip end counts as infinite latency."""
    misses, latencies, censored = 0, [], 0
    for item, raw in zip(items, per_item):
        merged = vb.merge_segments(_to_segments(raw))
        if vb.is_missed_v2(merged, item["start_s"], item["end_s"]):
            misses += 1
            continue
        seg = vb.end_segment_v2(merged, item["start_s"], item["end_s"])
        decided = min(seg.decided_s, item["audio_s"])  # nothing is decided after the clip ends
        if decided >= item["audio_s"] - vb.CENSOR_TOL_S:
            censored += 1
            latencies.append(INF)
            continue
        latencies.append(decided - item["end_s"])
    n = len(items)
    finite = [x for x in latencies if x != INF]
    m = {"n": n, "misses": misses, "miss_rate": misses / n, "miss_wilson_ub": vb.wilson_upper(misses, n),
         "latency_p50_s": _finite(_pct(latencies, 50)), "latency_p95_s": _finite(_pct(latencies, 95)),
         "latency_p95_uncensored_s": vb.percentile(finite, 95), "latency_censored_at_audio_end": censored}
    if hour_raw is not None:
        merged = vb.merge_segments(_to_segments(hour_raw))
        m["false_alarms_per_hour"] = vb.count_false_alarms(merged) * 3600 / vb.NOISE_ONLY_SECONDS
        m["noise_speech_fraction"] = sum(s.end_s - s.start_s for s in merged) / vb.NOISE_ONLY_SECONDS
    return m


def _pct(values: Sequence[float], pct: float) -> float | None:
    """vb.percentile, but a censored (inf) neighbour makes the result inf instead of nan."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100
    if ordered[int(-(-pos // 1))] == INF:
        return INF
    return vb.percentile(ordered, pct)


def _finite(x: float | None) -> float | None:
    """JSON has no infinity: a percentile that lands on a censored sentence is reported as None."""
    return None if x is None or x == INF else x


def criteria(cells: dict) -> dict:
    passing = [name for name, by_cell in cells.items() if _passes(by_cell[CRITERIA_CELL])]
    return {"cell": CRITERIA_CELL, "passing_vads": passing, "verdict": "PASS" if passing else "FAIL"}


def _passes(m: dict) -> bool:
    return (m["miss_rate"] <= MISS_MAX and m["miss_wilson_ub"] <= MISS_WILSON_UB_MAX
            and m["latency_p95_s"] is not None and m["latency_p95_s"] <= LATENCY_P95_MAX_S
            and m["noise_speech_fraction"] <= NOISE_SPEECH_FRACTION_MAX)


def score(segments_path: Path, out: Path) -> dict:
    with gzip.open(segments_path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    cells = {name: {cell: score_cell(data["items"], per_item, data["hour"].get(name, {}).get(cell))
                    for cell, per_item in by_cell.items()}
             for name, by_cell in data["segments"].items()}
    result = {"scoring": "v2", "merge_gap_s": vb.MERGE_GAP_S, "cells": cells, "gate": criteria(cells),
              "speed": data["speed"], "meta": data["meta"]}
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def plot(results_path: Path, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.loads(results_path.read_text())
    labels = {"silero": "Silero", "webrtc_mode2": "WebRTC 2", "webrtc_mode3": "WebRTC 3", "ten_vad": "TEN VAD"}
    x = ["clean"] + [f"{s} dB" for s in vb.SNR_LEVELS_DB]
    panels = [("miss_rate", "Missed sentences", 100, MISS_MAX * 100, "%"),
              ("latency_p95_s", "End-of-speech latency p95 (gap = cut at clip end)", 1000,
               LATENCY_P95_MAX_S * 1000, "ms"),
              ("noise_speech_fraction", "Share of noise-only hour flagged as speech", 100,
               NOISE_SPEECH_FRACTION_MAX * 100, "%")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for row, (kind, kname) in enumerate({"pink": "pink noise", "babble": "babble noise"}.items()):
        for col, (key, title, mul, limit, unit) in enumerate(panels):
            ax = axes[row][col]
            for vad, by_cell in res["cells"].items():
                ys = [by_cell[vb.CLEAN].get(key)] + [by_cell[f"{kind}_{s}db"][key] for s in vb.SNR_LEVELS_DB]
                ax.plot(x, [None if y is None else y * mul for y in ys], marker="o", label=labels.get(vad, vad))
            ax.axhline(limit, color="grey", linestyle="--", linewidth=1, label="criterion")
            ax.set_title(f"{title}\n{kname}", fontsize=10)
            ax.set_ylabel(unit)
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"VAD on Vietnamese VIVOS + synthetic noise ({res['meta']['n_sentences']} sentences)"
                 f" - criteria at {CRITERIA_CELL}: {res['gate']['verdict']}")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--vivos", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--limit", type=int)
    s = sub.add_parser("score")
    s.add_argument("--segments", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("plot")
    g.add_argument("--results", type=Path, required=True)
    g.add_argument("--png", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "collect":
        collect(a.vivos, a.out, a.limit)
    elif a.cmd == "score":
        print(json.dumps(score(a.segments, a.out)["gate"]))
    else:
        plot(a.results, a.png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
