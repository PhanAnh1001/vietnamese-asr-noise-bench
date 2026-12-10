#!/bin/sh
# Full dialect x noise run. Usage: sh dialect/run.sh <work-dir>, where <work-dir>/data holds the 14 ViMD test
# parquet files. Resumable: `run` skips (record, cell) already scored. Everything per-utterance stays in <work-dir>.
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK=${1:?usage: sh dialect/run.sh <work-dir>}
PER_REGION=${PER_REGION:-100}
PY=${PY:-python}
B="$REPO/dialect/dialect_bench.py"
cd "$WORK"
export OMP_NUM_THREADS=3
start=$(date +%s)
"$PY" "$B" select --data data --out selection.json --per-region "$PER_REGION"
"$PY" "$B" run --data data --selection selection.json --scores scores.jsonl
mid=$(date +%s)
# Determinism: rerun the first 10 records, clean cell only; hyp_sha256 must match scores.jsonl.
rm -f recheck.jsonl
"$PY" "$B" run --data data --selection selection.json --scores recheck.jsonl --limit 10 --clean-only
"$PY" - <<'PY'
import json
a = {(j["key"], j["cell"]): j["hyp_sha256"] for j in map(json.loads, open("scores.jsonl"))}
b = [(j["key"], j["cell"], j["hyp_sha256"]) for j in map(json.loads, open("recheck.jsonl"))]
same = sum(a[(k, c)] == h for k, c, h in b)
json.dump({"determinism_checked": len(b), "determinism_identical": same}, open("det.json", "w"))
PY
end=$(date +%s)
"$PY" - "$start" "$mid" "$end" <<'PY'
import json, sys
s, m, e = map(int, sys.argv[1:])
sel = json.load(open("selection.json"))
info = json.load(open("det.json"))
info.update({"main_run_seconds": m - s, "total_seconds": e - s, "records": len(sel["items"]),
             "clean_audio_hours": sum(r["seconds"] for r in sel["items"]) / 3600,
             "pool": sel["pool"], "pool_records": sel["total_records"], "max_seconds": 30.0,
             "threads": 3, "device": "cpu"})
json.dump(info, open("run_info.json", "w"), indent=1)
PY
"$PY" "$B" aggregate --scores scores.jsonl --run-info run_info.json --out results.json
echo FINISHED
