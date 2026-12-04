#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")" && pwd)
inputs=${1:?Pass the pinned model and corpus input directory}
out=${2:?Pass a result directory}
runner=${GRANITE_PYTHON:-"$repo/.venv/bin/python"}
chunks=${GRANITE_EVAL_CHUNKS:-64}
repeats=${GRANITE_TIMING_REPEATS:-5}
mkdir -p -- "$out"
for mode in upstream ordered chunked atomic int8 w8a8; do
    echo "=== Granite MoE validation: $mode ==="
    "$runner" -u "$repo/granite_model_bench.py" --mode "$mode" --model "$inputs/model" \
        --corpus "$inputs/wikitext-2-raw-v1/test-00000-of-00001.parquet" --out "$out/$mode.json" \
        --eval-chunks "$chunks" --repeats "$repeats" \
        2>&1 | tee "$out/$mode.log"
done
