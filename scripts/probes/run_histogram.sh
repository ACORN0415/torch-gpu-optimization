#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
results_dir=${1:-"$source_dir"}
mkdir -p -- "$results_dir"
cd -- "$results_dir"
python="$source_dir/.venv/bin/python"
export PYTHONPATH="$source_dir/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv > gpu-targets.csv
"$python" -m torch_gpu_optimization.probes.histogram_probe >histogram.log 2>&1
for mode in triton histc bincount; do
    "$python" -m torch_gpu_optimization.probes.graph_probe "$mode" >"graph-$mode.log" 2>&1
done
"$python" -m pip freeze >requirements-resolved.txt
