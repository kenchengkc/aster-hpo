#!/usr/bin/env bash
# Run from the repository root with the benchmark environment activated.
set -euo pipefail

if [[ $# != 1 || -z ${1:-} || $1 == -* ]]; then
    echo "Usage: bash scripts/run_a100_study.sh NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi

for program in python tar sha256sum; do
    command -v "$program" >/dev/null || { echo "Missing $program" >&2; exit 1; }
done

parent=$(dirname -- "$1")
name=$(basename -- "$1")
out="$parent/$name"
for path in "$out" "$out.tar.gz" "$out.tar.gz.sha256"; do
    if [[ -e $path || -L $path ]]; then
        echo "Choose a new output path. Already exists: $path" >&2
        exit 1
    fi
done
mkdir -p -- "$parent"
mkdir -- "$out"
trap 'if (( $? != 0 )); then echo "Study failed. Partial results are in $out" >&2; fi' EXIT
export PYTHONUNBUFFERED=1

python - <<'PY' 2>&1 | tee "$out/preflight.log"
import json
import re

from benchmarks.hedging import native_training_identity
from benchmarks.hedging_cuda import device_info

native = native_training_identity()
device = device_info()
import cupy

count = cupy.cuda.runtime.getDeviceCount()
print(json.dumps({"native": native, "device": device, "visible_gpus": count}, indent=2))
if count != 1 or not re.search(r"\bA100\b", device["device_name"]):
    raise SystemExit("The study requires one visible A100. Check CUDA_VISIBLE_DEVICES.")
if "MIG" in device["device_name"].upper():
    raise SystemExit("The study requires a full A100. This device is a MIG partition.")
if device["cuda_runtime_version"] // 1000 != 13:
    raise SystemExit("Use the CUDA 13 development image and CuPy for CUDA 13.")
PY

python -m pytest -q tests/test_worker_pool.py tests/test_hedging.py \
    tests/test_hedging_cuda.py tests/test_cuda_fused.py tests/test_study.py \
    tests/test_persistent_workflow.py native/tests/test_training.py \
    tests/test_cpu_training_benchmark.py 2>&1 | tee "$out/validation.log"

python -m benchmarks.persistent_workflow run --include-native --smoke \
    --output "$out/smoke" 2>&1 | tee "$out/smoke.log"
python -m benchmarks.persistent_workflow run --include-native \
    --output "$out/study" 2>&1 | tee "$out/study.log"
python -m benchmarks.persistent_workflow report "$out/study" 2>&1 | tee "$out/report.log"

# Publish only a complete archive. The checksum uses the downloadable filename.
(
    cd -- "$parent"
    temporary=$(mktemp .aster-archive.XXXXXXXX)
    trap 'rm -f -- "$temporary" "$temporary.sha256"' EXIT
    tar -czf "$temporary" -- "./$name"
    ln -- "$temporary" "$name.tar.gz"
    sha256sum -- "$name.tar.gz" > "$temporary.sha256"
    ln -- "$temporary.sha256" "$name.tar.gz.sha256"
)
echo "Download $out.tar.gz and $out.tar.gz.sha256"
