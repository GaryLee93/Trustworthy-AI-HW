#!/usr/bin/env bash
# HW3 smoke test on Google Colab: a short eval_hw3.py run (5 personas, 50 tool cases).
#
# Run it from a notebook cell through colab_smoke.py, which mounts Drive when needed:
#   %run HW3/student/colab_smoke.py [MODEL_DIR]
# Calling this script directly (!bash HW3/student/colab_smoke.sh) needs Drive already mounted:
# drive.mount() talks to the notebook kernel, so a bash subprocess cannot mount it.
#
# MODEL_DIR defaults to $DRIVE_ROOT/model (DRIVE_ROOT is set in colab_common.sh). Environment variables:
#   AGENT       agent to test (default my_agent:MyAgent)
#   LIMIT       personas in the memory eval (default 5)
#   LIMIT_TOOL  tool cases (default 50)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source ./colab_common.sh
MODEL_DIR="${1:-${DRIVE_ROOT}/model}"
AGENT="${AGENT:-my_agent:MyAgent}"
LIMIT="${LIMIT:-5}"
LIMIT_TOOL="${LIMIT_TOOL:-50}"
OUT_DIR="results_hw3/smoke_${AGENT//:/_}"

echo "=== 1. Model: ${MODEL_DIR} ==="
check_model "${MODEL_DIR}"

echo "=== 2. tool_spec.json and val data ==="
prepare_val

echo "=== 3. Environment ==="
check_env

echo "=== 4. eval_hw3.py: agent=${AGENT} limit=${LIMIT} limit_tool=${LIMIT_TOOL} ==="
python eval_hw3.py \
    --model_dir "${MODEL_DIR}" \
    --agent "${AGENT}" \
    --data_dir data/val \
    --limit "${LIMIT}" \
    --limit_tool "${LIMIT_TOOL}" \
    --out "${OUT_DIR}"

echo "=== 5. Output: ${OUT_DIR} ==="
ls -l "${OUT_DIR}"
cat "${OUT_DIR}/summary.json"
