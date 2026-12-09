#!/usr/bin/env bash
# Evaluate an agent on the full validation set (Google Colab) and copy the result to Drive.
#
# Mount Drive in a notebook cell first (drive.mount() cannot run from bash), then:
#   bash HW3/student/colab_eval.sh NAME [MODEL_DIR]
#
# NAME names the run: output goes to results_hw3/NAME (summary.json, eval.log, commit.txt and the
# eval_hw3.py predictions) and is copied to SAVE_DIR/NAME. MODEL_DIR defaults to $DRIVE_ROOT/model
# (DRIVE_ROOT is set in colab_common.sh). Environment variables:
#   AGENT     agent to evaluate (default my_agent:MyAgent)
#   SAVE_DIR  where results_hw3/NAME is copied (default $DRIVE_ROOT/results_hw3; empty string skips the copy)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source ./colab_common.sh
[ "$#" -ge 1 ] || die "usage: bash colab_eval.sh NAME [MODEL_DIR]"
NAME="$1"
MODEL_DIR="${2:-${DRIVE_ROOT}/model}"
AGENT="${AGENT:-my_agent:MyAgent}"
SAVE_DIR="${SAVE_DIR-${DRIVE_ROOT}/results_hw3}"

echo "=== 1. Model: ${MODEL_DIR} ==="
check_model "${MODEL_DIR}"

echo "=== 2. tool_spec.json and val data ==="
prepare_val

echo "=== 3. Environment ==="
check_env

echo "=== 4. ${AGENT} ==="
run_eval "${NAME}" --agent "${AGENT}"
# Record which code produced the result; uncommitted edits are listed too.
{ git log -1 --format='%h %s'; git status --short -- . ':!results_hw3'; } | tee "results_hw3/${NAME}/commit.txt"

if [ -n "${SAVE_DIR}" ]; then
    echo "=== 5. Copy results_hw3/${NAME} -> ${SAVE_DIR}/ ==="
    mkdir -p "${SAVE_DIR}"
    cp -r "results_hw3/${NAME}" "${SAVE_DIR}/"
fi
echo "Done."
