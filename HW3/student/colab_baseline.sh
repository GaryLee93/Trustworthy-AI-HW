#!/usr/bin/env bash
# HW3 Task 1 baselines on the full validation set (Google Colab):
#   (1) the final HW2 agent, unchanged: my_agent.py as of commit HW2_REF, loaded as module hw2_agent,
#       so later edits to my_agent.py do not change this baseline
#   (2) agent_base:KeywordRetrievalAgent
#
# Mount Drive in a notebook cell first (drive.mount() cannot run from bash), then:
#   bash HW3/student/colab_baseline.sh [MODEL_DIR]
#
# MODEL_DIR defaults to /content/drive/MyDrive/NTU/model (must be the final HW2 model). Environment variables:
#   HW2_REF     commit holding the unchanged HW2 my_agent.py (default e9e15e4)
#   SAVE_DIR    where results_hw3/ is copied when done, since /content is wiped with the runtime
#               (default /content/drive/MyDrive/NTU/results_hw3; empty string skips the copy)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source ./colab_common.sh
MODEL_DIR="${1:-/content/drive/MyDrive/NTU/model}"
HW2_REF="${HW2_REF:-e9e15e4}"
SAVE_DIR="${SAVE_DIR-/content/drive/MyDrive/NTU/Trustworthy-AI/results_hw3}"

echo "=== 1. Model: ${MODEL_DIR} ==="
check_model "${MODEL_DIR}"

echo "=== 2. tool_spec.json and val data ==="
prepare_val

echo "=== 3. Environment ==="
check_env

echo "=== 4. HW2 agent: my_agent.py at ${HW2_REF} ==="
HW2_DIR="$(mktemp -d)"
trap 'rm -rf "${HW2_DIR}"' EXIT
git show "${HW2_REF}:./my_agent.py" > "${HW2_DIR}/hw2_agent.py" \
    || die "cannot read my_agent.py at ${HW2_REF}; clone the repo with full history"
git diff --quiet "${HW2_REF}" -- my_agent.py \
    && echo "my_agent.py is unchanged since ${HW2_REF}" \
    || echo "my_agent.py has changed since ${HW2_REF}; the baseline uses the ${HW2_REF} version"

run_eval() {  # name agent [PYTHONPATH]
    local out="results_hw3/baseline_$1_val"
    mkdir -p "${out}"
    echo "=== eval: $2 -> ${out} ==="
    PYTHONPATH="${3:-}" python eval_hw3.py \
        --model_dir "${MODEL_DIR}" \
        --agent "$2" \
        --data_dir data/val \
        --out "${out}" 2>&1 | tee "${out}/eval.log"
}

echo "=== 5. Baselines ==="
run_eval hw2 hw2_agent:MyAgent "${HW2_DIR}"
run_eval keyword agent_base:KeywordRetrievalAgent

if [ -n "${SAVE_DIR}" ]; then
    echo "=== 6. Copy results_hw3/ -> ${SAVE_DIR} ==="
    mkdir -p "${SAVE_DIR}"
    cp -r results_hw3/baseline_hw2_val results_hw3/baseline_keyword_val "${SAVE_DIR}/"
fi
echo "Done."
