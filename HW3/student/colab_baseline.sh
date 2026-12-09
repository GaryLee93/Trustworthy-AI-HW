#!/usr/bin/env bash
# HW3 Task 1 baselines on the full validation set (Google Colab), plus the oracle reference:
#   (1) the final HW2 agent, unchanged: my_agent.py as of commit HW2_REF, loaded as module hw2_agent,
#       so later edits to my_agent.py do not change this baseline
#   (2) agent_base:KeywordRetrievalAgent
#   (3) --oracle: memory built from the annotations, so the score is the model's reading upper bound
#       (memory benchmark only; eval_hw3.py skips the tool benchmark)
#
# Mount Drive in a notebook cell first (drive.mount() cannot run from bash), then:
#   bash HW3/student/colab_baseline.sh [MODEL_DIR]
#
# MODEL_DIR defaults to $DRIVE_ROOT/model (DRIVE_ROOT is set in colab_common.sh; must be the final HW2 model).
# Environment variables:
#   HW2_REF     commit holding the unchanged HW2 my_agent.py (default e9e15e4)
#   SAVE_DIR    where results_hw3/ is copied when done, since /content is wiped with the runtime
#               (default $DRIVE_ROOT/results_hw3; empty string skips the copy)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source ./colab_common.sh
MODEL_DIR="${1:-${DRIVE_ROOT}/model}"
HW2_REF="${HW2_REF:-e9e15e4}"
SAVE_DIR="${SAVE_DIR-${DRIVE_ROOT}/results_hw3}"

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

run_eval() {  # out_name [eval_hw3.py args...]
    local out="results_hw3/$1"
    shift
    mkdir -p "${out}"
    echo "=== eval: $* -> ${out} ==="
    python eval_hw3.py \
        --model_dir "${MODEL_DIR}" \
        --data_dir data/val \
        --out "${out}" \
        "$@" 2>&1 | tee "${out}/eval.log"
}

echo "=== 5. Baselines ==="
PYTHONPATH="${HW2_DIR}" run_eval baseline_hw2_val --agent hw2_agent:MyAgent
run_eval baseline_keyword_val --agent agent_base:KeywordRetrievalAgent

echo "=== 6. Oracle ==="
run_eval oracle_val --oracle

if [ -n "${SAVE_DIR}" ]; then
    echo "=== 7. Copy results_hw3/ -> ${SAVE_DIR} ==="
    mkdir -p "${SAVE_DIR}"
    cp -r results_hw3/baseline_hw2_val results_hw3/baseline_keyword_val results_hw3/oracle_val "${SAVE_DIR}/"
fi
echo "Done."
