#!/usr/bin/env bash
# Fine-tune a model with SFT, then evaluate it on the full validation set (Google Colab).
#
# Mount Drive in a notebook cell first (drive.mount() cannot run from bash), then:
#   bash HW3/student/colab_train.sh NAME [BASE_MODEL_DIR]
# Experiment 2 (reading SFT on the HW2 E3 model):
#   bash HW3/student/colab_train.sh exp2_reading
# Experiment 3 (tool + reading SFT on the Experiment 2 model; reading data keeps reading accuracy):
#   DATA=sft_data/sft_mix.jsonl bash HW3/student/colab_train.sh exp3_tool \
#       /content/drive/MyDrive/NTU/Trustworthy-AI/models/exp2_reading
# Ablation "model only" (same as Experiment 3, but trained on raw prompts and evaluated with ModelOnlyAgent):
#   AGENT=my_agent:ModelOnlyAgent DATA=sft_data/sft_mix_raw.jsonl bash HW3/student/colab_train.sh model_only \
#       /content/drive/MyDrive/NTU/Trustworthy-AI/models/exp2_reading
#
# 1. data/train and data/val are regenerated if missing and MD5-checked.
# 2. build_sft_data.py turns data/train into sft_data/ (prompts come from MyAgent, as in eval_hw3.py).
# 3. train_sft.py fine-tunes BASE_MODEL_DIR (default $DRIVE_ROOT/model, the HW2 E3 model) on DATA
#    and writes the model to /content/models/NAME (bfloat16 autocast on Ampere or newer, float16 otherwise).
# 4. eval_hw3.py on data/val -> results_hw3/NAME, with env.log (versions, GPU), train.log, sft_data.md5, commit.txt.
# 5. The model is copied to MODEL_SAVE/NAME and results_hw3/NAME to SAVE_DIR/NAME.
# Environment variables:
#   AGENT       agent to evaluate (default my_agent:MyAgent)
#   DATA        SFT files to train on, space-separated (default sft_data/sft_reading.jsonl)
#   EPOCHS, LR, BATCH_SIZE, SEED   defaults 1, 1e-5, 16, 824 (the HW2 E3 settings)
#   MODEL_SAVE  where the model is copied (default $DRIVE_ROOT/models; empty string skips the copy)
#   SAVE_DIR    where results_hw3/NAME is copied (default $DRIVE_ROOT/results_hw3; empty string skips the copy)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source ./colab_common.sh
[ "$#" -ge 1 ] || die "usage: bash colab_train.sh NAME [BASE_MODEL_DIR]"
NAME="$1"
BASE_MODEL="${2:-${DRIVE_ROOT}/model}"
DATA="${DATA:-sft_data/sft_reading.jsonl}"
AGENT="${AGENT:-my_agent:MyAgent}"
EPOCHS="${EPOCHS:-1}"
LR="${LR:-1e-5}"
BATCH_SIZE="${BATCH_SIZE:-16}"
SEED="${SEED:-824}"
MODEL_DIR="/content/models/${NAME}"
MODEL_SAVE="${MODEL_SAVE-${DRIVE_ROOT}/models}"
SAVE_DIR="${SAVE_DIR-${DRIVE_ROOT}/results_hw3}"
OUT="results_hw3/${NAME}"

echo "=== 1. Base model: ${BASE_MODEL} ==="
check_model "${BASE_MODEL}"

echo "=== 2. tool_spec.json, train and val data ==="
prepare_val
prepare_train

echo "=== 3. Environment ==="
mkdir -p "${OUT}"
check_env | tee "${OUT}/env.log"
DTYPE=$(python -c "import torch; print('bfloat16' if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else 'float16')")
echo "mixed precision: ${DTYPE}" | tee -a "${OUT}/env.log"
# train_sft.py imports the trainer utilities of the minimind submodule (pinned in the repo)
git -C "$(git rev-parse --show-toplevel)" submodule update --init minimind

echo "=== 4. SFT data ==="
python build_sft_data.py --data_dir data/train --out_dir sft_data
md5sum sft_data/*.jsonl | tee "${OUT}/sft_data.md5"

echo "=== 5. SFT: ${DATA} -> ${MODEL_DIR} ==="
start=${SECONDS}
# shellcheck disable=SC2086  # DATA may list several files
# max_seq_len 1024: with the five-tool spec, tool samples are about 800-900 tokens (reading samples stay under 330);
# train_sft.py raises an error instead of truncating, and pads each batch only to its own longest sample.
python train_sft.py \
    --model_dir "${BASE_MODEL}" \
    --data_path ${DATA} \
    --save_dir "${MODEL_DIR}" \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --learning_rate "${LR}" \
    --dtype "${DTYPE}" \
    --max_seq_len 1024 \
    --num_workers 2 \
    --log_interval 50 \
    --save_interval 100000 \
    --deterministic \
    --seed "${SEED}" 2>&1 | tee "${OUT}/train.log"
echo "training time: $((SECONDS - start)) s" | tee -a "${OUT}/train.log"

echo "=== 6. Evaluate ${MODEL_DIR} with ${AGENT} ==="
run_eval "${NAME}" --agent "${AGENT}"
# Record which code produced the result; uncommitted edits are listed too.
{ git log -1 --format='%h %s'; git status --short -- . ':!results_hw3'; } | tee "${OUT}/commit.txt"

echo "=== 7. Copy to Drive ==="
if [ -n "${MODEL_SAVE}" ]; then
    mkdir -p "${MODEL_SAVE}"
    cp -r "${MODEL_DIR}" "${MODEL_SAVE}/"
    echo "model -> ${MODEL_SAVE}/${NAME}"
fi
if [ -n "${SAVE_DIR}" ]; then
    mkdir -p "${SAVE_DIR}"
    cp -r "${OUT}" "${SAVE_DIR}/"
    echo "results -> ${SAVE_DIR}/${NAME}"
fi
echo "Done."
