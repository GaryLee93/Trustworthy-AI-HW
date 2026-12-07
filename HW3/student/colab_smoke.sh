#!/usr/bin/env bash
# HW3 smoke test on Google Colab: a short eval_hw3.py run (5 personas, 50 tool cases).
#
# Run it from a notebook cell through colab_smoke.py, which mounts Drive when needed:
#   %run HW3/student/colab_smoke.py [MODEL_DIR]
# Calling this script directly (!bash HW3/student/colab_smoke.sh) needs Drive already mounted:
# drive.mount() talks to the notebook kernel, so a bash subprocess cannot mount it.
#
# MODEL_DIR defaults to /content/drive/MyDrive/NTU/model. Environment variables:
#   AGENT       agent to test (default my_agent:MyAgent)
#   LIMIT       personas in the memory eval (default 5)
#   LIMIT_TOOL  tool cases (default 50)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
MODEL_DIR="${1:-/content/drive/MyDrive/NTU/model}"
AGENT="${AGENT:-my_agent:MyAgent}"
LIMIT="${LIMIT:-5}"
LIMIT_TOOL="${LIMIT_TOOL:-50}"
OUT_DIR="results_hw3/smoke_${AGENT//:/_}"

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== 1. Model: ${MODEL_DIR} ==="
[ -d /content/drive/MyDrive ] || [ "$#" -gt 0 ] \
    || die "Drive is not mounted; use '%run HW3/student/colab_smoke.py' or drive.mount('/content/drive')"
for f in config.json model.safetensors tokenizer.json tokenizer_config.json; do
    [ -f "${MODEL_DIR}/${f}" ] || die "missing ${MODEL_DIR}/${f}"
done
ls -lh "${MODEL_DIR}"

echo "=== 2. tool_spec.json and val data ==="
[ -f tool_spec.json ] || die "tool_spec.json is missing: .gitignore ignores *.json, push it with 'git add -f HW3/student/tool_spec.json'"
if [ ! -f data/val/memory.jsonl ] || [ ! -f data/val/tool.jsonl ]; then
    echo "data/val not found (.gitignore ignores *.jsonl); regenerating it with the official seed"
    python gen_hw3_data.py --split val --seed 12 --n_personas 30 --n_tool 200 --out data/val
fi
grep ' data/val/' MD5SUMS_public | md5sum -c -

echo "=== 3. Environment ==="
python -c "import torch, transformers" 2>/dev/null \
    || die "torch/transformers not importable; install them in the Colab runtime"
python - <<'EOF'
import torch, transformers
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (eval runs on CPU; pick a GPU runtime)"
print(f"torch {torch.__version__} | transformers {transformers.__version__} | GPU {gpu}")
EOF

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
