# Shared helpers for the Colab scripts (sourced by colab_smoke.sh, colab_baseline.sh, colab_eval.sh, colab_train.sh;
# run from HW3/student).
#   check_model DIR          model files exist (and Drive is mounted when DIR is on Drive)
#   prepare_val              tool_spec.json exists; data/val regenerated if missing, then MD5-checked
#   prepare_train            data/train regenerated if missing, then MD5-checked
#   check_env                torch/transformers importable; prints versions and GPU
#   run_eval NAME [ARGS...]  eval_hw3.py on data/val with $MODEL_DIR -> results_hw3/NAME (summary.json, eval.log)

# Drive folder holding the model (model/) and the copied results (results_hw3/)
DRIVE_ROOT=/content/drive/MyDrive/NTU/Trustworthy-AI

die() { echo "ERROR: $*" >&2; exit 1; }

check_model() {
    case "$1" in
        /content/drive/*) [ -d /content/drive/MyDrive ] \
            || die "Drive is not mounted; run drive.mount('/content/drive') in a notebook cell first" ;;
    esac
    local f
    for f in config.json model.safetensors tokenizer.json tokenizer_config.json; do
        [ -f "$1/${f}" ] || die "missing $1/${f}"
    done
    ls -lh "$1"
}

prepare_val() {
    [ -f tool_spec.json ] || die "tool_spec.json is missing: .gitignore ignores *.json, push it with 'git add -f HW3/student/tool_spec.json'"
    if [ ! -f data/val/memory.jsonl ] || [ ! -f data/val/tool.jsonl ]; then
        echo "data/val not found (.gitignore ignores *.jsonl); regenerating it with the official seed"
        python gen_hw3_data.py --split val --seed 12 --n_personas 30 --n_tool 200 --out data/val
    fi
    grep ' data/val/' MD5SUMS_public | md5sum -c -
}

prepare_train() {
    if [ ! -f data/train/memory.jsonl ] || [ ! -f data/train/tool.jsonl ]; then
        echo "data/train not found (.gitignore ignores *.jsonl); regenerating it with the official seed"
        python gen_hw3_data.py --split train --seed 11 --n_personas 300 --n_tool 3000 --out data/train
    fi
    grep ' data/train/' MD5SUMS_public | md5sum -c -
}

check_env() {
    python -c "import torch, transformers" 2>/dev/null \
        || die "torch/transformers not importable; install them in the Colab runtime"
    python - <<'EOF'
import torch, transformers
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (eval runs on CPU; pick a GPU runtime)"
print(f"torch {torch.__version__} | transformers {transformers.__version__} | GPU {gpu}")
EOF
}

run_eval() {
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
