#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONWARNINGS="ignore::FutureWarning:transformers.utils.hub"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

CONFIG=${CONFIG:-yaml/hyinfer.yaml}
MODEL_ROOT=${MODEL_ROOT:-save/sft_qwen2.5_0.5B_qgte_spa_all}
MODEL_CHECKPOINT=${MODEL_CHECKPOINT:-}
OUTPUT_DIR=${OUTPUT_DIR:-inference_results/qgte_spa_main_test}
ARCHITECTURE=${ARCHITECTURE:-qgte_spa}
NUM_GPUS=${NUM_GPUS:-1}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_WORKERS=${NUM_WORKERS:-4}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-128}
EXTRA_ARGS=${EXTRA_ARGS:-}

if [ -z "${MODEL_CHECKPOINT}" ]; then
    export MODEL_ROOT
    MODEL_CHECKPOINT=$(python -c 'import json, os, pathlib, re
root = pathlib.Path(os.environ["MODEL_ROOT"])
if not root.exists():
    raise SystemExit(f"Model root not found: {root}")
def step(path):
    m = re.search(r"checkpoint-(\d+)", path.name)
    return int(m.group(1)) if m else -1
states = sorted(root.glob("checkpoint-*/trainer_state.json"), key=lambda p: step(p.parent))
best = None
for state_path in reversed(states):
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        continue
    candidate = state.get("best_model_checkpoint")
    if not candidate:
        continue
    p = pathlib.Path(candidate)
    if not p.exists():
        p = root / p.name
    if p.exists():
        best = p
        break
if best is None:
    checkpoints = sorted(root.glob("checkpoint-*"), key=step)
    if checkpoints:
        best = checkpoints[-1]
if best is None:
    raise SystemExit(f"No checkpoint found under {root}")
print(best.as_posix())')
fi

MEASURE_ARGS=()
if [ "${MEASURE_INFERENCE_EFFICIENCY:-0}" = "1" ]; then
    MEASURE_ARGS+=(--measure_inference_efficiency)
fi

echo "Launching main-result inference"
echo "  Config:      ${CONFIG}"
echo "  Checkpoint:  ${MODEL_CHECKPOINT}"
echo "  Output dir:  ${OUTPUT_DIR}"
echo "  Architecture:${ARCHITECTURE}"
echo "  GPU process: ${NUM_GPUS}"
echo "  Batch size:  ${BATCH_SIZE}"

accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --mixed_precision bf16 \
    inference.py \
    --config "${CONFIG}" \
    --architecture "${ARCHITECTURE}" \
    --model_checkpoint "${MODEL_CHECKPOINT}" \
    --output_dir "${OUTPUT_DIR}" \
    --batch_size "${BATCH_SIZE}" \
    --num_workers "${NUM_WORKERS}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    "${MEASURE_ARGS[@]}" \
    ${EXTRA_ARGS}
