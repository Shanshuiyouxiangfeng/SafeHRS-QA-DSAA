#!/bin/bash

export PYTHONWARNINGS="ignore::FutureWarning:transformers.utils.hub"
export OMP_NUM_THREADS=1
OUTPUT_DIR=${OUTPUT_DIR:-save/sft_qwen2.5_0.5B_qgte_spa_all}
ABLATION_ARGS=${ABLATION_ARGS:-${SPA_ABLATION_ARGS:-}}
PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE:-12}
PER_DEVICE_EVAL_BATCH_SIZE=${PER_DEVICE_EVAL_BATCH_SIZE:-8}
TARGET_GLOBAL_BATCH_SIZE=${TARGET_GLOBAL_BATCH_SIZE:-48}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ "${CUDA_VISIBLE_DEVICES}" != "-1" ]; then
    NUM_GPUS=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c '[0-9]')
else
    NUM_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
fi
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -le 0 ]; then
    NUM_GPUS=1
fi
MICRO_BATCH=$((NUM_GPUS * PER_DEVICE_TRAIN_BATCH_SIZE))
if [ $((TARGET_GLOBAL_BATCH_SIZE % MICRO_BATCH)) -ne 0 ]; then
    echo "ERROR: TARGET_GLOBAL_BATCH_SIZE=${TARGET_GLOBAL_BATCH_SIZE} cannot be divided by NUM_GPUS(${NUM_GPUS}) * PER_DEVICE_TRAIN_BATCH_SIZE(${PER_DEVICE_TRAIN_BATCH_SIZE}) = ${MICRO_BATCH}."
    echo "Please adjust CUDA_VISIBLE_DEVICES, PER_DEVICE_TRAIN_BATCH_SIZE, or TARGET_GLOBAL_BATCH_SIZE."
    exit 1
fi
GRAD_ACCUM_STEPS=$((TARGET_GLOBAL_BATCH_SIZE / MICRO_BATCH))
EFFECTIVE_BATCH=$((NUM_GPUS * PER_DEVICE_TRAIN_BATCH_SIZE * GRAD_ACCUM_STEPS))
echo "馃枼锔? Detected ${NUM_GPUS} GPU(s) 鈥?launching SFT+SPA training..."
echo "Output dir: ${OUTPUT_DIR}"
echo "Ablation args: ${ABLATION_ARGS:-<none>}"
echo "Effective train batch: ${NUM_GPUS} * ${PER_DEVICE_TRAIN_BATCH_SIZE} * ${GRAD_ACCUM_STEPS} = ${EFFECTIVE_BATCH}"

RESUME_ARGS=()
if [ "${RESUME_FROM_CHECKPOINT}" = "auto" ]; then
    RESUME_FROM_CHECKPOINT=$(
        find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null \
            | sort -V \
            | tail -n 1
    )
    if [ -z "${RESUME_FROM_CHECKPOINT}" ]; then
        echo "No checkpoint-* directory found under ${OUTPUT_DIR}."
        exit 1
    fi
fi
if [ -n "${RESUME_FROM_CHECKPOINT}" ]; then
    if [ ! -f "${RESUME_FROM_CHECKPOINT}/trainer_state.json" ]; then
        echo "Invalid checkpoint: ${RESUME_FROM_CHECKPOINT}"
        echo "trainer_state.json was not found."
        exit 1
    fi
    RESUME_ARGS=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
    echo "Resuming from: ${RESUME_FROM_CHECKPOINT}"
fi

accelerate launch \
    --num_processes ${NUM_GPUS} \
    --mixed_precision bf16 \
    train_sft_spa.py \
    --model TimeSeriesEncoder \
    --d_model 256 \
    --n_heads 8 \
    --e_layers 4 \
    --patch_len 16 \
    --stride 16 \
    --input_len 128 \
    --it_d_model 896 \
    --it_n_heads 16 \
    --it_layers 2 \
    --it_dropout 0.05 \
    --prefix_num 25 \
    --num_vars 23 \
    --use_physics_id \
    --use_topology_bias \
    --use_positional_encoding \
    --use_variable_gate \
    --topology_threshold 2 \
    --llm_model_path LLM/Qwen2.5-0.5B-Instruct \
    --load_ts_encoder 'save/pretrain_ts_purged_best/model.safetensors' \
    --output_dir ${OUTPUT_DIR} \
    --per_device_train_batch_size ${PER_DEVICE_TRAIN_BATCH_SIZE} \
    --per_device_eval_batch_size ${PER_DEVICE_EVAL_BATCH_SIZE} \
    --gradient_accumulation_steps ${GRAD_ACCUM_STEPS} \
    --learning_rate 3e-5 \
    --weight_decay 1e-2 \
    --num_train_epochs 20 \
    --eval_strategy steps \
    --eval_steps 500 \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 3 \
    --load_best_model_at_end \
    --metric_for_best_model eval_score \
    --greater_is_better true \
    --early_stopping_patience 5 \
    --early_stopping_threshold 0.001 \
    --eval_max_samples 384 \
    --dataloader_num_workers 8 \
    --report_to none \
    --kl_weight 0.01 \
    --rec_weight 0.1 \
    "${RESUME_ARGS[@]}" \
    ${ABLATION_ARGS}
