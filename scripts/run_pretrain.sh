#!/bin/bash
set -euo pipefail


# Pre-training script for the purged hydrogen train/validation split.
# It first builds compact H5 files from the split JSONL files, then trains the
# TS encoder with validation-based checkpoint selection.
export PYTHONWARNINGS="ignore::FutureWarning:transformers.utils.hub"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

TRAIN_JSONL=${TRAIN_JSONL:-dataset/hydrogendatasets/llm_dataset/merged_qa_dataset_train_purged.jsonl}
VAL_JSONL=${VAL_JSONL:-dataset/hydrogendatasets/llm_dataset/merged_qa_dataset_val_purged.jsonl}
SOURCE_H5=${SOURCE_H5:-dataset/hydrogendatasets/hydrogen_ts.h5}
TRAIN_H5=${TRAIN_H5:-dataset/hydrogendatasets/hydrogen_ts_train_purged.h5}
VAL_H5=${VAL_H5:-dataset/hydrogendatasets/hydrogen_ts_val_purged.h5}
OUTPUT_DIR=${OUTPUT_DIR:-save/pretrain_ts_purgedv2}
BEST_MODEL_DIR=${BEST_MODEL_DIR:-save/pretrain_ts_purged_best}

python dataset/hydrogendatasets/merge_windows_to_h5.py \
    --source-h5 ${SOURCE_H5} \
    --split-jsonl ${TRAIN_JSONL} \
    --output-h5 ${TRAIN_H5} \
    --overwrite

python dataset/hydrogendatasets/merge_windows_to_h5.py \
    --source-h5 ${SOURCE_H5} \
    --split-jsonl ${VAL_JSONL} \
    --output-h5 ${VAL_H5} \
    --overwrite

NUM_GPUS=${NUM_GPUS:-1}
echo "Using ${NUM_GPUS} GPU process(es) -- launching TS encoder pre-training..."

accelerate launch \
    --num_processes ${NUM_GPUS} \
    --mixed_precision bf16 \
    train_pretrain.py \
    --model TimeSeriesEncoder \
    --d_model 256 \
    --n_heads 8 \
    --e_layers 4 \
    --patch_len 16 \
    --stride 16 \
    --input_len 128 \
    --ts_train_path ${TRAIN_H5} \
    --ts_eval_path ${VAL_H5} \
    --output_dir ${OUTPUT_DIR} \
    --best_model_dir ${BEST_MODEL_DIR} \
    --per_device_train_batch_size 128 \
    --per_device_eval_batch_size 128 \
    --learning_rate 1e-4 \
    --num_train_epochs 300 \
    --eval_strategy steps \
    --eval_steps 100 \
    --save_strategy steps \
    --save_steps 100 \
    --save_total_limit 3 \
    --load_best_model_at_end true \
    --metric_for_best_model eval_loss \
    --greater_is_better false \
    --early_stopping_patience 10 \
    --dataloader_num_workers 4 \
    --gradient_accumulation_steps 1 \
    --logging_steps 10 \
    --report_to none \
    --dropout 0.1 \
    --weight_decay 1e-4
