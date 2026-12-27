import warnings
warnings.simplefilter("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning, message=".*TRANSFORMERS_CACHE.*")

import argparse
import logging
import os
import random

import h5py
import numpy as np
import torch
from accelerate import Accelerator
from transformers.trainer_callback import EarlyStoppingCallback
from transformers.utils import logging as transformers_logging

from EXP.exp_pretraining import Exp_Pretrain
import swanlab as wandb


class PretrainDataset(torch.utils.data.Dataset):
    def __init__(self, ts_path, norm_stats=None):
        self.ts_path = ts_path
        self.norm_stats = norm_stats
        self.load_data()

    def load_data(self):
        with h5py.File(self.ts_path, 'r') as f:
            data = f['seq_data'][:]
        if self.norm_stats is None:
            mean = data.mean(axis=(0, 1), keepdims=True)
            std = data.std(axis=(0, 1), keepdims=True)
            self.norm_stats = (mean, std)
        else:
            mean, std = self.norm_stats
        self.datas = (data - mean) / (std + 1e-6)

    def __len__(self):
        return len(self.datas)

    def __getitem__(self, index):
        return {'ts_values': torch.tensor(self.datas[index], dtype=torch.float)}


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("yes", "true", "t", "1", "y"):
        return True
    if value in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


if os.environ.get("LOCAL_RANK", "0") == "0":
    transformers_logging.set_verbosity_info()
else:
    transformers_logging.set_verbosity_error()
    logging.disable(logging.CRITICAL)


if __name__ == '__main__':
    accelerator = Accelerator()

    parser = argparse.ArgumentParser(description='TsEncoder Pretrain')
    parser.add_argument('--fix_seed', type=int, default=42, help='seed')

    # Model settings
    parser.add_argument('--model', type=str, required=False, default='TimeSeriesEncoder')
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=4)
    parser.add_argument('--patch_len', type=int, default=60)
    parser.add_argument('--stride', type=int, default=60)
    parser.add_argument('--input_len', type=int, default=600)
    parser.add_argument('--dropout', type=float, default=0.1)

    # Pretrain settings
    parser.add_argument('--pretrain', type=str2bool, default=True)
    parser.add_argument('--min_mask_ratio', type=float, default=0.7)
    parser.add_argument('--max_mask_ratio', type=float, default=0.8)
    parser.add_argument('--ts_train_path', type=str,
                        default='dataset/hydrogendatasets/hydrogen_ts_train_purged.h5')
    parser.add_argument('--ts_eval_path', type=str,
                        default='dataset/hydrogendatasets/hydrogen_ts_val_purged.h5')

    # Training arguments
    parser.add_argument('--do_train', type=str2bool, default=True)
    parser.add_argument('--per_device_train_batch_size', type=int, default=12)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=12)
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--num_train_epochs', type=int, default=10)
    parser.add_argument('--weight_decay', type=float, default=1e-5)

    # Efficiency settings
    parser.add_argument('--fp16', type=str2bool, default=True)
    parser.add_argument('--dataloader_pin_memory', type=str2bool, default=True)
    parser.add_argument('--dataloader_num_workers', type=int, default=8)

    # Logging/evaluation settings
    parser.add_argument('--output_dir', type=str, default='save/pretrain_ts_purged')
    parser.add_argument('--best_model_dir', type=str, default='save/pretrain_ts_purged_best')
    parser.add_argument('--save_steps', type=int, default=1000)
    parser.add_argument('--save_strategy', type=str, default='steps')
    parser.add_argument('--save_total_limit', type=int, default=3)
    parser.add_argument('--logging_steps', type=int, default=10)
    parser.add_argument('--eval_steps', type=int, default=1000)
    parser.add_argument('--eval_strategy', type=str, default='steps')
    parser.add_argument('--load_best_model_at_end', type=str2bool, default=True)
    parser.add_argument('--metric_for_best_model', type=str, default='eval_loss')
    parser.add_argument('--greater_is_better', type=str2bool, default=False)
    parser.add_argument('--early_stopping_patience', type=int, default=8)
    parser.add_argument('--early_stopping_threshold', type=float, default=0.0)
    parser.add_argument('--report_to', type=str, default='none')

    args = parser.parse_args()

    if args.fix_seed is not None:
        random.seed(args.fix_seed)
        np.random.seed(args.fix_seed)
        torch.manual_seed(args.fix_seed)
        torch.cuda.manual_seed_all(args.fix_seed)

    train_dataset = PretrainDataset(args.ts_train_path)
    eval_dataset = None
    if args.ts_eval_path and os.path.exists(args.ts_eval_path):
        eval_dataset = PretrainDataset(args.ts_eval_path, norm_stats=train_dataset.norm_stats)
    elif accelerator.is_main_process:
        print(f"Validation H5 not found: {args.ts_eval_path}. Training without validation.")

    if accelerator.is_main_process and args.report_to == 'swanlab':
        wandb.init(mode='offline', project='TSLLM-TsEncoder', name='ts_encoder_purged')

    trainer = Exp_Pretrain(args, train_dataset, eval_dataset=eval_dataset)
    if eval_dataset is not None and args.early_stopping_patience > 0:
        trainer.add_callback(EarlyStoppingCallback(
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_threshold=args.early_stopping_threshold,
        ))

    trainer.train(resume_from_checkpoint=False)
    trainer.save_model(args.best_model_dir)
    trainer.save_state()

    if accelerator.is_main_process:
        print(f"Training finished. Best checkpoint: {trainer.state.best_model_checkpoint}")
        print(f"Best {args.metric_for_best_model}: {trainer.state.best_metric}")
        print(f"Saved selected TS encoder to: {args.best_model_dir}")
