#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_sft_dsaa.py 鈥?浣跨敤 DSAA_HRS + ITFormer 杩涜 SFT 璁粌
=============================================================

涓?train_sft.py 鐨勫敮涓€鍖哄埆锛?
    瀵煎叆 TLM_DSAA 鏇夸唬 TLM_QGTE锛屽苟澧炲姞 DSAA 鐩稿叧鍙傛暟銆?

鏂板 args:
    --dsaa_latent_dim  : AM-VAE 娼滃湪绌洪棿缁村害锛堥粯璁?64锛?
    --dsaa_topk        : 闂ㄦ帶铻嶅悎 Top-K锛堥粯璁?32锛?
    --dsaa_n_heads     : DSAA 娉ㄦ剰鍔涘ご鏁帮紙榛樿 8锛?
    --kl_weight        : KL 鏁ｅ害鎹熷け鏉冮噸锛堥粯璁?0.01锛?
"""

from transformers import PreTrainedModel, PretrainedConfig, AutoTokenizer, AutoModelForCausalLM
from transformers import AutoProcessor, AutoModel
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message=".*TRANSFORMERS_CACHE.*")
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers import Trainer, TrainingArguments, DataCollatorWithPadding
from dataset.dataset_fixed import TsQaDataset, DataCollator
import argparse
from models.TimeLanguageModel_QGTE_SPA import TLMConfig, TLM_QGTE_SPA as TLM   # 鈫?鏍稿績鏀瑰姩
import os
import swanlab as wandb
from EXP.exp_instruct_spa import Exp_Instruct
from accelerate import Accelerator
accelerator = Accelerator(device_placement=True)
import os
import random
import numpy as np
import sys
import logging
from transformers.utils import logging as transformers_logging
import yaml

def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("yes", "true", "t", "1", "y"):
        return True
    if value in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")

# ===== 鍐呭瓨浼樺寲閰嶇疆 =====
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_MODE"] = "offline"
if os.environ.get("ITFORMER_DEBUG_CUDA_SYNC", "0") == "1":
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"

if os.environ.get("LOCAL_RANK", "0") == "0":
    transformers_logging.set_verbosity_info()
else:
    transformers_logging.set_verbosity_error()
    logging.disable(logging.CRITICAL)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Multimodal SFT with DSAA_HRS')
    parser.add_argument('--fix_seed', type=int, default=42)

    # TsEncoder settings
    parser.add_argument('--model', type=str, default='TimeSeriesEncoder')
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=4)
    parser.add_argument("--patch_len", type=int, default=60)
    parser.add_argument("--stride", type=int, default=60)
    parser.add_argument("--input_len", type=int, default=600)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--load_ts_encoder', type=str,
                        default='save/pretrain_ts_purged_best/model.safetensors')

    # ITFormer settings
    parser.add_argument('--it_d_model', type=int, default=896)
    parser.add_argument('--it_n_heads', type=int, default=16)
    parser.add_argument('--it_layers', type=int, default=2)
    parser.add_argument('--it_dropout', type=float, default=0.1)
    parser.add_argument('--prefix_num', type=int, default=25)

    # PS-Embedding 寮€鍏?
    parser.add_argument('--num_vars', type=int, default=23)
    parser.add_argument('--use_physics_id', action='store_true', default=True)
    parser.add_argument('--no_physics_id', dest='use_physics_id', action='store_false')
    parser.add_argument('--use_topology_bias', action='store_true', default=True)
    parser.add_argument('--no_topology_bias', dest='use_topology_bias', action='store_false')
    parser.add_argument('--topology_threshold', type=int, default=2)
    parser.add_argument('--use_positional_encoding', action='store_true', default=True)
    parser.add_argument('--no_positional_encoding', dest='use_positional_encoding', action='store_false')
    parser.add_argument('--use_variable_gate', action='store_true', default=True,
                        help='enable Question-Conditioned Variable Gate')
    parser.add_argument('--no_variable_gate', dest='use_variable_gate', action='store_false',
                        help='disable Question-Conditioned Variable Gate (ablation)')
    parser.add_argument('--use_qgte', action='store_true', default=True,
                        help='enable the QGTE extraction bridge')
    parser.add_argument('--no_qgte', dest='use_qgte', action='store_false',
                        help='replace QGTE with MeanPool-Resize-MLP')
    parser.add_argument('--use_question_guidance', action='store_true', default=True,
                        help='enable question guidance in QGTE and Variable Gate')
    parser.add_argument('--no_question_guidance', dest='use_question_guidance', action='store_false',
                        help='remove all question dependence while retaining a TS-only variable gate')
    parser.add_argument('--use_query_self_attention', action='store_true', default=True,
                        help='enable self-attention among learnable query tokens')
    parser.add_argument('--no_query_self_attention', dest='use_query_self_attention', action='store_false',
                        help='disable query-token self-attention (ablation)')

    # LLM setting
    parser.add_argument('--llm_model_path', type=str, default='LLM/Qwen2.5-0.5B-Instruct')

    # Pretrain settings
    parser.add_argument('--pretrain', type=bool, default=False)
    parser.add_argument('--min_mask_ratio', type=float, default=0.7)
    parser.add_argument('--max_mask_ratio', type=float, default=0.8)

    # Training arguments
    parser.add_argument('--do_train', type=bool, default=True)
    parser.add_argument('--per_device_train_batch_size', type=int, default=12)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=12)
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--num_train_epochs', type=int, default=2)
    parser.add_argument('--weight_decay', type=float, default=1e-6)
    parser.add_argument('--freeze_ts_model', type=bool, default=True)

    # Efficiency settings
    parser.add_argument('--fp16', type=bool, default=False)
    parser.add_argument('--dataloader_pin_memory', type=bool, default=True)
    parser.add_argument('--dataloader_num_workers', type=int, default=0)

    # Logging settings
    parser.add_argument('--output_dir', type=str, default='save/sft_qwen2.5_0.5B_dsaa')
    parser.add_argument('--save_steps', type=int, default=1000)
    parser.add_argument('--save_strategy', type=str, default="epoch")
    parser.add_argument('--save_total_limit', type=int, default=10)
    parser.add_argument('--logging_steps', type=int, default=50)
    parser.add_argument('--eval_steps', type=int, default=300000000000000000)
    parser.add_argument('--eval_strategy', type=str, default="epoch")
    parser.add_argument('--report_to', type=str, default="none")
    parser.add_argument('--mode', type=str, default='train')
    parser.add_argument('--eval_stragy', type=str, default="epoch")
    parser.add_argument('--shuffle', type=bool, default=True)
    parser.add_argument('--load_best_model_at_end', action='store_true', default=True)
    parser.add_argument('--metric_for_best_model', type=str, default='eval_score')
    parser.add_argument('--greater_is_better', type=str2bool, default=True)
    parser.add_argument('--early_stopping_patience', type=int, default=2)
    parser.add_argument('--early_stopping_threshold', type=float, default=0.0)
    parser.add_argument('--eval_max_samples', type=int, default=0,
                        help='Limit periodic evaluation samples; 0 means full evaluation.')
    parser.add_argument('--resume_from_checkpoint', type=str, default='',
                        help='Trainer checkpoint directory used to resume training.')
    parser.add_argument('--ts_train_path', type=str,
                        default='dataset/hydrogendatasets/hydrogen_ts.h5')
    parser.add_argument('--qa_train_path', type=str,
                        default='dataset/hydrogendatasets/llm_dataset/merged_qa_dataset_train_purged.jsonl')
    parser.add_argument('--ts_eval_path', type=str,
                        default='dataset/hydrogendatasets/hydrogen_ts.h5')
    parser.add_argument('--qa_eval_path', type=str,
                        default='dataset/hydrogendatasets/llm_dataset/merged_qa_dataset_val_purged.jsonl')
    parser.add_argument(
        '--norm_stats_path',
        type=str,
        default='artifacts/safehrs_v2/preprocessing/channel_scaler.npz',
    )
    # 鈹€鈹€ SPA 涓撳睘鍙傛暟 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    parser.add_argument('--dsaa_latent_dim', type=int, default=64,
                        help='SPA VAE latent dimension')
    parser.add_argument('--dsaa_topk', type=int, default=32,
                        help='Compatibility argument; currently unused')
    parser.add_argument('--dsaa_n_heads', type=int, default=8,
                        help='Compatibility argument; currently unused')
    parser.add_argument('--kl_weight', type=float, default=0.01,
                        help='SPA KL 鏁ｅ害鎹熷け鏉冮噸 位_kl')
    parser.add_argument('--rec_weight', type=float, default=0.1,
                        help='SPA 閲嶅缓鎹熷け鏉冮噸 位_rec')
    parser.add_argument('--spa_k_global', type=int, default=64,
                        help='GlobalSemanticPrototype 鍏ㄥ眬璐ㄥ績鏁伴噺')
    parser.add_argument('--spa_hidden_dim', type=int, default=256,
                        help='SPA VAE hidden dimension')
    parser.add_argument('--use_spa', action='store_true', default=True,
                        help='enable the whole SPA branch')
    parser.add_argument('--no_spa', dest='use_spa', action='store_false',
                        help='disable the whole SPA branch')
    parser.add_argument('--use_global_proto', action='store_true', default=True,
                        help='enable GlobalSemanticPrototype')
    parser.add_argument('--no_global_proto', dest='use_global_proto', action='store_false',
                        help='disable GlobalSemanticPrototype')
    parser.add_argument('--use_domain_proto', action='store_true', default=True,
                        help='enable DomainSemanticPrototype')
    parser.add_argument('--no_domain_proto', dest='use_domain_proto', action='store_false',
                        help='disable DomainSemanticPrototype')
    parser.add_argument('--use_spa_vae', action='store_true', default=True,
                        help='enable SPA VAE semantic decomposition')
    parser.add_argument('--no_spa_vae', dest='use_spa_vae', action='store_false',
                        help='disable SPA VAE semantic decomposition')
    parser.add_argument('--use_spa_residual_branch', action='store_true', default=True,
                        help='enable SPA residual semantic branch')
    parser.add_argument('--no_spa_residual_branch', dest='use_spa_residual_branch', action='store_false',
                        help='disable SPA residual semantic branch')
    parser.add_argument('--use_spa_rezero', action='store_true', default=True,
                        help='enable SPA ReZero residual scaling')
    parser.add_argument('--no_spa_rezero', dest='use_spa_rezero', action='store_false',
                        help='disable SPA ReZero residual scaling')

    args = parser.parse_args()

    # 鍔犺浇 YAML 閰嶇疆锛堝彲閫夛級
    if hasattr(args, 'config_file') and args.config_file:
        with open(args.config_file, 'r') as f:
            yaml_config = yaml.safe_load(f)
        for key, value in yaml_config.items():
            if not hasattr(args, key) or getattr(args, key) is None:
                setattr(args, key, value)

    # 鍥哄畾闅忔満绉嶅瓙
    seed = args.fix_seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 鏋勫缓 TLMConfig锛堝寘鍚?SPA 鍙傛暟锛?
    # 娉ㄦ剰锛氭柊鐗?TLMConfig 鍙傛暟鍚嶄负 spa_latent_dim / spa_k_global 绛?
    # dsaa_latent_dim / dsaa_n_heads 涓烘棫鍙傛暟鍚嶏紝姝ゅ鍋氭槧灏勮浆鎹?
    tlmconfig = TLMConfig(
        llm_model_path   = args.llm_model_path,
        freeze_ts_model  = args.freeze_ts_model,
        ts_pad_num       = args.prefix_num,
        spa_k_global     = getattr(args, 'spa_k_global',    64),
        spa_latent_dim   = getattr(args, 'dsaa_latent_dim', 64),   # 鏃у悕鍏煎
        spa_hidden_dim   = getattr(args, 'spa_hidden_dim',  256),
        kl_weight        = getattr(args, 'kl_weight',       0.01),
        rec_weight       = getattr(args, 'rec_weight',      0.1),
        use_spa          = getattr(args, 'use_spa', True),
        use_global_proto = getattr(args, 'use_global_proto', True),
        use_domain_proto = getattr(args, 'use_domain_proto', True),
        use_spa_vae      = getattr(args, 'use_spa_vae', True),
        use_spa_residual_branch = getattr(args, 'use_spa_residual_branch', True),
        use_spa_rezero   = getattr(args, 'use_spa_rezero', True),
    )

    ts_past_train = args.ts_train_path
    qa_past_train = args.qa_train_path

    ts_path_test  = args.ts_eval_path
    qa_path_test  = args.qa_eval_path

    tokenizer = AutoTokenizer.from_pretrained(tlmconfig.llm_model_path)
    tokenizer.model_max_length = 512
    tokenizer.padding_side = 'left'
    processor = AutoProcessor.from_pretrained(tlmconfig.llm_model_path)

    train_dataset = TsQaDataset(
        ts_past_train, qa_past_train,
        tokenizer, processor, tlmconfig, sft=True, shuffle=args.shuffle,
        norm_stats_path=args.norm_stats_path, require_frozen_norm=True
    )
    test_dataset = TsQaDataset(
        ts_path_test, qa_path_test,
        tokenizer, processor, tlmconfig,
        norm_stats_path=args.norm_stats_path, require_frozen_norm=True
    )

    Trainer = Exp_Instruct(
        args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tlm_config=tlmconfig,
    )
    if args.early_stopping_patience > 0:
        from transformers import EarlyStoppingCallback
        Trainer.add_callback(EarlyStoppingCallback(
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_threshold=args.early_stopping_threshold,
        ))
        if accelerator.is_main_process:
            print(
                f"鉁?Early stopping enabled: patience={args.early_stopping_patience}, "
                f"threshold={args.early_stopping_threshold}, metric={args.metric_for_best_model}"
            )
    torch.cuda.empty_cache()

    resume_checkpoint = args.resume_from_checkpoint or None
    Trainer.train(resume_from_checkpoint=resume_checkpoint)
    if accelerator.is_main_process:
        print(f"鉁?Training finished. Best checkpoint: {Trainer.state.best_model_checkpoint}")
        print(f"鉁?Best {args.metric_for_best_model}: {Trainer.state.best_metric}")

    Trainer.eval_max_samples = 0
    Trainer.evaluate()
