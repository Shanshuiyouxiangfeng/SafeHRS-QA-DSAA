#!/usr/bin/env python
# -*- coding:utf-8 _*-
import importlib
import json
from transformers import Trainer, TrainingArguments
from transformers.trainer_utils import EvalPrediction
from transformers.trainer_callback import TrainerCallback
import os
import torch
# 动态导入：优先使用 TLM_QGTE_SPA，回退到原始 TLM
try:
    from models.TimeLanguageModel_QGTE import TLM_QGTE as TLM, TLMConfig
except ImportError:
    from models.TimeLanguageModel import TLM, TLMConfig
from dataset.dataset_fixed import DataCollator
from typing import Dict, List, Any, NamedTuple, Optional, Tuple, Union
from datasets import load_metric
import numpy as np
from utils.metrics import open_question_metrics,closed_question_metrics,compute_rul,stage1_question_metrics,stage3_question_metrics
import warnings
from tqdm import tqdm
import pickle
from torch import nn
import pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from accelerate import Accelerator
accelerator = Accelerator()
import torch.distributed as dist
from datetime import datetime

def distributed_tqdm(iterable, desc=None):
    if not dist.is_initialized() or dist.get_rank() == 0:
        return tqdm(iterable, desc=desc)
    else:
        return iterable

class OutputWrapper:
    def __init__(self, original_output):
        self.original_output = original_output

    def __getattr__(self, name):
        # 如果属性不存在于自身，则尝试从原始对象中获取
        return getattr(self.original_output, name)

class EvalLoopOutput(NamedTuple):
    predictions: Union[np.ndarray, Tuple[np.ndarray]]
    label_ids: Optional[Union[np.ndarray, Tuple[np.ndarray]]]
    metrics: Optional[Dict[str, float]]
    num_samples: Optional[int]
    pred_extra: Optional[Dict[str, Any]] = None



class Exp_Instruct(Trainer):
    def __init__(self, args, train_dataset, tlm_config=None, eval_dataset=None, model_cls=None):
        # Build the model  继承了 HuggingFace Trainer
        self.tlmconfig = tlm_config
        self.model_cls = model_cls or TLM
        model = self._build_model(args)

        # ===== 冻结 LLM 和内存优化 =====
        # 注意：TLM 模型的 LLM 组件名称是 llm_model，不是 llm
        if hasattr(model, 'llm_model') and model.llm_model is not None:
            for param in model.llm_model.parameters():
                param.requires_grad = False
            # print("✅ LLM frozen")

            # 禁用缓存以节省内存
            model.llm_model.config.use_cache = False

            # 启用梯度检查点以减少内存占用
            if hasattr(model.llm_model, 'gradient_checkpointing_enable'):
                model.llm_model.gradient_checkpointing_enable()
                # print("✅ Gradient checkpointing enabled for LLM")
        else:
            print("⚠️ Warning: llm_model not found in model")

        # 计算可训练参数
        trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
        total = sum(param.numel() for param in model.parameters())
        print(f"📊 Trainable params: {trainable / 1e6:.2f}M / {total / 1e6:.2f}M")


        # Define training arguments
        training_kwargs = dict(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.per_device_train_batch_size,
            dataloader_num_workers = args.dataloader_num_workers,
            gradient_accumulation_steps=getattr(args, 'gradient_accumulation_steps', 1),  # ← Bug修复：之前此参数从未传入
            lr_scheduler_type="cosine", #余弦学习率
            warmup_ratio=0.1,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            logging_dir=args.output_dir,
            logging_steps=args.logging_steps,
            save_strategy=getattr(args, 'save_strategy', 'steps'),
            save_steps=args.save_steps,
            eval_strategy=getattr(args, 'eval_strategy', getattr(args, 'eval_stragy', 'no')),
            eval_steps=args.eval_steps,
            save_total_limit=args.save_total_limit,
            load_best_model_at_end=getattr(args, 'load_best_model_at_end', False),
            metric_for_best_model=getattr(args, 'metric_for_best_model', 'eval_score'),
            greater_is_better=getattr(args, 'greater_is_better', True),
            ddp_find_unused_parameters=False,  # 可训参数全部参与前向，无需 per-step autograd 图遍历（原 True 会每步遍历，显著拖慢 DDP 训练）
            fp16=args.fp16,  #混合精度
            num_train_epochs=args.num_train_epochs,
            report_to=args.report_to,  # Example: Integrate TensorBoard
            prediction_loss_only=False,
            max_grad_norm=1.0, #梯度裁剪
            remove_unused_columns=False,
            dataloader_drop_last=True,
        )

        import inspect
        eval_strategy = training_kwargs.pop('eval_strategy')
        ta_params = inspect.signature(TrainingArguments.__init__).parameters
        if 'eval_strategy' in ta_params:
            training_kwargs['eval_strategy'] = eval_strategy
        else:
            training_kwargs['evaluation_strategy'] = eval_strategy
        training_args = TrainingArguments(**training_kwargs)
        #初始化 HuggingFace Trainer
        super().__init__(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=DataCollator(tokenizer=train_dataset.tokenizer),
            eval_dataset=eval_dataset,
            # compute_metrics=self._compute_metrics if eval_dataset else None,
        )
        # ── 效率统计 Callback（最小侵入式接入）───────────────────────────────
        try:
            from utils.efficiency_monitor import EfficiencyTrainerCallback
            _eff_cb = EfficiencyTrainerCallback(output_dir=os.path.join('outputs', 'efficiency'))
            self.add_callback(_eff_cb)
            if hasattr(_eff_cb, 'save_parameter_stats'):
                _eff_cb.save_parameter_stats(self.model)
            if accelerator.is_main_process:
                print("✅ EfficiencyTrainerCallback registered → outputs/efficiency/")
        except Exception as _eff_err:
            if accelerator.is_main_process:
                print(f"⚠️  EfficiencyMonitor skipped: {_eff_err}")
        self.compute_metrics  = self.custom_compute_metrics if eval_dataset else None
        self.special_id = train_dataset.processor.all_special_ids
        self.processor = train_dataset.processor
        self.padding_idx = self.processor.pad_token_id
        # 常用标点符号列表
        common_punctuations = [".", ",", ":", ";", "!", "?", "(", ")", "[", "]", "{", "}", "-", "_", "\"", "'"]
        punctuation_ids = self.processor.convert_tokens_to_ids(common_punctuations)
        # 将标点符号 ID 合并到特殊标记 ID 列表中
        self.special_id.extend(punctuation_ids)
        self.tlmargs = args
        self.eval_max_samples = getattr(args, 'eval_max_samples', 0)

        # 定义stage权重
        self.stage_weights = {
            1: 1.0,   # 开放式问题 - 基础权重
            2: 1.0,   # 封闭式问题 - 稍高权重
            3: 1.0,   # 封闭式问题 - 中等权重
            4: 1.0    # 开放式问题 - 稍低权重
        }
        # 初始化损失函数，不使用ignore_index（我们将手动处理）
        self.base_loss_fn = nn.CrossEntropyLoss(reduction='none', ignore_index=self.padding_idx)
        # self.args.remove_unused_columns = True  # 添加这一行

    def create_optimizer(self):
        """
        差异化学习率分组：
          ① SPA 模块（domain_proto / spa / global_proto）：2× base_lr —— 新模块，需更快收敛
          ② QGTE 模块（qgte）：1× base_lr
          ③ 投影层（ts_project / query_project / fusion_project）：1× base_lr
          ④ 其余可训参数（兜底）：0.5× base_lr

        LLM 和 TS Encoder 已被冻结，其参数不会出现在任何分组中。
        """
        from torch.optim import AdamW

        base_lr    = self.args.learning_rate
        weight_dec = self.args.weight_decay

        # 取底层 model（兼容 DDP 的 model.module）
        _m = getattr(self.model, 'module', self.model)

        # ── 构建参数分组 ─────────────────────────────────────────────
        spa_params     = []   # 2× LR
        bridge_params  = []   # 1× LR
        proj_params    = []   # 1× LR
        other_params   = []   # 0.5× LR

        spa_names     = {'domain_proto', 'spa', 'proto_fusion'}
        bridge_names  = {'qgte', 'itformer'}
        proj_names    = {'ts_project', 'query_project', 'fusion_project'}
        frozen_names  = {'llm_model', 'ts_encoder', 'global_proto'}  # 冻结或只读

        # 已归属的参数 id 集合，防止重复
        seen_ids = set()

        def _add(params_list, param):
            if id(param) not in seen_ids and param.requires_grad:
                params_list.append(param)
                seen_ids.add(id(param))

        for name, module in _m.named_children():
            if name in frozen_names:
                continue   # 跳过冻结模块（不需要列入参数组）
            target = (
                spa_params    if name in spa_names    else
                bridge_params if name in bridge_names else
                proj_params   if name in proj_names   else
                other_params
            )
            for param in module.parameters():
                _add(target, param)

        # 兜底：global_proto 的可训参数（如有）
        if hasattr(_m, 'global_proto'):
            for param in _m.global_proto.parameters():
                if param.requires_grad:
                    _add(spa_params, param)

        param_groups = []
        if spa_params:
            param_groups.append({'params': spa_params,    'lr': base_lr * 2.0, 'weight_decay': weight_dec})
        if bridge_params:
            param_groups.append({'params': bridge_params, 'lr': base_lr * 1.0, 'weight_decay': weight_dec})
        if proj_params:
            param_groups.append({'params': proj_params,   'lr': base_lr * 1.0, 'weight_decay': weight_dec})
        if other_params:
            param_groups.append({'params': other_params,  'lr': base_lr * 0.5, 'weight_decay': weight_dec})

        if not param_groups:
            # 极端回退：全部参数用同一 LR
            param_groups = [{'params': [p for p in _m.parameters() if p.requires_grad],
                             'lr': base_lr}]

        self.optimizer = AdamW(param_groups)

        if accelerator.is_main_process:
            print(f"📐 Differential LR groups:")
            print(f"   SPA    : {len(spa_params):>4} params × 2× LR = {base_lr*2:.2e}")
            print(f"   Bridge : {len(bridge_params):>4} params × 1× LR = {base_lr:.2e}")
            print(f"   Proj   : {len(proj_params):>4} params × 1× LR = {base_lr:.2e}")
            print(f"   Other  : {len(other_params):>4} params × 0.5× LR = {base_lr*0.5:.2e}")

        return self.optimizer

    def get_train_dataloader(self):
        """
        🔧 修复：覆盖 Trainer 的数据加载器创建方法，确保不会卡住
        """
        from torch.utils.data import DataLoader

        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        if self.is_world_process_zero():
            print(f"🔧 Creating train dataloader with num_workers={self.args.dataloader_num_workers}...")
        train_sampler = self._get_train_sampler()

        dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            sampler=train_sampler,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            worker_init_fn=None,
        )
        return self.accelerator.prepare(dataloader)

    def get_eval_dataloader(self, eval_dataset=None):
        """
        🔧 修复：覆盖 Trainer 的评估数据加载器创建方法
        """
        from torch.utils.data import DataLoader

        if eval_dataset is None:
            eval_dataset = self.eval_dataset

        if eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")

        eval_sampler = self._get_eval_sampler(eval_dataset)

        return DataLoader(
            eval_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            sampler=eval_sampler,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=0,  # 🔧 强制设置为 0，避免多进程问题
            pin_memory=self.args.dataloader_pin_memory,
            worker_init_fn=None,
        )

    def load_model(self, checkpoint_path):
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))) if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        self.model = self.model_cls.from_pretrained(checkpoint_path, config=self.tlmconfig, ts_config=self.tlmargs).to(device)

    def _build_model(self, args):
        """Load the model dynamically based on the configuration."""
        # 先在 CPU 上构建模型，避免 GPU 上多进程并发执行 PCA 导致 SIGSEGV
        model = self.model_cls(self.tlmconfig, ts_config=args)

        # 若模型支持 initialize_prototypes（TLM_QGTE_SPA），在移到 GPU 之前完成初始化
        # 原因：torch.pca_lowrank([151936, 896]) 在 CPU 上运行更安全，
        #       且 4 进程并发在 GPU 上同时运行该操作会导致显存压力和 SIGSEGV
        if hasattr(model, 'initialize_prototypes'):
            model.initialize_prototypes()

        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))) if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        model = model.to(device)
        return model

    def concat_np_array(self, array_list,num_samples):
        """
        对传入的列表进行 Concat 操作。

        Args:
            array_list (List[List[int]]): 每个子列表为需要 Padding 的序列。
            num_samples (int): 样本数量。
        Returns:
            np.ndarray: Padding 后的二维数组。
        """
        # 获取最大长度
        max_length = max(arr.shape[-1] for arr in array_list)

        # 初始化 Padding 后的数组，填充为 padding_idx
        padded_array = np.full((num_samples, max_length), self.padding_idx, dtype=np.int32)

        # 填充每个序列
        for i, arr in enumerate(array_list):
            padded_array[:arr.shape[0], :arr.shape[1]] = arr
        concat_array = np.stack(padded_array, axis=0)
        return concat_array

    def debug_generate(self, input_ids, query_ids,ts_values, stage, attention_mask):
        # 生成阶段
        import time
        start_time = time.time()

        # 🔧 确保所有输入都在正确的设备上
        model_device = next(self.model.parameters()).device
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.to(model_device)
        if isinstance(query_ids, torch.Tensor):
            query_ids = query_ids.to(model_device)
        if isinstance(ts_values, torch.Tensor):
            ts_values = ts_values.to(model_device)
        if isinstance(stage, torch.Tensor):
            stage = stage.to(model_device)
        if isinstance(attention_mask, torch.Tensor):
            attention_mask = attention_mask.to(model_device)

        with torch.no_grad():
            if not hasattr(self.model.config, "num_hidden_layers"):
                # Qwen2.5-0.5B 实际上有 24 层，或者直接从内部 LLM 属性里取
                self.model.config.num_hidden_layers = self.model.llm_model.config.num_hidden_layers
            output = self.model.generate(
                input_ids=input_ids,
                query_ids=query_ids,
                ts_values=ts_values,
                stage=stage,
                past_key_values=None,
                max_new_tokens=128,
                do_sample=False,
                eos_token_id=self.processor.eos_token_id,
                pad_token_id=self.processor.pad_token_id,
                attention_mask=attention_mask,
                use_cache=True,
                # 新增优化参数
                num_beams=1,                    # 贪婪搜索，最快
                temperature=1.0,                # 避免额外计算
                top_p=None,                     # 关闭nucleus sampling
                top_k=None,                     # 关闭top-k sampling
                repetition_penalty=1.0,         # 关闭重复惩罚
                length_penalty=1.0,             # 关闭长度惩罚
                no_repeat_ngram_size=0,         # 关闭n-gram重复检查
                output_scores=False,            # 不输出分数
                output_attentions=False,        # 不输出attention
                output_hidden_states=False,     # 不输出隐藏状态
                return_dict_in_generate=False,  # 简化返回格式
            )
        return output
    def generate(
        self,
        dataloader,
        description,
        prediction_loss_only=None,
        ignore_keys=None,
        metric_key_prefix="eval",
    ):
        all_predictions = []
        all_labels = []
        all_losses = []
        all_index = []

        model = self._wrap_model(self.model, training=False)
        model.eval()
        sample_num = len(dataloader.dataset)
        # forms = []
        stages = []
        with torch.no_grad():
            for step, inputs in enumerate(distributed_tqdm(dataloader, desc=description)):
                # if step==50:
                #     break

                input_ids = inputs['input_ids']
                ts_values = inputs['ts_values']
                stage = inputs['stage']
                index = inputs['index']
                query_ids = inputs['query_ids']
                attention_mask =inputs['attention_mask']
                generated_ids = self.debug_generate(input_ids,
                                                    query_ids,ts_values, stage, attention_mask)

                prediction = generated_ids.cpu().numpy()
                all_predictions.extend(prediction)
                all_labels.extend(inputs["labels"].cpu().numpy())

                # forms.extend(inputs['form'])
                stages.extend(inputs['stage'].tolist())

                all_index.extend(inputs['index'].tolist())

        filtered_preds, filtered_labels = [], []
        str_predictions = self.processor.batch_decode(all_predictions,skip_special_tokens=True)
        str_labels = self.processor.batch_decode(all_labels,skip_special_tokens=True)
        #取出assistant\n后的内容
        str_predictions = [pred.split('assistant\n')[-1] for pred in str_predictions]
        output_data = {
            "predictions": str_predictions,
            "labels": str_labels,
            "stages": stages,
            "index": all_index,
            "num_samples": sample_num
        }

        if accelerator.is_main_process:
            with open('output_result_all.json', 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=4, ensure_ascii=False)

        pred_extra = {'stages': stages}
        avg_loss = np.mean(all_losses) if all_losses else None
        return EvalLoopOutput(predictions=str_predictions, label_ids=str_labels,
                               metrics=avg_loss, num_samples=sample_num,pred_extra=pred_extra)

    @staticmethod
    def _mean_existing(metrics: Dict[str, Any], keys: List[str]) -> Optional[float]:
        values = []
        for key in keys:
            value = metrics.get(key)
            if isinstance(value, (int, float, np.floating)):
                values.append(float(value))
        return float(np.mean(values)) if values else None

    def _compute_eval_score(self, metrics: Dict[str, Any]) -> float:
        accuracy_score = self._mean_existing(metrics, [
            "stage1_keyword_accuracy",
            "stage3_option_accuracy",
            "stage3_state_accuracy",
            "stage2_exact_match_accuracy",
            "stage3_exact_match_accuracy",
        ])
        text_score = self._mean_existing(metrics, [
            "stage1_rougeL",
            "stage2_rougeL",
            "stage3_rougeL",
            "stage4_rougeL",
            "stage1_BLEU",
            "stage2_BLEU",
            "stage3_BLEU",
            "stage4_BLEU",
        ])

        if accuracy_score is not None and text_score is not None:
            return 0.7 * accuracy_score + 0.3 * text_score
        if accuracy_score is not None:
            return accuracy_score
        if text_score is not None:
            return text_score
        return 0.0


    #写一个过滤str_predictions和str_labels的函数

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix="eval",
    ):
        eval_dataset = eval_dataset or self.eval_dataset
        max_samples = int(getattr(self, 'eval_max_samples', 0) or 0)
        if max_samples > 0 and len(eval_dataset) > max_samples:
            from torch.utils.data import Subset
            indices = np.linspace(0, len(eval_dataset) - 1, max_samples, dtype=int).tolist()
            eval_dataset = Subset(eval_dataset, indices)

        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        output = self.generate(
            eval_dataloader, 'eval'
        )

        raw_metrics = self.custom_compute_metrics(output)
        raw_metrics["score"] = self._compute_eval_score(raw_metrics)
        metrics = {
            key if key.startswith(f"{metric_key_prefix}_") else f"{metric_key_prefix}_{key}": value
            for key, value in raw_metrics.items()
        }

        if accelerator.is_main_process:
            # 打印到控制台
            print(metrics)
                # 生成时间戳
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'metrics_eval_{timestamp}.txt'
            # 同时写入文件

            with open(filename, 'w', encoding='utf-8') as f:
                print(metrics, file=f)
        return metrics


    def custom_compute_metrics(self,eval_pred: EvalLoopOutput) -> Dict[str, Any]:
        """
        针对不同 stages 样本，计算相应的指标。
        参考 inference.py 中的 compute_metrics_from_results 方法。

        Args:
            eval_pred (EvalLoopOutput): 包含 predictions 和 labels，以及附加信息 pred_extra。
        Returns:
            Dict[str, Any]: 各 stage 的指标结果字典。
        """
        labels = eval_pred.label_ids
        stages = eval_pred.pred_extra['stages']

        metrics = {}

        # Stage 1: 理解感知（BLEU + ROUGE + KeyWord Accuracy）
        # 使用 stage1_question_metrics 而不是 open_question_metrics
        stage1_indices = [i for i, stage in enumerate(stages) if stage == 1]
        if stage1_indices:
            stage1_labels = [labels[i] for i in stage1_indices]
            stage1_predictions = [eval_pred.predictions[i] for i in stage1_indices]
            stage1_metrics = stage1_question_metrics(stage1_predictions, stage1_labels, self.special_id)
            metrics.update({f"stage1_{k}": v for k, v in stage1_metrics.items()})

        # Stage 2: 物理关联分析（open 类型）→ BLEU + ROUGE
        # 使用 open_question_metrics（与 inference.py 保持一致）
        stage2_indices = [i for i, stage in enumerate(stages) if stage == 2]
        if stage2_indices:
            stage2_labels = [labels[i] for i in stage2_indices]
            stage2_predictions = [eval_pred.predictions[i] for i in stage2_indices]
            stage2_metrics = open_question_metrics(stage2_predictions, stage2_labels, self.special_id)
            metrics.update({f"stage2_{k}": v for k, v in stage2_metrics.items()})

        # Stage 3: 系统推理决策（混合型）→ option_accuracy + state_accuracy + ROUGE/BLEU
        stage3_indices = [i for i, stage in enumerate(stages) if stage == 3]
        if stage3_indices:
            stage3_labels = [labels[i] for i in stage3_indices]
            stage3_predictions = [eval_pred.predictions[i] for i in stage3_indices]
            stage3_metrics = stage3_question_metrics(stage3_predictions, stage3_labels, self.special_id)
            metrics.update({f"stage3_{k}": v for k, v in stage3_metrics.items()})

        # Stage 4: 开放式问题（如果存在）
        stage4_indices = [i for i, stage in enumerate(stages) if stage == 4]
        if stage4_indices:
            stage4_labels = [labels[i] for i in stage4_indices]
            stage4_predictions = [eval_pred.predictions[i] for i in stage4_indices]
            stage4_metrics = open_question_metrics(stage4_predictions, stage4_labels, self.special_id)
            metrics.update({f"stage4_{k}": v for k, v in stage4_metrics.items()})

        return metrics

    def compute_stage_weighted_loss(self, logits, labels, stages, attention_mask=None):
        """
        修正版本 - 不需要shift，因为Dataset已经处理了
        """
        batch_size, seq_len, vocab_size = logits.shape

        # 🔧 不需要shift，直接使用
        flat_logits = logits.view(-1, vocab_size)  # [batch_size * seq_len, vocab_size]
        flat_labels = labels.view(-1)              # [batch_size * seq_len]

        # 计算基础损失（padding会被自动ignore）
        token_losses = self.base_loss_fn(flat_logits, flat_labels)  # [batch_size * seq_len]
        token_losses = token_losses.view(batch_size, seq_len)       # [batch_size, seq_len]

        # 创建有效token掩码
        valid_mask = (labels != self.padding_idx).float()  # [batch_size, seq_len]

        stages = stages.to(device=logits.device)
        stage_weights = torch.ones(batch_size, device=logits.device, dtype=token_losses.dtype)
        for stage_id, weight in self.stage_weights.items():
            stage_weights = torch.where(
                stages == int(stage_id),
                stage_weights.new_tensor(float(weight)),
                stage_weights,
            )

        valid_tokens = valid_mask.sum(dim=1).clamp_min(1.0)
        sample_losses = (token_losses * valid_mask).sum(dim=1) / valid_tokens
        return (sample_losses * stage_weights).mean()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        内存优化版本的损失计算 - 支持大模型和大数据集
        """
        try:
            # print(f"🔧 compute_loss called - input_ids shape: {inputs.get('input_ids').shape if inputs.get('input_ids') is not None else 'None'}")
            # print(f"   - query_ids shape: {inputs.get('query_ids').shape if inputs.get('query_ids') is not None else 'None'}")
            # print(f"   - ts_values shape: {inputs.get('ts_values').shape if inputs.get('ts_values') is not None else 'None'}")
            # print(f"   - stage shape: {inputs.get('stage').shape if inputs.get('stage') is not None else 'None'}")
            # print(f"   - attention_mask shape: {inputs.get('attention_mask').shape if inputs.get('attention_mask') is not None else 'None'}")
            # print(f"   - labels shape: {inputs.get('labels').shape if inputs.get('labels') is not None else 'None'}")

            # # 🔧 移除 autocast，避免死锁
            # # 前向传播
            # print("🔧 Starting forward pass...")
            model_device = next(model.parameters()).device
            # print(f"   Model device: {model_device}")

            # 🔧 确保所有输入都在正确的设备上
            # print("🔧 Moving inputs to device...")
            for key in inputs:
                if isinstance(inputs[key], torch.Tensor):
                    inputs[key] = inputs[key].to(model_device)
            # print(f"   Input device: {inputs.get('input_ids').device if inputs.get('input_ids') is not None else 'None'}")

            # print("🔧 Calling model forward...")
            outputs = model(
                input_ids=inputs.get('input_ids'),
                query_ids=inputs.get('query_ids'),
                ts_values=inputs.get('ts_values'),
                stage=inputs.get('stage'),
                attention_mask=inputs.get('attention_mask'),
                labels=inputs.get('labels')
            )
            # print("✅ Forward pass completed")

            # 获取logits
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]

            # 计算 Stage 加权 CE 损失
            loss = self.compute_stage_weighted_loss(
                logits=logits,
                labels=inputs.get('labels'),
                stages=inputs.get('stage'),
                attention_mask=inputs.get('attention_mask')
            )

            # ── 叠加 SPA 辅助损失（KL + Rec）──────────────────────────
            # 如果模型在 forward 中存储了 _spa_kl_loss / _spa_rec_loss，
            # 则将其加入总损失，使 VAE + 语义对齐分支真正参与训练。
            # 支持 DDP：从 model.module 或 model 均可读取。
            _underlying = getattr(model, 'module', model)
            _kl  = getattr(_underlying, '_spa_kl_loss',  None)
            _rec = getattr(_underlying, '_spa_rec_loss', None)
            _kl_w  = getattr(getattr(_underlying, 'config', None), 'kl_weight',  0.01)
            _rec_w = getattr(getattr(_underlying, 'config', None), 'rec_weight', 0.1)
            if _kl is not None and _kl.requires_grad:
                loss = loss + _kl_w  * _kl.to(loss.device)
            if _rec is not None and _rec.requires_grad:
                loss = loss + _rec_w * _rec.to(loss.device)

            if return_outputs:
                # 清理不必要的输出以节省内存
                if hasattr(outputs, 'past_key_values'):
                    outputs.past_key_values = None
                if hasattr(outputs, 'hidden_states'):
                    outputs.hidden_states = None
                if hasattr(outputs, 'attentions'):
                    outputs.attentions = None

                wrapped_outputs = OutputWrapper(outputs)
                wrapped_outputs.loss = loss
                return loss, wrapped_outputs

            return loss

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"⚠️ OOM detected: {e}")
                # 清理缓存
                torch.cuda.empty_cache()
                # 尝试降低精度或减小批次
                raise e
            else:
                raise e

    def get_stage_loss_statistics(self, dataloader, num_samples=100):
        """
        分析不同stage的损失分布，用于调整权重

        Args:
            dataloader: 数据加载器
            num_samples: 分析的样本数量

        Returns:
            Dict: 包含各stage损失统计信息的字典
        """
        self.model.eval()
        stage_losses = {1: [], 2: [], 3: [], 4: []}

        with torch.no_grad():
            for i, inputs in enumerate(dataloader):
                if i >= num_samples:
                    break

                # 移动到正确的设备
                for key in inputs:
                    if isinstance(inputs[key], torch.Tensor):
                        inputs[key] = inputs[key].to(self.model.device)

                # 前向传播
                outputs = self.model(**inputs)
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]

                # 计算每个样本的损失
                labels = inputs['labels']
                stages = inputs['stage']
                attention_mask = inputs.get('attention_mask')

                batch_size, seq_len, vocab_size = logits.shape
                flat_logits = logits.view(-1, vocab_size)
                flat_labels = labels.view(-1)

                token_losses = self.base_loss_fn(flat_logits, flat_labels)
                token_losses = token_losses.view(batch_size, seq_len)

                if attention_mask is not None:
                    valid_mask = attention_mask.bool()
                else:
                    valid_mask = (labels != self.padding_idx)

                masked_losses = token_losses * valid_mask.float()
                valid_token_counts = valid_mask.sum(dim=1).float()
                valid_token_counts = torch.clamp(valid_token_counts, min=1.0)
                sample_losses = masked_losses.sum(dim=1) / valid_token_counts

                # 按stage收集损失
                for j, stage in enumerate(stages):
                    stage_val = stage.item()
                    if stage_val in stage_losses:
                        stage_losses[stage_val].append(sample_losses[j].item())

        # 计算统计信息
        statistics = {}
        for stage, losses in stage_losses.items():
            if losses:
                statistics[f'stage_{stage}'] = {
                    'mean': np.mean(losses),
                    'std': np.std(losses),
                    'count': len(losses),
                    'min': np.min(losses),
                    'max': np.max(losses)
                }

        return statistics
