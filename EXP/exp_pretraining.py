#!/usr/bin/env python
# -*- coding:utf-8 _*-
import importlib
import inspect
import torch
from transformers import Trainer, TrainingArguments


class Exp_Pretrain(Trainer):
    def __init__(self, args, train_dataset, data_collator=None, eval_dataset=None):
        model = self._build_model(args)

        eval_strategy = getattr(args, 'eval_strategy', 'steps' if eval_dataset else 'no')
        if eval_dataset is None:
            eval_strategy = 'no'

        training_kwargs = dict(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            logging_dir=args.output_dir,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            save_strategy=getattr(args, 'save_strategy', 'steps'),
            save_total_limit=args.save_total_limit,
            num_train_epochs=args.num_train_epochs,
            report_to=args.report_to,
            load_best_model_at_end=bool(getattr(args, 'load_best_model_at_end', False) and eval_dataset is not None),
            metric_for_best_model=getattr(args, 'metric_for_best_model', 'eval_loss'),
            greater_is_better=getattr(args, 'greater_is_better', False),
        )
        if eval_strategy != 'no':
            training_kwargs['eval_steps'] = args.eval_steps

        ta_params = inspect.signature(TrainingArguments.__init__).parameters
        if 'eval_strategy' in ta_params:
            training_kwargs['eval_strategy'] = eval_strategy
        else:
            training_kwargs['evaluation_strategy'] = eval_strategy

        training_args = TrainingArguments(**training_kwargs)

        super().__init__(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )

    def _build_model(self, args):
        module = importlib.import_module('models.' + args.model)
        return module.Model(args).cuda()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss if hasattr(outputs, 'loss') else outputs['loss']
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
            loss = loss.mean().detach()

        if prediction_loss_only:
            return loss, None, None

        logits = outputs.logits if hasattr(outputs, 'logits') else outputs.get('logits')
        if logits is not None:
            logits = logits.detach()
        return loss, logits, None
