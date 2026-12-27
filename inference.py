#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Inference and evaluation for Time-Language models."""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import gather_object
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from dataset.dataset_fixed import DataCollator, TsQaDataset
from utils.metrics import (
    extract_option_letter,
    extract_system_state,
    open_question_metrics,
    stage1_question_metrics,
    stage3_question_metrics,
)
from utils.structured_labels import extract_relation_label


class ControlledTsDataset(Dataset):
    """Apply inference-only controls while preserving QA rows and labels."""

    def __init__(self, base_dataset: TsQaDataset, mode: str, seed: int):
        self.base_dataset = base_dataset
        self.mode = mode
        self.seed = seed
        self.source_mapping: Dict[int, int] = {}
        if mode == "ts_shuffle":
            source_ids = sorted({int(row["id"]) for row in base_dataset.datas})
            if len(source_ids) < 2:
                raise ValueError("ts_shuffle requires at least two unique windows")
            randomized = np.asarray(source_ids, dtype=np.int64)
            np.random.default_rng(seed).shuffle(randomized)
            donors = np.roll(randomized, 1)
            self.source_mapping = {
                int(source): int(donor)
                for source, donor in zip(randomized, donors)
            }
            if any(source == donor for source, donor in self.source_mapping.items()):
                raise RuntimeError("Time-series shuffle produced a fixed point")

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.base_dataset[index]
        source_id = int(item["source_window_id"])
        if self.mode == "question_only":
            item["ts_values"] = torch.zeros_like(item["ts_values"])
        elif self.mode == "ts_shuffle":
            donor = self.source_mapping[source_id]
            item["ts_values"] = self.base_dataset.get_normalized_ts(donor)
        return item

    def donor_source_id(self, source_id: int) -> int | None:
        return self.source_mapping.get(int(source_id))


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model_classes(architecture: str):
    architecture = architecture.lower()
    if architecture in ("qgte_spa", "spa"):
        from models.TimeLanguageModel_QGTE_SPA import TLMConfig, TLM_QGTE_SPA as TLM
    elif architecture == "qgte":
        from models.TimeLanguageModel_QGTE import TLMConfig, TLM_QGTE as TLM
    elif architecture in ("base", "itformer"):
        from models.TimeLanguageModel import TLMConfig, TLM
    else:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. Use one of: qgte_spa, qgte, base."
        )
    return TLMConfig, TLM


def save_results(results: List[Dict[str, Any]], output_dir: str, config_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"inference_results_{config_name}_{timestamp}.json"
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    jsonl_path = os.path.join(output_dir, "predictions.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"\nInference results saved to: {filepath}")
    print(f"Structured predictions saved to: {jsonl_path}")
    return filepath


def save_metrics(metrics: Dict[str, Any], output_dir: str, config_base: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    metrics_file = os.path.join(output_dir, f"{config_base}_metrics.json")
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\nEvaluation metrics saved to: {metrics_file}")
    return metrics_file


def count_model_parameters(model) -> Dict[str, float]:
    def count_params(module) -> int:
        if module is None:
            return 0
        return sum(p.numel() for p in module.parameters())

    return {
        "llm": count_params(getattr(model, "llm_model", None)) / 1e6,
        "ts_encoder": count_params(getattr(model, "ts_encoder", None)) / 1e6,
        "itformer": count_params(getattr(model, "itformer", None)) / 1e6,
        "qgte": count_params(getattr(model, "qgte", None)) / 1e6,
        "qgte_bridge": count_params(getattr(model, "qgte_bridge", None)) / 1e6,
        "spa": count_params(getattr(model, "spa", None)) / 1e6,
        "total": count_params(model) / 1e6,
    }


def infer_llm_model_path(args) -> str:
    if getattr(args, "llm_model_path", None):
        return args.llm_model_path
    checkpoint = args.model_checkpoint
    if "0.5B" in checkpoint:
        return "LLM/Qwen2.5-0.5B-Instruct"
    if "3B" in checkpoint:
        return "LLM/Qwen2.5-3B-Instruct"
    if "7B" in checkpoint:
        return "LLM/Qwen2.5-7B-Instruct"
    return "LLM/Qwen2.5-0.5B-Instruct"


def build_tlm_config(TLMConfig, args, llm_model_path: str):
    kwargs = dict(
        llm_model_path=llm_model_path,
        freeze_ts_model=True,
        ts_pad_num=args.prefix_num,
    )
    if getattr(args, "architecture", "qgte_spa") in ("qgte_spa", "spa"):
        kwargs.update(
            spa_k_global=getattr(args, "spa_k_global", 64),
            spa_latent_dim=getattr(args, "spa_latent_dim", getattr(args, "dsaa_latent_dim", 64)),
            spa_hidden_dim=getattr(args, "spa_hidden_dim", 256),
            kl_weight=getattr(args, "kl_weight", 0.01),
            rec_weight=getattr(args, "rec_weight", 0.1),
            use_spa=getattr(args, "use_spa", True),
            use_global_proto=getattr(args, "use_global_proto", True),
            use_domain_proto=getattr(args, "use_domain_proto", True),
            use_spa_vae=getattr(args, "use_spa_vae", True),
            use_spa_residual_branch=getattr(args, "use_spa_residual_branch", True),
            use_spa_rezero=getattr(args, "use_spa_rezero", True),
        )
    return TLMConfig(**kwargs)


def build_ts_config(args, llm_model_path: str):
    class TSConfig:
        pass

    ts_config = TSConfig()
    ts_config.model = args.model
    ts_config.d_model = args.d_model
    ts_config.n_heads = args.n_heads
    ts_config.e_layers = args.e_layers
    ts_config.patch_len = args.patch_len
    ts_config.stride = args.stride
    ts_config.input_len = args.input_len
    ts_config.dropout = args.dropout
    ts_config.it_d_model = getattr(args, "it_d_model", getattr(args, "tt_d_model", 896))
    ts_config.it_n_heads = getattr(args, "it_n_heads", getattr(args, "tt_n_heads", 16))
    ts_config.it_layers = getattr(args, "it_layers", getattr(args, "tt_layers", 2))
    ts_config.it_dropout = getattr(args, "it_dropout", getattr(args, "tt_dropout", 0.1))
    ts_config.prefix_num = args.prefix_num
    ts_config.ts_pad_num = args.prefix_num
    ts_config.llm_model_path = llm_model_path
    ts_config.load_ts_encoder = getattr(args, "load_ts_encoder", None)
    ts_config.num_vars = getattr(args, "num_vars", 23)
    ts_config.use_physics_id = getattr(args, "use_physics_id", True)
    ts_config.use_topology_bias = getattr(args, "use_topology_bias", True)
    ts_config.use_positional_encoding = getattr(args, "use_positional_encoding", True)
    ts_config.use_variable_gate = getattr(args, "use_variable_gate", True)
    ts_config.use_qgte = getattr(args, "use_qgte", True)
    ts_config.use_question_guidance = getattr(args, "use_question_guidance", True)
    ts_config.use_query_self_attention = getattr(args, "use_query_self_attention", True)
    ts_config.topology_threshold = getattr(args, "topology_threshold", 2)
    ts_config.use_qgte_v2 = getattr(args, "use_qgte_v2", True)
    return ts_config


def load_config(args) -> None:
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    args.__dict__.update(config)

    # Explicit CLI path overrides are applied after YAML loading.
    for key in ("qa_path_test", "ts_path_test", "llm_model_path", "load_ts_encoder"):
        override = getattr(args, f"override_{key}", None)
        if override:
            setattr(args, key, override)


def normalize_prediction(text: str) -> str:
    return text.split("assistant\n")[-1].strip()


def flatten_gathered_results(gathered) -> List[Dict[str, Any]]:
    flattened: List[Dict[str, Any]] = []
    for item in gathered:
        if isinstance(item, list):
            flattened.extend(item)
        else:
            flattened.append(item)
    return flattened


def deduplicate_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    deduped = []
    for row in results:
        key = (row["index"], row["stage"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return sorted(deduped, key=lambda x: (x["index"], x["stage"]))


def compute_metrics_from_results(results: List[Dict[str, Any]], args) -> Dict[str, Any]:
    stage1_data = [r for r in results if r["stage"] == 1]
    stage2_data = [r for r in results if r["stage"] == 2]
    stage3_data = [r for r in results if r["stage"] == 3]
    stage4_data = [r for r in results if r["stage"] == 4]

    tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path)
    special_id = list(tokenizer.all_special_ids)
    common_punctuations = [".", ",", ":", ";", "!", "?", "(", ")", "[", "]", "{", "}", "-", "_", "\"", "'"]
    special_id.extend(tokenizer.convert_tokens_to_ids(common_punctuations))

    metrics: Dict[str, Any] = {}
    if stage1_data:
        stage1_metrics = stage1_question_metrics(
            [r["prediction"] for r in stage1_data],
            [r["label"] for r in stage1_data],
            special_id,
        )
        metrics.update({f"stage1_{k}": v for k, v in stage1_metrics.items()})
    if stage2_data:
        stage2_metrics = open_question_metrics(
            [r["prediction"] for r in stage2_data],
            [r["label"] for r in stage2_data],
            special_id,
        )
        metrics.update({f"stage2_{k}": v for k, v in stage2_metrics.items()})
    if stage3_data:
        stage3_metrics = stage3_question_metrics(
            [r["prediction"] for r in stage3_data],
            [r["label"] for r in stage3_data],
            special_id,
        )
        metrics.update({f"stage3_{k}": v for k, v in stage3_metrics.items()})
    if stage4_data:
        stage4_metrics = open_question_metrics(
            [r["prediction"] for r in stage4_data],
            [r["label"] for r in stage4_data],
            special_id,
        )
        metrics.update({f"stage4_{k}": v for k, v in stage4_metrics.items()})
    return metrics


def print_metrics(metrics: Dict[str, Any]) -> None:
    print("\nEvaluation results:")
    for stage in [1, 2, 3, 4]:
        stage_metrics = {
            k.replace(f"stage{stage}_", ""): v
            for k, v in metrics.items()
            if k.startswith(f"stage{stage}_")
        }
        if not stage_metrics:
            continue
        print(f"\nStage {stage} metrics:")
        for metric, value in stage_metrics.items():
            if isinstance(value, (int, float, np.floating)):
                print(f"   {metric}: {value:.4f}")
            else:
                print(f"   {metric}: {value}")


def main_inference(args) -> None:
    load_config(args)
    set_seed(args.seed)
    accelerator = Accelerator()

    if not os.path.exists(args.model_checkpoint):
        raise FileNotFoundError(f"Model checkpoint not found: {args.model_checkpoint}")

    TLMConfig, TLM = load_model_classes(getattr(args, "architecture", "qgte_spa"))
    llm_model_path = infer_llm_model_path(args)
    args.llm_model_path = llm_model_path
    tlm_config = build_tlm_config(TLMConfig, args, llm_model_path)
    ts_config = build_ts_config(args, llm_model_path)

    if accelerator.is_main_process:
        print("Starting inference")
        print(f"Config: {args.config}")
        print(f"Architecture: {args.architecture}")
        print(f"Checkpoint: {args.model_checkpoint}")
        print(f"LLM: {llm_model_path}")
        print(f"QA split: {args.qa_path_test}")
        print(f"TS H5: {args.ts_path_test}")
        print(f"Output dir: {args.output_dir}")

    model = TLM.from_pretrained(args.model_checkpoint, config=tlm_config, ts_config=ts_config)

    if accelerator.is_main_process:
        param_counts = count_model_parameters(model)
        print("\nModel parameter counts (M):")
        for key in ["llm", "ts_encoder", "itformer", "qgte", "qgte_bridge", "spa", "total"]:
            print(f"   {key}: {param_counts[key]:.2f}")

    if os.path.exists(os.path.join(args.model_checkpoint, "tokenizer.json")):
        tokenizer = AutoTokenizer.from_pretrained(args.model_checkpoint)
    else:
        tokenizer = model.tokenizer
    tokenizer.padding_side = "left"
    if "<|image_pad|>" not in tokenizer.get_vocab():
        tokenizer.add_tokens(["<|image_pad|>"])
        model.llm_model.resize_token_embeddings(len(tokenizer))

    model = accelerator.prepare(model)
    model.eval()
    raw_model = accelerator.unwrap_model(model)

    class SimpleConfig:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    dataset_config = SimpleConfig(ts_pad_num=args.prefix_num)
    base_test_dataset = TsQaDataset(
        args.ts_path_test,
        args.qa_path_test,
        tokenizer,
        tokenizer,
        dataset_config,
        norm_stats_path=args.norm_stats_path,
        require_frozen_norm=True,
    )
    test_dataset: Dataset = base_test_dataset
    control_dataset = None
    if args.control != "none":
        control_dataset = ControlledTsDataset(
            base_test_dataset, mode=args.control, seed=args.control_seed
        )
        test_dataset = control_dataset
        if accelerator.is_main_process:
            os.makedirs(args.output_dir, exist_ok=True)
            manifest = {
                "control": args.control,
                "control_seed": args.control_seed,
                "normalization": "train_only_frozen",
                "question_only_value": (
                    "zero_in_normalized_space"
                    if args.control == "question_only"
                    else None
                ),
                "source_window_mapping": [
                    {
                        "original_source_window_id": source,
                        "shuffled_source_window_id": donor,
                    }
                    for source, donor in sorted(
                        control_dataset.source_mapping.items()
                    )
                ],
            }
            with open(
                os.path.join(args.output_dir, "control_manifest.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(manifest, handle, ensure_ascii=False, indent=2)
    data_collator = DataCollator(tokenizer=tokenizer)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        num_workers=args.num_workers,
        pin_memory=getattr(args, "dataloader_pin_memory", True),
    )
    test_loader = accelerator.prepare(test_loader)

    if accelerator.is_main_process:
        print(f"Test samples: {len(test_dataset)}")
        print(f"Batch size per process: {args.batch_size}")
        print(f"Batches per process: {len(test_loader)}")

    results: List[Dict[str, Any]] = []
    with torch.no_grad():
        iterator = tqdm(test_loader, desc="Inference") if accelerator.is_main_process else test_loader
        for batch in iterator:
            generated_ids = raw_model.generate(
                input_ids=batch["input_ids"],
                query_ids=batch["query_ids"],
                ts_values=batch["ts_values"],
                stage=batch["stage"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
                num_beams=1,
                temperature=1.0,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                length_penalty=1.0,
                no_repeat_ngram_size=0,
                output_scores=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict_in_generate=False,
            )
            predictions = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            labels = tokenizer.batch_decode(batch["labels"], skip_special_tokens=True)
            inputs = tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True)

            for i, pred in enumerate(predictions):
                prediction = normalize_prediction(pred)
                label = labels[i].strip()
                results.append(
                    {
                        "index": int(batch["index"][i].item()),
                        "qa_id": (
                            f"{int(batch['qa_record_id'][i].item())}:"
                            f"{int(batch['stage'][i].item())}"
                        ),
                        "source_window_id": str(
                            int(batch["source_window_id"][i].item())
                        ),
                        "task": {
                            1: "SP",
                            2: "PR",
                            3: "RD",
                        }.get(int(batch["stage"][i].item()), "unknown"),
                        "stage": int(batch["stage"][i].item()),
                        "input": inputs[i],
                        "reference_text": label,
                        "generated_text": prediction,
                        "prediction": prediction,
                        "label": label,
                        "control": args.control,
                        "control_seed": args.control_seed,
                        "control_source_window_id": (
                            control_dataset.donor_source_id(
                                int(batch["source_window_id"][i].item())
                            )
                            if control_dataset is not None
                            else None
                        ),
                        "canonical_relation": extract_relation_label(label),
                        "predicted_relation": extract_relation_label(prediction),
                        "relation_extraction_status": (
                            "valid"
                            if extract_relation_label(prediction) is not None
                            else "invalid"
                        ),
                        "canonical_option": extract_option_letter(label),
                        "predicted_option": extract_option_letter(prediction),
                        "option_extraction_status": (
                            "valid"
                            if extract_option_letter(prediction) is not None
                            else "invalid"
                        ),
                        "canonical_state": extract_system_state(label),
                        "predicted_state": extract_system_state(prediction),
                        "state_extraction_status": (
                            "valid"
                            if extract_system_state(prediction) is not None
                            else "invalid"
                        ),
                        "is_correct": prediction == label,
                    }
                )

    if accelerator.num_processes > 1:
        gathered = gather_object(results)
        all_results = deduplicate_results(flatten_gathered_results(gathered)) if accelerator.is_main_process else []
    else:
        all_results = deduplicate_results(results)

    if accelerator.is_main_process:
        print(f"\nCalculating metrics on {len(all_results)} samples")
        metrics = compute_metrics_from_results(all_results, args)
        print_metrics(metrics)
        config_base = os.path.basename(args.config).split(".yaml")[0]
        save_results(all_results, args.output_dir, config_base)
        save_metrics(metrics, args.output_dir, config_base)


def parse_args():
    parser = argparse.ArgumentParser(description="TLM inference")
    parser.add_argument("--config", type=str, default="yaml/hyinfer.yaml")
    parser.add_argument("--output_dir", type=str, default="inference_results")
    parser.add_argument("--model_checkpoint", type=str, required=True)
    parser.add_argument("--architecture", type=str, default="qgte_spa", choices=["qgte_spa", "spa", "qgte", "base", "itformer"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--qa_path_test", dest="override_qa_path_test", type=str, default=None)
    parser.add_argument("--ts_path_test", dest="override_ts_path_test", type=str, default=None)
    parser.add_argument("--llm_model_path", dest="override_llm_model_path", type=str, default=None)
    parser.add_argument("--load_ts_encoder", dest="override_load_ts_encoder", type=str, default=None)
    parser.add_argument("--norm_stats_path", dest="override_norm_stats_path", type=str, default=None)
    parser.add_argument("--measure_inference_efficiency", action="store_true", default=False)
    parser.add_argument(
        "--control",
        choices=["none", "question_only", "ts_shuffle"],
        default="none",
    )
    parser.add_argument("--control_seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    main_inference(parse_args())
