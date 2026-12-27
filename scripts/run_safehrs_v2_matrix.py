#!/usr/bin/env python3
"""Prepare or execute the reproducible DSAA/ITFormer three-seed matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


SEEDS = (1, 42, 2024)
MODELS = {
    "dsaa": "train_sft_spa.py",
    "itformer": "train_sft_itformer.py",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout.strip()


def environment_payload() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
    }
    try:
        import torch

        payload.update(
            {
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
                "gpu_count": torch.cuda.device_count(),
                "gpus": [
                    torch.cuda.get_device_name(index)
                    for index in range(torch.cuda.device_count())
                ],
            }
        )
    except ImportError:
        payload["torch"] = None
    return payload


def build_command(model: str, seed: int, run_dir: Path) -> list[str]:
    return [
        "accelerate",
        "launch",
        "--num_processes",
        "1",
        MODELS[model],
        "--fix_seed",
        str(seed),
        "--output_dir",
        str(run_dir / "checkpoints"),
        "--norm_stats_path",
        "artifacts/safehrs_v2/preprocessing/channel_scaler.npz",
        "--eval_strategy",
        "epoch",
        "--save_strategy",
        "epoch",
        "--load_best_model_at_end",
        "--metric_for_best_model",
        "eval_score",
        "--early_stopping_patience",
        "2",
    ]


def prepare_run(model: str, seed: int, root: Path) -> tuple[Path, list[str]]:
    run_dir = root / model / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    command = build_command(model, seed, run_dir)
    files_to_hash = [
        Path("dataset/hydrogendatasets/llm_dataset/merged_qa_dataset_train_purged.jsonl"),
        Path("dataset/hydrogendatasets/llm_dataset/merged_qa_dataset_val_purged.jsonl"),
        Path("artifacts/safehrs_v2/preprocessing/channel_scaler.npz"),
        Path("artifacts/safehrs_v2/preprocessing/running_proxy.json"),
        Path("save/pretrain_ts_purged_best/model.safetensors"),
    ]
    hashes = {
        str(path): sha256_file(path) if path.is_file() else None
        for path in files_to_hash
    }
    config = {
        "experiment_version": "safehrs_v2",
        "model": model,
        "seed": seed,
        "training_script": MODELS[model],
        "split": "existing_purged_2808_397_760",
        "normalization": "train_only_frozen",
        "checkpoint_selection_metric": "eval_score",
        "command": command,
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (run_dir / "command.txt").write_text(
        subprocess.list2cmdline(command) + "\n", encoding="utf-8"
    )
    (run_dir / "seed.txt").write_text(f"{seed}\n", encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(
        git_output("rev-parse", "HEAD") + "\n", encoding="utf-8"
    )
    (run_dir / "git_diff.patch").write_text(
        git_output("diff") + "\n", encoding="utf-8"
    )
    (run_dir / "environment.json").write_text(
        json.dumps(environment_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "dataset_hashes.json").write_text(
        json.dumps(hashes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "status": "prepared",
        "model": model,
        "seed": seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_checkpoint": None,
        "best_epoch": None,
        "best_validation_score": None,
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return run_dir, command


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--run-root", type=Path, default=Path("runs/safehrs_v2"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    preflight_path = Path("artifacts/safehrs_v2/audits/preflight_report.json")
    if args.execute:
        if not preflight_path.is_file():
            raise FileNotFoundError("Run preflight_safehrs_v2.py first")
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
        if not preflight.get("formal_training_ready"):
            raise RuntimeError(
                "Formal training is blocked by preflight; resolve all failures/blocks first"
            )

    prepared: list[dict[str, Any]] = []
    for model in args.models:
        for seed in args.seeds:
            run_dir, command = prepare_run(model, seed, args.run_root)
            prepared.append(
                {
                    "model": model,
                    "seed": seed,
                    "run_dir": str(run_dir),
                    "command": subprocess.list2cmdline(command),
                }
            )
            if args.execute:
                subprocess.run(command, check=True)
    matrix_path = args.run_root / "experiment_matrix.json"
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    matrix_path.write_text(
        json.dumps(prepared, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(prepared, ensure_ascii=False, indent=2))
    if not args.execute:
        print("Dry preparation only. Re-run with --execute after preflight passes.")


if __name__ == "__main__":
    main()
