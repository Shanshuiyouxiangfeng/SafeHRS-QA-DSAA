#!/usr/bin/env python3
"""Fail-fast checks before leakage-free SafeHRS-v2 training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def check(condition: bool, name: str, detail: str) -> dict[str, Any]:
    return {"name": name, "status": "pass" if condition else "fail", "detail": detail}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-root", type=Path, default=Path("artifacts/safehrs_v2")
    )
    parser.add_argument(
        "--pretrained-encoder",
        type=Path,
        default=Path("save/pretrain_ts_purged_best/model.safetensors"),
    )
    args = parser.parse_args()

    split_path = args.artifact_root / "manifests/split_verification.json"
    scaler_path = args.artifact_root / "preprocessing/channel_scaler.npz"
    scaler_json_path = args.artifact_root / "preprocessing/channel_scaler.json"
    proxy_path = args.artifact_root / "preprocessing/running_proxy.json"
    filling_proxy_path = args.artifact_root / "preprocessing/filling_proxy.json"
    normal_mode_proxy_path = (
        args.artifact_root / "preprocessing/normal_mode_proxy.json"
    )
    fit_path = args.artifact_root / "preprocessing/fit_manifest.json"
    provenance_path = args.artifact_root / "provenance/qa_provenance.jsonl"
    queue_path = args.artifact_root / "provenance/qa_regeneration_queue.jsonl"

    required = [
        split_path,
        scaler_path,
        scaler_json_path,
        proxy_path,
        filling_proxy_path,
        normal_mode_proxy_path,
        fit_path,
        provenance_path,
        queue_path,
    ]
    checks = [
        check(all(path.is_file() for path in required), "required_artifacts", str(required))
    ]

    if split_path.is_file():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        checks.append(check(split.get("status") == "pass", "split_verification", str(split)))
        checks.append(
            check(
                all(value == 0 for value in split.get("pairwise_overlaps", {}).values()),
                "split_pairwise_disjoint",
                str(split.get("pairwise_overlaps")),
            )
        )
        checks.append(
            check(
                split.get("train_h5_exact_match") is True,
                "train_h5_jsonl_exact_match",
                str(split.get("train_h5_exact_match")),
            )
        )

    if scaler_path.is_file():
        with np.load(scaler_path) as scaler:
            mean = scaler["mean"]
            std = scaler["std"]
        checks.extend(
            [
                check(mean.shape == (23,), "scaler_mean_shape", str(mean.shape)),
                check(std.shape == (23,), "scaler_std_shape", str(std.shape)),
                check(np.isfinite(mean).all(), "scaler_mean_finite", ""),
                check(np.isfinite(std).all(), "scaler_std_finite", ""),
            ]
        )

    if fit_path.is_file():
        fit = json.loads(fit_path.read_text(encoding="utf-8"))
        checks.append(check(fit.get("fit_split") == "train", "fit_split_train_only", str(fit)))
        checks.append(
            check(
                fit.get("forbidden_fit_splits") == ["validation", "test"],
                "fit_forbids_validation_test",
                str(fit.get("forbidden_fit_splits")),
            )
        )

    for name, path in [
        ("running_proxy", proxy_path),
        ("filling_proxy", filling_proxy_path),
        ("normal_mode_proxy", normal_mode_proxy_path),
    ]:
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            checks.append(
                check(
                    payload.get("fit_split") == "train",
                    f"{name}_fit_train_only",
                    str(payload.get("fit_split")),
                )
            )

    window_cut_source = Path(
        "dataset/hydrogendatasets/windowCut.py"
    ).read_text(encoding="utf-8")
    checks.extend(
        [
            check(
                "Formal processing requires frozen train-only preprocessing"
                in window_cut_source,
                "window_cut_rejects_implicit_full_data_fit",
                "",
            ),
            check(
                'frozen["normal_mode"]' in window_cut_source,
                "window_cut_applies_frozen_normal_mode_kmeans",
                "",
            ),
        ]
    )

    training_files = [
        Path("train_sft.py"),
        Path("train_sft_itformer.py"),
        Path("train_sft_spa.py"),
    ]
    for path in training_files:
        source = path.read_text(encoding="utf-8")
        checks.extend(
            [
                check(
                    "seed = args.fix_seed" in source,
                    f"{path.name}_uses_cli_seed",
                    "",
                ),
                check(
                    "require_frozen_norm=True" in source,
                    f"{path.name}_requires_frozen_norm",
                    "",
                ),
                check(
                    'default="epoch"' in source,
                    f"{path.name}_enables_validation",
                    "",
                ),
            ]
        )

    inference_source = Path("inference.py").read_text(encoding="utf-8")
    checks.append(
        check(
            "require_frozen_norm=True" in inference_source,
            "inference_requires_frozen_norm",
            "",
        )
    )

    encoder_exists = args.pretrained_encoder.is_file()
    checks.append(
        check(
            encoder_exists,
            "pretrained_encoder_exists",
            str(args.pretrained_encoder),
        )
    )
    encoder_hash = sha256_file(args.pretrained_encoder) if encoder_exists else None

    queue_items = 0
    if queue_path.is_file():
        queue_items = sum(
            1 for line in queue_path.open("r", encoding="utf-8") if line.strip()
        )
    # A non-empty queue is not a code failure, but blocks formal training.
    checks.append(
        {
            "name": "qa_regeneration_queue_empty",
            "status": "pass" if queue_items == 0 else "blocked",
            "detail": f"{queue_items} Stage-2 QA records require regeneration",
        }
    )

    failed = [item for item in checks if item["status"] == "fail"]
    blocked = [item for item in checks if item["status"] == "blocked"]
    report = {
        "status": "fail" if failed else ("blocked" if blocked else "pass"),
        "checks": checks,
        "pretrained_encoder_sha256": encoder_hash,
        "formal_training_ready": not failed and not blocked,
    }
    output = args.artifact_root / "audits/preflight_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failed:
        raise SystemExit(1)
    if blocked:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
