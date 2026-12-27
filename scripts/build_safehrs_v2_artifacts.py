#!/usr/bin/env python3
"""Build immutable train-only preprocessing and split-audit artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from audit_split_fitting import parse_bool_series, running_labels


NAME_RE = re.compile(r"(?P<month>\d{6})_(?P<local_id>\d+)\.csv$")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl_windows(path: Path) -> tuple[set[int], set[tuple[str, int]], int]:
    source_ids: set[int] = set()
    local_keys: set[tuple[str, int]] = set()
    records = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            records += 1
            source_ids.add(int(str(item["source_window_id"]).split("_")[-1]))
            match = NAME_RE.search(str(item.get("name", "")))
            if match:
                local_keys.add(
                    (match.group("month"), int(match.group("local_id")))
                )
    return source_ids, local_keys, records


def h5_source_ids(path: Path) -> set[int]:
    with h5py.File(path, "r") as handle:
        if "source_window_id" not in handle:
            return set(range(1, len(handle["seq_data"]) + 1))
        return set(np.asarray(handle["source_window_id"][:], dtype=np.int64).tolist())


def fit_scaler(train_h5: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    with h5py.File(train_h5, "r") as handle:
        data = np.asarray(handle["seq_data"][:], dtype=np.float64)
    mean = data.mean(axis=(0, 1))
    std = data.std(axis=(0, 1))
    if np.any(std < 0):
        bad = np.flatnonzero(std < 0).tolist()
        raise ValueError(f"Negative training standard deviations: channels {bad}")
    return mean, std, tuple(data.shape)


def deterministic_kmeans(
    values: np.ndarray,
    n_clusters: int,
    seed: int = 42,
    max_iter: int = 300,
    tolerance: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = [values[rng.integers(len(values))].copy()]
    while len(centers) < n_clusters:
        current = np.asarray(centers)
        distances = ((values[:, None, :] - current[None, :, :]) ** 2).sum(axis=2)
        nearest = distances.min(axis=1)
        total = nearest.sum()
        probabilities = (
            nearest / total
            if total > 0
            else np.full(len(values), 1.0 / len(values))
        )
        centers.append(values[rng.choice(len(values), p=probabilities)].copy())
    centers_array = np.asarray(centers)
    labels = np.zeros(len(values), dtype=np.int64)
    for _ in range(max_iter):
        distances = (
            (values[:, None, :] - centers_array[None, :, :]) ** 2
        ).sum(axis=2)
        labels = distances.argmin(axis=1)
        updated = centers_array.copy()
        for cluster in range(n_clusters):
            members = values[labels == cluster]
            if len(members):
                updated[cluster] = members.mean(axis=0)
        if np.max(np.abs(updated - centers_array)) <= tolerance:
            centers_array = updated
            break
        centers_array = updated
    return labels, centers_array


def build_running_proxy(
    metadata_root: Path,
    train_keys: set[tuple[str, int]],
    split_keys: dict[tuple[str, int], str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    frames: list[pd.DataFrame] = []
    for path in sorted(
        metadata_root.glob("processed_data*/master_index_physics_verified.csv")
    ):
        month = path.parent.name.replace("processed_data", "")
        frame = pd.read_csv(path)
        frame = frame.assign(
            month=month,
            split=[
                split_keys.get((month, int(window_id)), "embargo_or_unassigned")
                for window_id in frame["window_id"]
            ],
        )
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("No master_index_physics_verified.csv files found")

    combined = pd.concat(frames, ignore_index=True)
    train_mask = np.array(
        [
            (str(month), int(window_id)) in train_keys
            for month, window_id in zip(combined["month"], combined["window_id"])
        ]
    )
    train_values = combined.loc[train_mask, "vib_mean"].to_numpy(dtype=np.float64)
    if len(train_values) != len(train_keys):
        raise ValueError(
            f"Training metadata match mismatch: {len(train_values)} rows for "
            f"{len(train_keys)} train keys"
        )
    _, centers = running_labels(train_values)
    midpoint = float(sum(centers) / 2)
    frozen_running = combined["vib_mean"].to_numpy(dtype=np.float64) > midpoint
    stored_running = parse_bool_series(combined["is_running_nominal"])
    changed = frozen_running != stored_running

    diff_rows: list[dict[str, Any]] = []
    for index in np.flatnonzero(changed):
        row = combined.iloc[index]
        diff_rows.append(
            {
                "month": row["month"],
                "window_id": int(row["window_id"]),
                "split": row["split"],
                "vib_mean": float(row["vib_mean"]),
                "old_is_running_nominal": bool(stored_running[index]),
                "new_is_running_nominal": bool(frozen_running[index]),
                "reason": "global_train_only_running_proxy",
            }
        )

    split_counts: dict[str, dict[str, int | float]] = {}
    for split in ("train", "validation", "test", "embargo_or_unassigned"):
        mask = combined["split"].to_numpy() == split
        total = int(mask.sum())
        flips = int((changed & mask).sum())
        split_counts[split] = {
            "windows": total,
            "flips": flips,
            "flip_rate": flips / total if total else 0.0,
        }

    proxy = {
        "artifact_version": "safehrs_v2",
        "feature_used": "vib_mean",
        "algorithm": "exact_1d_two_means",
        "kmeans_centers": centers,
        "cluster_to_running_mapping": "higher_center_is_running",
        "decision_midpoint": midpoint,
        "number_of_training_windows": int(train_mask.sum()),
        "fit_split": "train",
        "flip_summary": split_counts,
    }
    return proxy, diff_rows


def build_filling_and_normal_mode_proxies(
    metadata_root: Path,
    train_keys: set[tuple[str, int]],
    n_clusters: int = 6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    frames: list[pd.DataFrame] = []
    for path in sorted(
        metadata_root.glob("processed_data*/master_index_physics_verified.csv")
    ):
        month = path.parent.name.replace("processed_data", "")
        frame = pd.read_csv(path).assign(month=month)
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("No master_index_physics_verified.csv files found")

    combined = pd.concat(frames, ignore_index=True)
    train_mask = np.array(
        [
            (str(month), int(window_id)) in train_keys
            for month, window_id in zip(combined["month"], combined["window_id"])
        ]
    )
    train = combined.loc[train_mask].copy()
    if len(train) != len(train_keys):
        raise ValueError(
            f"Training metadata match mismatch: {len(train)} rows for "
            f"{len(train_keys)} train keys"
        )

    slope_floor = json.loads(Path("private/station.json").read_text(encoding="utf-8"))["margins"]["slope_floor"]
    slope_quantile = float(train["tank_high_slope"].quantile(0.7))
    filling_proxy = {
        "artifact_version": "safehrs_v2",
        "feature_used": "tank_high_slope",
        "algorithm": "empirical_quantile_with_floor",
        "quantile": 0.7,
        "quantile_value": slope_quantile,
        "floor": slope_floor,
        "decision_threshold": max(slope_quantile, slope_floor),
        "number_of_training_windows": len(train),
        "fit_split": "train",
    }

    features = ["p2_mean", "tank_mean", "tank_high_slope", "tank_linearity"]
    normal_mask = train["tag"].fillna("").astype(str).str.startswith("Mode_")
    normal_train = train.loc[normal_mask, features].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0.0)
    if len(normal_train) < n_clusters:
        raise ValueError(
            f"Only {len(normal_train)} train-only normal windows for "
            f"{n_clusters} clusters"
        )
    normal_values = normal_train.to_numpy(dtype=np.float64)
    scaler_mean = normal_values.mean(axis=0)
    scaler_scale = normal_values.std(axis=0)
    scaler_scale[scaler_scale == 0] = 1.0
    scaled = (normal_values - scaler_mean) / scaler_scale
    _, centers = deterministic_kmeans(scaled, n_clusters=n_clusters, seed=42)
    normal_mode_proxy = {
        "artifact_version": "safehrs_v2",
        "features": features,
        "algorithm": "standard_scaler_then_deterministic_lloyd_kmeans",
        "n_clusters": n_clusters,
        "random_state": 42,
        "initialization": "kmeans++",
        "max_iter": 300,
        "tolerance": 1e-8,
        "scaler_mean": scaler_mean.tolist(),
        "scaler_scale": scaler_scale.tolist(),
        "cluster_centers": centers.tolist(),
        "number_of_training_normal_windows": len(normal_train),
        "normal_eligibility_source": "existing pre-Mode rule tags; refit after QA metadata correction",
        "fit_split": "train",
    }
    return filling_proxy, normal_mode_proxy


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("dataset/hydrogendatasets")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/safehrs_v2")
    )
    args = parser.parse_args()

    split_paths = {
        "train": args.root
        / "llm_dataset/merged_qa_dataset_train_purged.jsonl",
        "validation": args.root
        / "llm_dataset/merged_qa_dataset_val_purged.jsonl",
        "test": args.root / "llm_dataset/merged_qa_dataset_test_purged.jsonl",
    }
    train_h5 = args.root / "hydrogen_ts_train_purged.h5"
    val_h5 = args.root / "hydrogen_ts_val_purged.h5"
    full_h5 = args.root / "hydrogen_ts.h5"

    split_ids: dict[str, set[int]] = {}
    split_local_keys: dict[str, set[tuple[str, int]]] = {}
    split_records: dict[str, int] = {}
    split_key_lookup: dict[tuple[str, int], str] = {}
    for split, path in split_paths.items():
        ids, keys, records = load_jsonl_windows(path)
        split_ids[split] = ids
        split_local_keys[split] = keys
        split_records[split] = records
        for key in keys:
            if key in split_key_lookup:
                raise ValueError(f"Local window {key} occurs in multiple splits")
            split_key_lookup[key] = split

    overlaps = {
        "train_validation": sorted(split_ids["train"] & split_ids["validation"]),
        "train_test": sorted(split_ids["train"] & split_ids["test"]),
        "validation_test": sorted(
            split_ids["validation"] & split_ids["test"]
        ),
    }
    if any(overlaps.values()):
        raise ValueError(f"Split overlap detected: {overlaps}")

    train_h5_ids = h5_source_ids(train_h5)
    val_h5_ids = h5_source_ids(val_h5)
    full_h5_ids = h5_source_ids(full_h5)
    if train_h5_ids != split_ids["train"]:
        raise ValueError("Train H5 IDs do not exactly match train JSONL IDs")
    if val_h5_ids != split_ids["validation"]:
        raise ValueError("Validation H5 IDs do not exactly match validation JSONL IDs")
    if not set.union(*split_ids.values()).issubset(full_h5_ids):
        raise ValueError("Some split IDs are absent from the full H5")

    mean, std, train_shape = fit_scaler(train_h5)
    preprocessing = args.output / "preprocessing"
    preprocessing.mkdir(parents=True, exist_ok=True)
    np.savez(
        preprocessing / "channel_scaler.npz",
        mean=mean.astype(np.float64),
        std=std.astype(np.float64),
    )
    scaler_json = {
        "artifact_version": "safehrs_v2",
        "fit_split": "train",
        "source_h5": str(train_h5),
        "source_h5_sha256": sha256_file(train_h5),
        "shape": list(train_shape),
        "number_of_training_windows": train_shape[0],
        "number_of_training_observations_per_channel": train_shape[0]
        * train_shape[1],
        "mean": mean.tolist(),
        "std": std.tolist(),
        "constant_channels": np.flatnonzero(std == 0).tolist(),
        "normalization_epsilon": 1e-6,
    }
    write_json(preprocessing / "channel_scaler.json", scaler_json)

    running_proxy, diff_rows = build_running_proxy(
        args.root, split_local_keys["train"], split_key_lookup
    )
    write_json(preprocessing / "running_proxy.json", running_proxy)
    filling_proxy, normal_mode_proxy = build_filling_and_normal_mode_proxies(
        args.root, split_local_keys["train"]
    )
    write_json(preprocessing / "filling_proxy.json", filling_proxy)
    write_json(preprocessing / "normal_mode_proxy.json", normal_mode_proxy)

    input_hashes = {
        str(path): sha256_file(path)
        for path in [*split_paths.values(), train_h5, val_h5, full_h5]
    }
    split_verification = {
        "artifact_version": "safehrs_v2",
        "status": "pass",
        "membership_preserved": True,
        "split_unique_windows": {
            split: len(ids) for split, ids in split_ids.items()
        },
        "split_jsonl_records": split_records,
        "pairwise_overlaps": {key: len(value) for key, value in overlaps.items()},
        "train_h5_exact_match": train_h5_ids == split_ids["train"],
        "validation_h5_exact_match": val_h5_ids == split_ids["validation"],
        "all_split_ids_present_in_full_h5": set.union(
            *split_ids.values()
        ).issubset(full_h5_ids),
        "input_sha256": input_hashes,
    }
    write_json(args.output / "manifests/split_verification.json", split_verification)

    fit_manifest = {
        "artifact_version": "safehrs_v2",
        "fit_split": "train",
        "train_window_count": len(split_ids["train"]),
        "train_source_window_ids_sha256": hashlib.sha256(
            ",".join(map(str, sorted(split_ids["train"]))).encode("ascii")
        ).hexdigest(),
        "channel_scaler": "preprocessing/channel_scaler.npz",
        "running_proxy": "preprocessing/running_proxy.json",
        "filling_proxy": "preprocessing/filling_proxy.json",
        "normal_mode_proxy": "preprocessing/normal_mode_proxy.json",
        "forbidden_fit_splits": ["validation", "test"],
    }
    write_json(preprocessing / "fit_manifest.json", fit_manifest)

    diff_path = args.output / "audits/leakage_correction_diff.csv"
    diff_path.parent.mkdir(parents=True, exist_ok=True)
    with diff_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "month",
                "window_id",
                "split",
                "vib_mean",
                "old_is_running_nominal",
                "new_is_running_nominal",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(diff_rows)

    write_json(
        args.output / "dataset/dataset_version.json",
        {
            "dataset_version": "safehrs_v2",
            "split_version": "existing_purged_2808_397_760",
            "preprocessing_version": "train_only_v1",
            "pretrained_encoder_reusable": True,
        },
    )
    print(json.dumps(split_verification, ensure_ascii=False, indent=2))
    print(f"Wrote SafeHRS-v2 artifacts to {args.output}")


if __name__ == "__main__":
    main()
