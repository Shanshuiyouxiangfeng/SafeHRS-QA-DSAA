#!/usr/bin/env python3
"""Audit split leakage in K-means running labels and H5 normalization.

The script is read-only with respect to source datasets. It reproduces the
current per-month full-data K-means fit, compares it with a train-only fit, and
compares full-H5 z-score statistics with train-window-only statistics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd


MONTH_RE = re.compile(r"processed_data(\d{6})$")
NAME_RE = re.compile(r"(?P<month>\d{6})_(?P<local_id>\d+)\.csv$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit K-means label flips and train-only normalization differences."
    )
    parser.add_argument(
        "--metadata-root",
        type=Path,
        default=Path("dataset/hydrogendatasets"),
        help="Directory containing processed_dataYYYYMM folders.",
    )
    parser.add_argument(
        "--h5",
        type=Path,
        default=Path("dataset/hydrogendatasets/hydrogen_ts.h5"),
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path(
            "dataset/hydrogendatasets/llm_dataset/"
            "merged_qa_dataset_train_purged.jsonl"
        ),
    )
    parser.add_argument(
        "--val-jsonl",
        type=Path,
        default=Path(
            "dataset/hydrogendatasets/llm_dataset/"
            "merged_qa_dataset_val_purged.jsonl"
        ),
    )
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        default=Path(
            "dataset/hydrogendatasets/llm_dataset/"
            "merged_qa_dataset_test_purged.jsonl"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("audit_results/split_fitting"),
    )
    parser.add_argument(
        "--z-chunk-size",
        type=int,
        default=256,
        help="H5 windows processed per chunk for normalized-value differences.",
    )
    return parser.parse_args()


def load_split(path: Path, split: str) -> tuple[set[int], dict[tuple[str, int], str]]:
    source_ids: set[int] = set()
    named_keys: dict[tuple[str, int], str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            source_id = int(str(record["source_window_id"]).split("_")[-1])
            source_ids.add(source_id)
            match = NAME_RE.search(str(record.get("name", "")))
            if match:
                key = (match.group("month"), int(match.group("local_id")))
                previous = named_keys.get(key)
                if previous is not None and previous != split:
                    raise ValueError(f"Window {key} appears in both {previous} and {split}")
                named_keys[key] = split
    return source_ids, named_keys


def discover_metadata(root: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for path in root.glob("processed_data*/master_index_physics_verified.csv"):
        match = MONTH_RE.search(path.parent.name)
        if match:
            found.append((match.group(1), path))
    if not found:
        raise FileNotFoundError(f"No master_index_physics_verified.csv under {root}")
    return sorted(found)


def running_labels(values: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Return the globally optimal one-dimensional two-means partition.

    In one dimension, an optimal two-cluster K-means solution is separated by
    one boundary in sorted order. Checking all boundaries is deterministic and
    avoids platform-specific sklearn/OpenMP behavior.
    """
    values_1d = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(values_1d) < 2:
        raise ValueError("At least two values are required for two-means")
    if not np.isfinite(values_1d).all():
        raise ValueError("vib_mean contains NaN or infinite values")
    order = np.argsort(values_1d, kind="stable")
    sorted_values = values_1d[order]
    prefix = np.cumsum(sorted_values)
    prefix_sq = np.cumsum(np.square(sorted_values))
    left_n = np.arange(1, len(values_1d), dtype=np.float64)
    right_n = len(values_1d) - left_n
    left_sum = prefix[:-1]
    right_sum = prefix[-1] - left_sum
    left_sq = prefix_sq[:-1]
    right_sq = prefix_sq[-1] - left_sq
    sse = (
        left_sq - np.square(left_sum) / left_n
        + right_sq - np.square(right_sum) / right_n
    )
    # Do not split identical adjacent values.
    sse[sorted_values[:-1] == sorted_values[1:]] = np.inf
    if not np.isfinite(sse).any():
        raise ValueError("All vib_mean values are identical; two clusters are undefined")
    split_at = int(np.argmin(sse)) + 1
    low_center = float(sorted_values[:split_at].mean())
    high_center = float(sorted_values[split_at:].mean())
    midpoint = (low_center + high_center) / 2
    return values_1d > midpoint, [low_center, high_center]


def parse_bool_series(series: pd.Series) -> np.ndarray:
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }
    parsed = series.astype(str).str.strip().str.lower().map(mapping)
    if parsed.isna().any():
        bad = series[parsed.isna()].head().tolist()
        raise ValueError(f"Invalid is_running_nominal values: {bad}")
    return parsed.to_numpy(dtype=bool)


def safe_rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def audit_kmeans(
    metadata: list[tuple[str, Path]],
    split_by_key: dict[tuple[str, int], str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_month: dict[str, Any] = {}
    flip_rows: list[dict[str, Any]] = []
    aggregate = defaultdict(lambda: Counter(total=0, flips=0))
    combined_parts: list[pd.DataFrame] = []

    for month, path in metadata:
        frame = pd.read_csv(path)
        required = {"window_id", "vib_mean"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")

        split_names = np.array(
            [split_by_key.get((month, int(wid)), "unassigned") for wid in frame["window_id"]],
            dtype=object,
        )
        combined_parts.append(
            pd.DataFrame(
                {
                    "month": month,
                    "window_id": frame["window_id"].astype(int),
                    "vib_mean": frame["vib_mean"].astype(float),
                    "split": split_names,
                    "stored_running": (
                        parse_bool_series(frame["is_running_nominal"])
                        if "is_running_nominal" in frame.columns
                        else running_labels(frame["vib_mean"].to_numpy())[0]
                    ),
                }
            )
        )
        train_mask = split_names == "train"
        if train_mask.sum() < 2:
            per_month[month] = {
                "status": "not_auditable",
                "reason": "fewer than two training windows in this month",
                "counts": dict(Counter(split_names)),
            }
            continue

        recomputed_full_labels, full_centers = running_labels(frame["vib_mean"].to_numpy())
        if "is_running_nominal" in frame.columns:
            full_labels = parse_bool_series(frame["is_running_nominal"])
            stored_vs_recomputed = int((full_labels != recomputed_full_labels).sum())
        else:
            full_labels = recomputed_full_labels
            stored_vs_recomputed = None
        train_values = frame.loc[train_mask, "vib_mean"].to_numpy()
        _, train_centers = running_labels(train_values)
        train_midpoint = sum(train_centers) / 2
        train_labels = frame["vib_mean"].to_numpy(dtype=np.float64) > train_midpoint
        flips = full_labels != train_labels

        split_stats: dict[str, Any] = {}
        for split in ("train", "validation", "test", "unassigned"):
            mask = split_names == split
            total = int(mask.sum())
            changed = int((flips & mask).sum())
            if total:
                split_stats[split] = {
                    "windows": total,
                    "flips": changed,
                    "flip_rate": safe_rate(changed, total),
                }
                aggregate[split].update(total=total, flips=changed)

        for row_idx in np.flatnonzero(flips):
            flip_rows.append(
                {
                    "month": month,
                    "window_id": int(frame.iloc[row_idx]["window_id"]),
                    "split": str(split_names[row_idx]),
                    "vib_mean": float(frame.iloc[row_idx]["vib_mean"]),
                    "full_fit_running": bool(full_labels[row_idx]),
                    "train_fit_running": bool(train_labels[row_idx]),
                }
            )

        per_month[month] = {
            "status": "ok",
            "full_fit_centers": full_centers,
            "train_fit_centers": train_centers,
            "full_fit_midpoint": sum(full_centers) / 2,
            "train_fit_midpoint": train_midpoint,
            "stored_label_disagreements_with_exact_full_two_means": stored_vs_recomputed,
            "splits": split_stats,
        }

    aggregate_json = {
        split: {
            "windows": counts["total"],
            "flips": counts["flips"],
            "flip_rate": safe_rate(counts["flips"], counts["total"]),
        }
        for split, counts in aggregate.items()
    }

    combined = pd.concat(combined_parts, ignore_index=True)
    global_train = combined.loc[combined["split"] == "train", "vib_mean"].to_numpy()
    _, global_train_centers = running_labels(global_train)
    global_midpoint = sum(global_train_centers) / 2
    global_train_labels = combined["vib_mean"].to_numpy() > global_midpoint
    global_flips = global_train_labels != combined["stored_running"].to_numpy()
    global_splits: dict[str, Any] = {}
    for split in ("train", "validation", "test", "unassigned"):
        mask = combined["split"].to_numpy() == split
        total = int(mask.sum())
        changed = int((global_flips & mask).sum())
        global_splits[split] = {
            "windows": total,
            "flips": changed,
            "flip_rate": safe_rate(changed, total),
        }

    global_by_month: dict[str, Any] = {}
    for month in sorted(combined["month"].unique()):
        mask = combined["month"].to_numpy() == month
        total = int(mask.sum())
        changed = int((global_flips & mask).sum())
        global_by_month[month] = {
            "windows": total,
            "flips": changed,
            "flip_rate": safe_rate(changed, total),
        }

    for row_idx in np.flatnonzero(global_flips):
        row = combined.iloc[row_idx]
        flip_rows.append(
            {
                "fit_scope": "global_train_frozen",
                "month": row["month"],
                "window_id": int(row["window_id"]),
                "split": row["split"],
                "vib_mean": float(row["vib_mean"]),
                "full_fit_running": bool(row["stored_running"]),
                "train_fit_running": bool(global_train_labels[row_idx]),
            }
        )

    # Mark earlier rows so the CSV distinguishes per-month and global audits.
    for row in flip_rows:
        row.setdefault("fit_scope", "per_month_train")

    return {
        "global_train_frozen": {
            "train_fit_centers": global_train_centers,
            "train_fit_midpoint": global_midpoint,
            "splits": global_splits,
            "months": global_by_month,
        },
        "per_month_diagnostic": per_month,
        "per_month_aggregate": aggregate_json,
    }, flip_rows


def combine_mean_std(
    count: int,
    total: np.ndarray,
    total_sq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = total / count
    variance = np.maximum(total_sq / count - np.square(mean), 0.0)
    return mean, np.sqrt(variance)


def audit_normalization(
    h5_path: Path,
    train_source_ids: set[int],
    chunk_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with h5py.File(h5_path, "r") as handle:
        data = handle["seq_data"]
        n_windows, seq_len, n_channels = data.shape
        if "source_window_id" in handle:
            h5_ids = np.asarray(handle["source_window_id"][:], dtype=np.int64)
        else:
            h5_ids = np.arange(1, n_windows + 1, dtype=np.int64)
        if len(h5_ids) != n_windows or len(set(h5_ids.tolist())) != n_windows:
            raise ValueError("H5 source_window_id must be unique and align with seq_data")

        train_indices = np.flatnonzero(np.isin(h5_ids, list(train_source_ids)))
        missing_train = sorted(train_source_ids - set(h5_ids.tolist()))
        if missing_train:
            raise ValueError(
                f"{len(missing_train)} train source IDs are absent from H5; "
                f"first IDs: {missing_train[:10]}"
            )
        if not len(train_indices):
            raise ValueError("No training windows matched the H5 source_window_id dataset")

        full_count = n_windows * seq_len
        train_count = len(train_indices) * seq_len
        full_sum = np.zeros(n_channels, dtype=np.float64)
        full_sq = np.zeros(n_channels, dtype=np.float64)
        for start in range(0, n_windows, chunk_size):
            chunk = np.asarray(data[start : start + chunk_size], dtype=np.float64)
            full_sum += chunk.sum(axis=(0, 1))
            full_sq += np.square(chunk).sum(axis=(0, 1))

        train_sum = np.zeros(n_channels, dtype=np.float64)
        train_sq = np.zeros(n_channels, dtype=np.float64)
        for start in range(0, len(train_indices), chunk_size):
            # h5py requires increasing indices.
            idx = np.sort(train_indices[start : start + chunk_size])
            chunk = np.asarray(data[idx], dtype=np.float64)
            train_sum += chunk.sum(axis=(0, 1))
            train_sq += np.square(chunk).sum(axis=(0, 1))

        full_mean, full_std = combine_mean_std(full_count, full_sum, full_sq)
        train_mean, train_std = combine_mean_std(train_count, train_sum, train_sq)
        eps = 1e-6
        mean_abs_delta = np.abs(train_mean - full_mean)
        std_abs_delta = np.abs(train_std - full_std)
        std_relative_delta = std_abs_delta / np.maximum(np.abs(full_std), eps)

        squared_z_delta_sum = np.zeros(n_channels, dtype=np.float64)
        max_abs_z_delta = np.zeros(n_channels, dtype=np.float64)
        for start in range(0, n_windows, chunk_size):
            chunk = np.asarray(data[start : start + chunk_size], dtype=np.float64)
            z_full = (chunk - full_mean) / (full_std + eps)
            z_train = (chunk - train_mean) / (train_std + eps)
            delta = z_train - z_full
            squared_z_delta_sum += np.square(delta).sum(axis=(0, 1))
            max_abs_z_delta = np.maximum(
                max_abs_z_delta, np.max(np.abs(delta), axis=(0, 1))
            )
        rms_z_delta = np.sqrt(squared_z_delta_sum / full_count)

    channels = []
    for channel in range(n_channels):
        channels.append(
            {
                "channel": channel,
                "full_mean": float(full_mean[channel]),
                "train_mean": float(train_mean[channel]),
                "mean_abs_delta": float(mean_abs_delta[channel]),
                "full_std": float(full_std[channel]),
                "train_std": float(train_std[channel]),
                "std_abs_delta": float(std_abs_delta[channel]),
                "std_relative_delta": float(std_relative_delta[channel]),
                "rms_z_delta": float(rms_z_delta[channel]),
                "max_abs_z_delta": float(max_abs_z_delta[channel]),
            }
        )

    summary = {
        "h5_windows": n_windows,
        "train_windows": len(train_indices),
        "validation_or_test_windows": n_windows - len(train_indices),
        "max_mean_abs_delta": float(mean_abs_delta.max()),
        "max_std_relative_delta": float(std_relative_delta.max()),
        "max_channel_rms_z_delta": float(rms_z_delta.max()),
        "overall_rms_z_delta": float(math.sqrt(np.mean(np.square(rms_z_delta)))),
        "max_abs_z_delta": float(max_abs_z_delta.max()),
    }
    return summary, channels


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    split_paths = {
        "train": args.train_jsonl,
        "validation": args.val_jsonl,
        "test": args.test_jsonl,
    }
    split_ids: dict[str, set[int]] = {}
    split_by_key: dict[tuple[str, int], str] = {}
    for split, path in split_paths.items():
        ids, keys = load_split(path, split)
        split_ids[split] = ids
        overlap = set(split_by_key).intersection(keys)
        if overlap:
            raise ValueError(f"{len(overlap)} named windows occur in multiple splits")
        split_by_key.update(keys)

    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = split_ids[left] & split_ids[right]
        if overlap:
            raise ValueError(f"{left}/{right} overlap: {sorted(overlap)[:10]}")

    metadata = discover_metadata(args.metadata_root)
    kmeans_report, flip_rows = audit_kmeans(metadata, split_by_key)
    norm_summary, norm_channels = audit_normalization(
        args.h5, split_ids["train"], args.z_chunk_size
    )

    report = {
        "inputs": {
            "metadata_root": str(args.metadata_root),
            "h5": str(args.h5),
            **{f"{split}_jsonl": str(path) for split, path in split_paths.items()},
        },
        "split_unique_window_counts": {
            split: len(ids) for split, ids in split_ids.items()
        },
        "kmeans_running_label_audit": kmeans_report,
        "normalization_audit": norm_summary,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(
        args.output_dir / "kmeans_flipped_windows.csv",
        flip_rows,
        [
            "fit_scope",
            "month",
            "window_id",
            "split",
            "vib_mean",
            "full_fit_running",
            "train_fit_running",
        ],
    )
    write_csv(
        args.output_dir / "normalization_by_channel.csv",
        norm_channels,
        list(norm_channels[0]),
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nWrote audit files to: {args.output_dir}")


if __name__ == "__main__":
    main()
