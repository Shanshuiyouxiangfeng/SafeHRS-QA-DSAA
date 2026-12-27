#!/usr/bin/env python3
"""Create train/validation/test splits with an embargo for overlapping windows.

The current hydrogen windows use seq_len=128 and stride=64, so adjacent windows
share 50% of their samples. This script preserves the existing test set, splits
validation from the old training pool, and removes boundary windows that overlap
across train/val/test.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class WindowKey:
    segment: str
    local_id: int


@dataclass
class SplitResult:
    train_records: list[dict]
    val_records: list[dict]
    test_records: list[dict]
    removed_for_val: list[WindowKey]
    removed_for_test: list[WindowKey]


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_window_key(record: dict) -> WindowKey:
    """Return a segment-local key for physical overlap checks.

    Merged records use names such as ``200004_246.csv``. Standalone records use
    names such as ``820.csv``. The segment prevents false overlap between the
    last window of one month and the first window of the next.
    """
    name = str(record.get("name", "")).strip()
    stem = Path(name).stem if name else ""

    if "_" in stem:
        segment, local = stem.rsplit("_", 1)
        try:
            return WindowKey(segment=segment, local_id=int(local))
        except ValueError:
            pass

    raw_id = record.get("source_window_id", record.get("id"))
    if raw_id is None:
        raise ValueError(f"Record has no source_window_id or id: {record}")
    return WindowKey(segment="default", local_id=int(str(raw_id).split("_")[-1]))


def order_value(record: dict) -> tuple[int, int]:
    """Stable chronological order used for split boundaries."""
    key = parse_window_key(record)
    source_id = int(str(record.get("source_window_id", key.local_id)).split("_")[-1])
    return source_id, key.local_id


def group_by_window(records: Iterable[dict]) -> dict[WindowKey, list[dict]]:
    groups: dict[WindowKey, list[dict]] = defaultdict(list)
    for rec in records:
        groups[parse_window_key(rec)].append(rec)
    return dict(groups)


def sorted_keys(groups: dict[WindowKey, list[dict]]) -> list[WindowKey]:
    return sorted(groups, key=lambda key: order_value(groups[key][0]))


def embargo_radius(seq_len: int, stride: int) -> int:
    if seq_len <= 0 or stride <= 0:
        raise ValueError("seq_len and stride must be positive")
    return max(0, math.ceil(seq_len / stride) - 1)


def overlapping_keys(anchor_keys: Iterable[WindowKey], radius: int) -> set[WindowKey]:
    overlaps: set[WindowKey] = set()
    for key in anchor_keys:
        for offset in range(-radius, radius + 1):
            overlaps.add(WindowKey(key.segment, key.local_id + offset))
    return overlaps


def verify_no_overlap(
    split_a: dict[WindowKey, list[dict]],
    split_b: dict[WindowKey, list[dict]],
    radius: int,
) -> list[tuple[WindowKey, WindowKey]]:
    problems: list[tuple[WindowKey, WindowKey]] = []
    for a_key in split_a:
        for b_key in split_b:
            if a_key.segment == b_key.segment and abs(a_key.local_id - b_key.local_id) <= radius:
                problems.append((a_key, b_key))
    return problems


def create_preserve_test_split(
    train_records: list[dict],
    test_records: list[dict],
    val_ratio_total: float,
    seq_len: int,
    stride: int,
    seed: int,
) -> SplitResult:
    radius = embargo_radius(seq_len, stride)
    train_pool = group_by_window(train_records)
    test_groups = group_by_window(test_records)

    test_overlap_zone = overlapping_keys(test_groups.keys(), radius)
    removed_for_test = sorted([key for key in train_pool if key in test_overlap_zone], key=lambda k: (k.segment, k.local_id))
    for key in removed_for_test:
        train_pool.pop(key, None)

    total_window_count = len(train_pool) + len(test_groups) + len(removed_for_test)
    target_val_windows = max(1, round(total_window_count * val_ratio_total))

    pool_keys = sorted_keys(train_pool)
    if target_val_windows >= len(pool_keys):
        raise ValueError("Validation target is too large for the remaining training pool")

    val_keys = pool_keys[-target_val_windows:]
    train_keys = pool_keys[:-target_val_windows]

    val_overlap_zone = overlapping_keys(val_keys, radius)
    train_key_set = set(train_keys)
    removed_for_val = sorted([key for key in train_key_set if key in val_overlap_zone], key=lambda k: (k.segment, k.local_id))
    train_keys = [key for key in train_keys if key not in set(removed_for_val)]

    rng = random.Random(seed)
    new_train = [rec for key in train_keys for rec in train_pool[key]]
    new_val = [rec for key in val_keys for rec in train_pool[key]]
    new_test = list(test_records)
    rng.shuffle(new_train)
    rng.shuffle(new_val)

    train_groups = group_by_window(new_train)
    val_groups = group_by_window(new_val)
    test_groups = group_by_window(new_test)
    problems = (
        verify_no_overlap(train_groups, val_groups, radius)
        + verify_no_overlap(train_groups, test_groups, radius)
        + verify_no_overlap(val_groups, test_groups, radius)
    )
    if problems:
        preview = ", ".join(f"{a}->{b}" for a, b in problems[:5])
        raise RuntimeError(f"Embargo verification failed: {preview}")

    return SplitResult(
        train_records=new_train,
        val_records=new_val,
        test_records=new_test,
        removed_for_val=removed_for_val,
        removed_for_test=removed_for_test,
    )


def default_output_paths(train_path: Path) -> tuple[Path, Path, Path, Path]:
    stem = train_path.name
    if stem.endswith("_train.jsonl"):
        prefix = stem[: -len("_train.jsonl")]
    else:
        prefix = train_path.stem
    base = train_path.parent / f"{prefix}_purged"
    return (
        train_path.parent / f"{prefix}_train_purged.jsonl",
        train_path.parent / f"{prefix}_val_purged.jsonl",
        train_path.parent / f"{prefix}_test_purged.jsonl",
        train_path.parent / f"{prefix}_purged_split_manifest.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create purged train/val/test JSONL splits.")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--val-ratio-total", type=float, default=0.10)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-train", type=Path)
    parser.add_argument("--output-val", type=Path)
    parser.add_argument("--output-test", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    train_records = load_jsonl(args.train_jsonl)
    test_records = load_jsonl(args.test_jsonl)
    result = create_preserve_test_split(
        train_records=train_records,
        test_records=test_records,
        val_ratio_total=args.val_ratio_total,
        seq_len=args.seq_len,
        stride=args.stride,
        seed=args.seed,
    )

    default_train, default_val, default_test, default_manifest = default_output_paths(args.train_jsonl)
    output_train = args.output_train or default_train
    output_val = args.output_val or default_val
    output_test = args.output_test or default_test
    manifest_path = args.manifest or default_manifest

    manifest = {
        "source_train": str(args.train_jsonl),
        "source_test": str(args.test_jsonl),
        "seq_len": args.seq_len,
        "stride": args.stride,
        "embargo_radius_windows": embargo_radius(args.seq_len, args.stride),
        "val_ratio_total": args.val_ratio_total,
        "seed": args.seed,
        "counts": {
            "input_train_records": len(train_records),
            "input_test_records": len(test_records),
            "output_train_records": len(result.train_records),
            "output_val_records": len(result.val_records),
            "output_test_records": len(result.test_records),
            "removed_for_train_val_embargo_windows": len(result.removed_for_val),
            "removed_for_test_embargo_windows": len(result.removed_for_test),
        },
        "outputs": {
            "train": str(output_train),
            "validation": str(output_val),
            "test": str(output_test),
        },
        "removed_for_train_val_embargo": [key.__dict__ for key in result.removed_for_val],
        "removed_for_test_embargo": [key.__dict__ for key in result.removed_for_test],
    }

    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print(f"Embargo radius: {manifest['embargo_radius_windows']} window(s)")

    if args.dry_run:
        print("Dry run only; no files written.")
        return

    write_jsonl(output_train, result.train_records)
    write_jsonl(output_val, result.val_records)
    write_jsonl(output_test, result.test_records)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote train: {output_train}")
    print(f"Wrote validation: {output_val}")
    print(f"Wrote test: {output_test}")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
