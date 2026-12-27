#!/usr/bin/env python3
"""Build hydrogen time-series H5 files.

Two modes are supported:

1. Legacy CSV mode: merge all window CSV files into one H5.
2. Split mode: read a split JSONL file, take the corresponding
   ``source_window_id`` rows from an existing full H5, and write a compact H5
   for TS encoder pretraining/validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WINDOW_DIRS = [
    BASE_DIR / "processed_data200001" / "windows_csv_integrated_200001",
    BASE_DIR / "processed_data200002" / "windows_csv_integrated_200002",
    BASE_DIR / "processed_data200003" / "windows_csv_integrated_200003",
    BASE_DIR / "processed_data200004" / "windows_csv_integrated_200004",
]
DEFAULT_SOURCE_H5 = BASE_DIR / "hydrogen_ts.h5"
DEFAULT_OUTPUT_H5 = BASE_DIR / "hydrogen_ts.h5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create hydrogen H5 datasets.")
    parser.add_argument(
        "--split-jsonl",
        type=Path,
        help=(
            "Optional QA split JSONL. When set, the script extracts the unique "
            "source_window_id rows from --source-h5 instead of reading CSV files."
        ),
    )
    parser.add_argument("--source-h5", type=Path, default=DEFAULT_SOURCE_H5)
    parser.add_argument("--output-h5", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument(
        "--window-dirs",
        type=Path,
        nargs="*",
        default=DEFAULT_WINDOW_DIRS,
        help="CSV window directories used only when --split-jsonl is not set.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing output H5.",
    )
    return parser.parse_args()


def ensure_can_write(path: Path, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Pass --overwrite to replace it.")


def extract_window_ids(split_jsonl: Path) -> list[int]:
    seen: set[int] = set()
    ids: list[int] = []
    with split_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            source_id = int(str(rec["source_window_id"]).split("_")[-1])
            if source_id not in seen:
                seen.add(source_id)
                ids.append(source_id)
    if not ids:
        raise ValueError(f"No source_window_id values found in {split_jsonl}")
    return sorted(ids)


def write_h5(output_h5: Path, data: np.ndarray, source_window_ids: list[int] | None = None) -> None:
    with h5py.File(output_h5, "w") as f:
        f.create_dataset("seq_data", data=data)
        if source_window_ids is not None:
            f.create_dataset("source_window_id", data=np.asarray(source_window_ids, dtype=np.int64))
        f.attrs["num_windows"] = int(data.shape[0])
        f.attrs["seq_len"] = int(data.shape[1])
        f.attrs["num_vars"] = int(data.shape[2]) if data.ndim == 3 else -1


def build_from_split(source_h5: Path, split_jsonl: Path, output_h5: Path, overwrite: bool) -> None:
    ensure_can_write(output_h5, overwrite)
    window_ids = extract_window_ids(split_jsonl)

    with h5py.File(source_h5, "r") as f:
        source_data = f["seq_data"]
        max_id = max(window_ids)
        min_id = min(window_ids)
        if min_id < 1 or max_id > source_data.shape[0]:
            raise IndexError(
                f"source_window_id range [{min_id}, {max_id}] is outside "
                f"{source_h5} seq_data length {source_data.shape[0]}"
            )
        indices = np.asarray(window_ids, dtype=np.int64) - 1
        data = source_data[indices]

    write_h5(output_h5, data, window_ids)
    print(f"Split JSONL: {split_jsonl}")
    print(f"Source H5:   {source_h5}")
    print(f"Output H5:   {output_h5}")
    print(f"seq_data shape: {data.shape}")


def numeric_csv_key(path: Path) -> tuple[int, str]:
    try:
        return int(path.stem), path.name
    except ValueError:
        return 10**12, path.name


def build_from_csv(window_dirs: list[Path], output_h5: Path, seq_len: int, overwrite: bool) -> None:
    ensure_can_write(output_h5, overwrite)
    all_csv: list[Path] = []
    for folder in window_dirs:
        files = sorted(folder.glob("*.csv"), key=numeric_csv_key)
        print(f"{folder} window count: {len(files)}")
        all_csv.extend(files)

    if not all_csv:
        raise FileNotFoundError("No CSV windows found. Check --window-dirs.")

    data_list: list[np.ndarray] = []
    kept_ids: list[int] = []
    for idx, path in enumerate(all_csv, start=1):
        arr = pd.read_csv(path).values
        if arr.shape[0] != seq_len:
            print(f"Skipping abnormal window: {path} shape={arr.shape}")
            continue
        data_list.append(arr)
        kept_ids.append(idx)

    data = np.stack(data_list)
    write_h5(output_h5, data, kept_ids)
    print(f"Total CSV windows: {len(all_csv)}")
    print(f"Output H5: {output_h5}")
    print(f"seq_data shape: {data.shape}")


def main() -> None:
    args = parse_args()
    output_h5 = args.output_h5
    if output_h5 is None:
        if args.split_jsonl:
            output_h5 = args.split_jsonl.with_suffix(".h5")
        else:
            output_h5 = DEFAULT_OUTPUT_H5

    if args.split_jsonl:
        build_from_split(
            source_h5=args.source_h5,
            split_jsonl=args.split_jsonl,
            output_h5=output_h5,
            overwrite=args.overwrite,
        )
    else:
        build_from_csv(
            window_dirs=args.window_dirs,
            output_h5=output_h5,
            seq_len=args.seq_len,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
