#!/usr/bin/env python3
"""Evaluate structured SafeHRS predictions and aggregate repeated seeds."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from utils.structured_labels import extract_relation_label


STATES = ["normal", "minor", "severe", "emergency"]
PRED_COLUMNS = STATES + ["invalid"]
RELATIONS = ["consistent", "inconsistent", "not_applicable"]
RELATION_PRED_COLUMNS = RELATIONS + ["invalid"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalized_state(value: Any) -> str | None:
    if value is None:
        return None
    lowered = str(value).strip().lower()
    aliases = {"critical": "emergency", "emergency shutdown": "emergency"}
    lowered = aliases.get(lowered, lowered)
    return lowered if lowered in STATES else None


def evaluate_rd(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], np.ndarray]:
    rd_rows = []
    for row in rows:
        if str(row.get("task", "")).upper() != "RD" and int(row.get("stage", 0)) != 3:
            continue
        truth = normalized_state(row.get("canonical_state"))
        if truth is not None:
            rd_rows.append((truth, normalized_state(row.get("predicted_state"))))
    if not rd_rows:
        raise ValueError("No RD rows with a canonical four-class state were found")

    matrix = np.zeros((len(STATES), len(PRED_COLUMNS)), dtype=np.int64)
    for truth, prediction in rd_rows:
        matrix[STATES.index(truth), PRED_COLUMNS.index(prediction or "invalid")] += 1

    recalls: dict[str, float] = {}
    f1s: dict[str, float] = {}
    for index, state in enumerate(STATES):
        tp = int(matrix[index, index])
        fn = int(matrix[index].sum() - tp)
        fp = int(matrix[:, index].sum() - tp)
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        recalls[state] = recall
        f1s[state] = f1

    total = int(matrix.sum())
    correct = int(sum(matrix[index, index] for index in range(len(STATES))))
    invalid = int(matrix[:, -1].sum())
    class_counts = {state: int(matrix[index].sum()) for index, state in enumerate(STATES)}
    majority = max(class_counts.values()) / total
    metrics = {
        "rd_samples": total,
        "SAcc": correct / total,
        "macro_F1": float(np.mean(list(f1s.values()))),
        "balanced_accuracy": float(np.mean(list(recalls.values()))),
        "invalid_extraction_rate": invalid / total,
        "majority_class_baseline": majority,
        "per_class_recall": recalls,
        "per_class_F1": f1s,
        "class_counts": class_counts,
    }
    return metrics, matrix


def evaluate_pr(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate Stage-2 relation labels; invalid predictions count as errors."""
    pairs: list[tuple[str, str | None]] = []
    total_pr_rows = 0
    for row in rows:
        if str(row.get("task", "")).upper() != "PR" and int(
            row.get("stage", 0)
        ) != 2:
            continue
        total_pr_rows += 1
        truth = row.get("canonical_relation")
        prediction = row.get("predicted_relation")
        if truth not in RELATIONS:
            truth = extract_relation_label(
                row.get("reference_text", row.get("label", ""))
            )
        if prediction not in RELATIONS:
            prediction = extract_relation_label(
                row.get("generated_text", row.get("prediction", ""))
            )
        if truth in RELATIONS:
            pairs.append((truth, prediction if prediction in RELATIONS else None))
    if not pairs:
        raise ValueError("No PR rows with a canonical relation were found")

    matrix = np.zeros(
        (len(RELATIONS), len(RELATION_PRED_COLUMNS)), dtype=np.int64
    )
    for truth, prediction in pairs:
        matrix[
            RELATIONS.index(truth),
            RELATION_PRED_COLUMNS.index(prediction or "invalid"),
        ] += 1
    total = int(matrix.sum())
    correct = int(sum(matrix[index, index] for index in range(len(RELATIONS))))
    invalid = int(matrix[:, -1].sum())
    return {
        "pr_total_rows": total_pr_rows,
        "pr_gold_labeled_rows": total,
        "pr_gold_coverage": total / total_pr_rows if total_pr_rows else 0.0,
        "relation_accuracy": correct / total,
        "invalid_extraction_rate": invalid / total,
        "class_counts": {
            relation: int(matrix[index].sum())
            for index, relation in enumerate(RELATIONS)
        },
    }, matrix


def write_confusion(path: Path, matrix: np.ndarray) -> None:
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sums != 0,
    )
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_state", *PRED_COLUMNS])
        for state, values in zip(STATES, normalized):
            writer.writerow([state, *[f"{value:.8f}" for value in values]])


def write_relation_confusion(path: Path, matrix: np.ndarray) -> None:
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sums != 0,
    )
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_relation", *RELATION_PRED_COLUMNS])
        for relation, values in zip(RELATIONS, normalized):
            writer.writerow(
                [relation, *[f"{value:.8f}" for value in values]]
            )


def flatten_numeric(payload: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in payload.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(flatten_numeric(value, name))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[name] = float(value)
    return flat


def aggregate(metric_paths: list[Path], output: Path) -> None:
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in metric_paths]
    flattened = [flatten_numeric(payload) for payload in payloads]
    common = sorted(set.intersection(*(set(item) for item in flattened)))
    result = {
        key: {
            "mean": float(np.mean([item[key] for item in flattened])),
            "std_ddof1": (
                float(np.std([item[key] for item in flattened], ddof=1))
                if len(flattened) > 1
                else 0.0
            ),
            "values": [item[key] for item in flattened],
        }
        for key in common
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--aggregate", type=Path, nargs="*")
    parser.add_argument("--aggregate-output", type=Path)
    args = parser.parse_args()

    if args.aggregate:
        if not args.aggregate_output:
            parser.error("--aggregate-output is required with --aggregate")
        aggregate(args.aggregate, args.aggregate_output)
        print(f"Wrote aggregate metrics: {args.aggregate_output}")
        return

    if not args.predictions or not args.output_dir:
        parser.error("--predictions and --output-dir are required")
    rows = load_jsonl(args.predictions)
    rd_metrics, rd_matrix = evaluate_rd(rows)
    pr_metrics, pr_matrix = evaluate_pr(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics_by_task.json").write_text(
        json.dumps(
            {"PR": pr_metrics, "RD": rd_metrics},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_confusion(
        args.output_dir / "rd_confusion_matrix_normalized.csv", rd_matrix
    )
    write_relation_confusion(
        args.output_dir / "pr_confusion_matrix_normalized.csv", pr_matrix
    )
    invalid_rows = [
        row
        for row in rows
        if normalized_state(row.get("canonical_state")) is not None
        and normalized_state(row.get("predicted_state")) is None
    ]
    with (args.output_dir / "invalid_extractions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in invalid_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    pr_invalid_rows = [
        row
        for row in rows
        if (
            str(row.get("task", "")).upper() == "PR"
            or int(row.get("stage", 0)) == 2
        )
        and extract_relation_label(
            row.get("reference_text", row.get("label", ""))
        )
        is not None
        and extract_relation_label(
            row.get("generated_text", row.get("prediction", ""))
        )
        is None
    ]
    with (args.output_dir / "pr_invalid_extractions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in pr_invalid_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {"PR": pr_metrics, "RD": rd_metrics},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
