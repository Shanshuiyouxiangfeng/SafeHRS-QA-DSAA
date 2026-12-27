#!/usr/bin/env python3
"""Create structured QA provenance and a running-proxy regeneration queue."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable


SENSORS = {
    "vib": "Compression Cylinder Vibration",
    "gas": "Combustible Gas Concentration",
    "flame": "Flame Detection",
    "p_air_inst": "Instrument Air Pressure",
    "p_oil_inj": "Oil Injection Pressure",
    "p_in": "Intake Pressure",
    "p1": "Stage 1 Discharge Pressure",
    "p2": "Stage 2 Discharge Pressure",
    "t_in_pre": "Intake Pre-Cooling Temperature",
    "t_in_post": "Intake Post-Cooling Temperature",
    "t1_in": "Stage 1 Discharge Pre-Cooling Temperature",
    "t1_out": "Stage 1 Discharge Post-Cooling Temperature",
    "t2_in": "Stage 2 Discharge Pre-Cooling Temperature",
    "t2_out": "Stage 2 Discharge Post-Cooling Temperature",
    "t_water_in": "Cooling Water Inlet Temperature",
    "t_oil": "Hydraulic Oil Temperature",
    "t_heater": "Electric Heater Temperature",
    "p_N2": "Nitrogen System Pressure",
    "p_air_sys": "Instrument Air System Pressure",
    "tank_high": "High Pressure Tank",
    "tank_mid": "Medium Pressure Tank",
    "tank_low": "Low Pressure Tank",
}

STATE_PATTERNS = {
    "Emergency": (r"\bemergency\b", r"\bcritical\b", r"\boption\s*d\b", r"^\s*d\)?\b"),
    "Severe": (r"\bsevere\b", r"\boption\s*c\b", r"^\s*c\)?\b"),
    "Minor": (r"\bminor\b", r"\boption\s*b\b", r"^\s*b\)?\b"),
    "Normal": (r"\bnormal\b", r"\boption\s*a\b", r"^\s*a\)?\b"),
}


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def extract_state(text: str) -> str | None:
    lowered = text.lower()
    for state, patterns in STATE_PATTERNS.items():
        if any(re.search(pattern, lowered, re.IGNORECASE) for pattern in patterns):
            return state
    return None


def extract_option(text: str) -> str | None:
    match = re.search(
        r"(?:selected\s+option|system\s+state)?\s*[:\-]?\s*([a-d])(?:\)|\b)",
        text,
        re.IGNORECASE,
    )
    return match.group(1).lower() if match else None


def extract_sensors(text: str) -> list[str]:
    lowered = text.lower()
    found: list[str] = []
    for key, name in SENSORS.items():
        if re.search(rf"\b{re.escape(key.lower())}\b", lowered) or name.lower() in lowered:
            found.append(key)
    return found


def classify_question(stage: str, question: str) -> tuple[str, str]:
    lowered = question.lower()
    task = {"1": "SP", "2": "PR", "3": "RD"}.get(stage, f"stage_{stage}")
    if task == "SP":
        if "alarm" in lowered or "safe operating" in lowered:
            return task, "alarm_status"
        if "trend" in lowered or "pattern" in lowered:
            return task, "trend_pattern"
        return task, "signal_characteristics"
    if task == "PR":
        if "monitor" in lowered or "early warning" in lowered:
            return task, "monitoring_or_early_warning"
        if "inconsisten" in lowered or "contradict" in lowered:
            return task, "relation_contradiction"
        if "cause" in lowered or "impact" in lowered:
            return task, "causal_reasoning"
        return task, "relation_reasoning"
    if any(token in lowered for token in ("a)", "b)", "c)", "d)")):
        return task, "operational_state_mcq"
    if "suppose" in lowered or "if " in lowered:
        return task, "counterfactual"
    return task, "system_diagnosis"


def canonical_relation(question: str, answer: str) -> str | None:
    text = f"{question} {answer}".lower()
    if any(word in text for word in ("inconsistent", "contradict", "violate", "infeasible")):
        return "inconsistent"
    if any(word in text for word in ("no direct", "independent", "cannot be analyzed", "standby")):
        return "not_applicable"
    if any(word in text for word in ("consistent", "coupling", "correlated", "expected operation")):
        return "consistent"
    return None


def load_flip_keys(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    result: dict[tuple[str, int], dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            result[(row["month"], int(row["window_id"]))] = row
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("dataset/hydrogendatasets")
    )
    parser.add_argument(
        "--artifact-root", type=Path, default=Path("artifacts/safehrs_v2")
    )
    args = parser.parse_args()

    split_paths = {
        "train": args.root
        / "llm_dataset/merged_qa_dataset_train_purged.jsonl",
        "validation": args.root
        / "llm_dataset/merged_qa_dataset_val_purged.jsonl",
        "test": args.root / "llm_dataset/merged_qa_dataset_test_purged.jsonl",
    }
    flip_keys = load_flip_keys(
        args.artifact_root / "audits/leakage_correction_diff.csv"
    )
    provenance_path = args.artifact_root / "provenance/qa_provenance.jsonl"
    queue_path = args.artifact_root / "provenance/qa_regeneration_queue.jsonl"
    stats_path = args.artifact_root / "dataset/data_flow_statistics.json"
    provenance_path.parent.mkdir(parents=True, exist_ok=True)

    task_counts: dict[str, dict[str, int]] = {}
    state_counts: dict[str, dict[str, int]] = {}
    queue_count = 0
    with provenance_path.open("w", encoding="utf-8") as provenance_handle, queue_path.open(
        "w", encoding="utf-8"
    ) as queue_handle:
        for split, path in split_paths.items():
            task_counts[split] = {}
            state_counts[split] = {}
            for record in iter_jsonl(path):
                name_match = re.match(r"(\d{6})_(\d+)\.csv$", str(record.get("name", "")))
                local_key = (
                    (name_match.group(1), int(name_match.group(2)))
                    if name_match
                    else None
                )
                conversations = record.get("conversations", [])
                for turn_index in range(0, len(conversations), 2):
                    if turn_index + 1 >= len(conversations):
                        continue
                    human = conversations[turn_index]
                    assistant = conversations[turn_index + 1]
                    stage = str(human.get("stage", ""))
                    question = str(human.get("value", ""))
                    answer = str(assistant.get("value", ""))
                    task, question_type = classify_question(stage, question)
                    sensors = extract_sensors(f"{question} {answer}")
                    state = extract_state(answer) if task == "RD" else None
                    option = extract_option(answer) if task == "RD" else None
                    relation = (
                        canonical_relation(question, answer) if task == "PR" else None
                    )
                    qa_id = f"{record.get('id')}:{stage}"
                    provenance = {
                        "qa_id": qa_id,
                        "record_id": str(record.get("id")),
                        "source_window_id": str(record.get("source_window_id")),
                        "source_name": record.get("name"),
                        "split": split,
                        "task": task,
                        "stage": stage,
                        "question_type": question_type,
                        "target_sensors": sensors,
                        "rule_id": None,
                        "canonical_relation": relation,
                        "canonical_option": option,
                        "canonical_state": state,
                        "evidence_variables": sensors,
                        "rewrite_model": "Qwen2.5-7B-Instruct",
                        "filter_status": "retained",
                        "requires_running_proxy_regeneration": bool(
                            local_key in flip_keys and stage == "2"
                        ),
                    }
                    provenance_handle.write(
                        json.dumps(provenance, ensure_ascii=False) + "\n"
                    )
                    task_counts[split][task] = task_counts[split].get(task, 0) + 1
                    if state:
                        state_counts[split][state] = (
                            state_counts[split].get(state, 0) + 1
                        )

                    if local_key in flip_keys and stage == "2":
                        queue_item = {
                            **provenance,
                            "old_question": question,
                            "old_answer": answer,
                            "running_proxy_change": flip_keys[local_key],
                            "required_action": (
                                "Regenerate with frozen train-only running proxy "
                                "using the original rewrite model and prompt version."
                            ),
                        }
                        queue_handle.write(
                            json.dumps(queue_item, ensure_ascii=False) + "\n"
                        )
                        queue_count += 1

    stats = {
        "artifact_version": "safehrs_v2",
        "task_counts": task_counts,
        "rd_state_counts_from_reference_parser": state_counts,
        "qa_regeneration_queue_items": queue_count,
        "notes": [
            "Task labels are stage-derived.",
            "Canonical states/relations are parser-derived and must be manually audited before publication.",
        ],
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
