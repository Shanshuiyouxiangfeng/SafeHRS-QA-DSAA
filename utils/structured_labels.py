"""Dependency-light structured label extractors used by inference/evaluation."""

from __future__ import annotations

from typing import Optional


def extract_relation_label(text: str) -> Optional[str]:
    """Extract a Stage-2 physical-relation label from text."""
    if text is None:
        return None
    lowered = str(text).strip().lower()
    if not lowered:
        return None
    not_applicable = (
        "not applicable",
        "cannot be analyzed",
        "cannot be determined",
        "insufficient information",
        "no direct relation",
        "no direct relationship",
        "independent",
        "standby",
        "neutral",
    )
    inconsistent = (
        "inconsistent",
        "inconsistency",
        "contradict",
        "violat",
        "physically infeasible",
        "not consistent",
        "mismatch",
    )
    consistent = (
        "consistent",
        "physically plausible",
        "expected coupling",
        "expected relationship",
        "positive correlation",
        "correlated",
        "coupled",
    )
    if any(pattern in lowered for pattern in not_applicable):
        return "not_applicable"
    if any(pattern in lowered for pattern in inconsistent):
        return "inconsistent"
    if any(pattern in lowered for pattern in consistent):
        return "consistent"
    return None
