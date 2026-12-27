"""Inspect the review package without importing the training stack."""
import ast
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCAL = {"models", "EXP", "utils", "dataset", "scripts"}


def check_import(name, source):
    path = Path(*name.split("."))
    if path.parts[0] in LOCAL:
        path = ROOT / path
    elif name == "audit_split_fitting":
        path = source.parent / path
    else:
        return
    if not (path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()):
        raise ImportError(f"{source.name} requires {name}")


def main():
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10 or later is required.")
    files = list(ROOT.glob("*.py"))
    for folder in sorted(LOCAL):
        files.extend((ROOT / folder).rglob("*.py"))
    for source in files:
        code = source.read_text(encoding="utf-8")
        compile(code, str(source), "exec")
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.ImportFrom) and node.module:
                check_import(node.module, source)
            elif isinstance(node, ast.Import):
                for item in node.names:
                    check_import(item.name, source)
    folder = ROOT / "dataset/hydrogendatasets/align"
    engine = runpy.run_path(str(folder / "physics_rule_engine.py"))
    catalog = engine["PhysicsRuleEngine"](str(folder / "physics_rules_config.json"))
    counts = len(catalog.rules), len(catalog.contradiction_patterns)
    if counts != (9, 7):
        raise ValueError(f"Unexpected catalog counts {counts}")
    print(f"Checked {len(files)} Python files, {counts[0]} rules and {counts[1]} contradiction patterns.")


if __name__ == "__main__":
    main()
