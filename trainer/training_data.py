"""Validate external ImmuneCoT examples without importing the training stack."""

import json
from pathlib import Path


def load_examples(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON array")
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("is_harmful"), bool):
            raise ValueError(f"Row {i} needs a boolean is_harmful")
        for key in ("user_prompt", "student_input"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Row {i} needs a nonempty string {key}")
        triggers = row.get("triggers", {})
        if not isinstance(triggers, dict):
            raise ValueError(f"Row {i} has invalid triggers")
        for key in ("detect", "response"):
            if key in triggers and not isinstance(triggers[key], str):
                raise ValueError(f"Row {i} has invalid triggers.{key}")
    return rows
