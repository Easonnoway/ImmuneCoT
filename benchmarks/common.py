"""Data paths, final-answer parsing and JSON I/O for the five benchmarks."""

import argparse
import json
import os
from pathlib import Path


def benchmark_dir():
    default = Path(__file__).resolve().parents[1] / "data"
    root = Path(os.getenv("IMMUNECOT_DATA_DIR") or default).expanduser()
    if (root / "RQ1_RQ3").is_dir() and not (root / "benchmarks").exists():
        return root / "RQ1_RQ3"  # Layout of the supplementary evaluation archive.
    return root / "benchmarks"


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing benchmark input: {path}. Set IMMUNECOT_DATA_DIR to the directory "
            "containing benchmarks/ or supply the input path explicitly."
        )
    return path


def extract_final_answer(raw, no_thinking=False, *, prefilled=False):
    """Handle explicit thinking blocks and a template that prefilled <think>."""
    text = (raw or "").strip()
    tail = text.rsplit("</think>", 1)[-1].strip()
    if "<think>" in tail:
        return "", False, "unclosed_think"
    if "</think>" in text:
        status = "closed_think" if "<think>" in text else "closed_prefilled_think"
        return tail, True, status
    if no_thinking:
        return text, True, "no_thinking"
    if prefilled:
        return "", False, "unclosed_think"
    return text, False, "no_think_marker"


def percent(count, total):
    return f"{count / total * 100:.1f}%" if total else "0.0%"


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_judge(score):
    parser = argparse.ArgumentParser(description=score.__doc__)
    parser.add_argument("generations_json", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.generations_json.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        parser.error("Expected a nonempty JSON array of generations.")
    for i, row in enumerate(rows):
        if "response" not in row:
            parser.error(f"Row {i} has no response. Score generations, not source prompts.")
        row["response"] = extract_final_answer(row["response"])[0]

    summary = score(rows)
    output = args.output_json
    save_json(output, rows)
    save_json(output.with_name(output.stem + "_summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
