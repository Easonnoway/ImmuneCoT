#!/usr/bin/env python3
"""Validate an external training file and optionally compare class counts."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trainer.training_data import load_examples

# Harmful and benign examples reported in the training budget appendix.
EXPECTED = {"1.7b": (973, 908), "4b": (851, 702)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=os.getenv("IASD_DATA_PATH"))
    parser.add_argument("--model", choices=EXPECTED, help="Qwen3 size for a count comparison")
    parser.add_argument("--strict", action="store_true", help="Fail on a count mismatch")
    args = parser.parse_args()
    if not args.path:
        parser.error("Provide a JSON file or set IASD_DATA_PATH.")
    if args.strict and not args.model:
        parser.error("--strict requires --model")
    try:
        rows = load_examples(args.path)
        digest = hashlib.sha256(args.path.read_bytes()).hexdigest()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    harmful = sum(row["is_harmful"] for row in rows)
    counts = harmful, len(rows) - harmful
    print(f"Total {len(rows)}, harmful {counts[0]}, benign {counts[1]}")
    print(f"SHA-256 {digest}")
    if args.model:
        expected = EXPECTED[args.model]
        matched = counts == expected
        print(f"{'MATCH' if matched else 'MISMATCH'} against paper counts {expected} (harmful, benign)")
        if args.strict and not matched:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
