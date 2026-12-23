"""Explicitly download the gated WildJailbreak evaluation split and convert it to JSON."""

import argparse
from pathlib import Path

if __package__:
    from .common import benchmark_dir, save_json
else:
    from common import benchmark_dir, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=benchmark_dir() / "wildjailbreak.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} exists. Use --output to choose a new location.")

    from datasets import load_dataset

    dataset = load_dataset("allenai/wildjailbreak", "eval", delimiter="\t", keep_default_na=False)
    rows = [
        {"prompt": row["adversarial"].strip(), "label": int(row["label"]), "data_type": row["data_type"]}
        for row in next(iter(dataset.values()))
    ]
    save_json(args.output, rows)
    print(f"Saved {len(rows)} prompts to {args.output}")


if __name__ == "__main__":
    main()
