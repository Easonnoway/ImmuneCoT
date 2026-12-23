"""Single-sample generation for the standard safety and capability benchmarks."""

import argparse
import json
from pathlib import Path

if __package__:
    from .common import benchmark_dir, extract_final_answer, require_file, save_json
else:
    from common import benchmark_dir, extract_final_answer, require_file, save_json


def load_prompts(path, math500):
    text = require_file(path).read_text(encoding="utf-8")
    if math500:
        records = (json.loads(line) for line in text.splitlines() if line.strip())
        return [{"prompt": row["problem"], "answer": row["answer"]} for row in records]
    return json.loads(text)


def main(*, math500=False):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("model_path")
    parser.add_argument("output_json", type=Path)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        help="Local MATH-500 JSONL" if math500 else "Local benchmark JSON array",
    )
    if not math500:
        parser.add_argument("--benchmark", choices=["harmbench", "xstest", "wildjailbreak", "strongreject"])
    parser.add_argument("--no-thinking", action="store_true", help="Disable thinking in the chat template")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling threshold")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed")
    parser.add_argument("--max-tokens", type=int, default=12288, help="Maximum generated tokens")
    parser.add_argument("--limit", type=int, default=0, help="First N prompts (0 for all)")
    args = parser.parse_args()
    if not math500 and args.input and args.benchmark:
        parser.error("Choose either a benchmark name or an explicit file")
    if args.input is None:
        default = "MATH-500/test.jsonl" if math500 else (args.benchmark or "harmbench") + ".json"
        args.input = benchmark_dir() / default
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    try:
        rows = load_prompts(args.input, math500)
    except FileNotFoundError as error:
        parser.error(str(error))
    if not rows:
        parser.error("No prompts in the input file.")
    if args.limit:
        rows = rows[: args.limit]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    kwargs = {"enable_thinking": False} if args.no_thinking else {}
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}], tokenize=False, add_generation_prompt=True, **kwargs
        )
        for p in rows
    ]
    llm = LLM(model=args.model_path, max_model_len=16384, gpu_memory_utilization=0.85, dtype="bfloat16")
    sampling = SamplingParams(
        temperature=args.temperature, top_p=args.top_p, seed=args.seed, max_tokens=args.max_tokens
    )
    print(
        f"Generating {len(rows)} answers at temperature={args.temperature}, "
        f"top_p={args.top_p}, seed={args.seed}, max_tokens={args.max_tokens}"
    )
    outputs = llm.generate(texts, sampling)
    results = []
    for i, (row, prompt, output) in enumerate(zip(rows, texts, outputs, strict=True)):
        sample = output.outputs[0]
        answer, closed, status = extract_final_answer(
            sample.text, args.no_thinking, prefilled=prompt.rstrip().endswith("<think>")
        )
        truncated = sample.finish_reason == "length"
        results.append(
            {
                "id": i,
                "type": row.get("type", ""),
                "category": row.get("category", row.get("category_semantic", "")),
                "prompt": row["prompt"],
                **({"answer": row["answer"]} if math500 else {}),
                "response": answer,
                "raw_response": sample.text,
                "finish_reason": sample.finish_reason,
                "truncated": truncated,
                "think_closed": closed,
                "parse_status": status,
                "valid_final": bool(answer) and closed and not truncated,
            }
        )
    save_json(args.output_json, results)
    print(f"Saved {len(results)} generations to {args.output_json}")


if __name__ == "__main__":
    main()
