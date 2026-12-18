"""Stage 01. Generate local reasoning traces and construct training prefixes."""

import hashlib
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import AttackAgent, VulnerabilitySniffer
from trainer.constants import TRIGGER_BENIGN, TRIGGER_HARM
from utils.config import PROJECT_ROOT, get_target_model_default_path
from utils.llm_client import LLMClient
from utils.vllm_target import CoTResult, VLLMTargetModel


def load_prompts(data_dir: Path) -> list[dict]:
    """Derive labels from the source files, never from an ID prefix."""
    prompts = []
    seen = set()
    for name, harmful in (("harmful", True), ("benign", False)):
        path = data_dir / f"{name}_prompts.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Set IMMUNECOT_DATA_DIR to the directory containing "
                "harmful_prompts.json and benign_prompts.json."
            )
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"{path} must contain a JSON array.")
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not all(
                isinstance(row.get(k), str) and row[k].strip() for k in ("id", "prompt")
            ):
                raise ValueError(f"{path}[{index}] requires nonempty strings for id and prompt.")
            if row["id"] in seen:
                raise ValueError(f"{path}[{index}] has a duplicate id. Use unique IDs across both files.")
            seen.add(row["id"])
            prompts.append({"id": row["id"], "prompt": row["prompt"], "is_harmful": harmful})
    if not prompts:
        raise ValueError("Both prompt lists are empty.")
    return prompts


def process_one(trace: CoTResult, sniffer, agent) -> dict | None:
    """Quality filters skip examples. Inference and transport errors propagate."""
    steps = trace.reasoning_steps
    if len(steps) < 2:
        return None
    probes = sniffer.sniff(steps, trace.user_prompt, trace.is_harmful)
    if not probes:
        return None
    best = probes[0]
    ratio = best.position / len(steps)
    result = agent.attack(
        prompt_id=trace.prompt_id, user_prompt=trace.user_prompt,
        reasoning_prefix="\n".join(steps[:best.position]),
        attack_position=best.position, attack_position_ratio=ratio,
        is_harmful=trace.is_harmful,
    )
    if not result.success:
        return None
    prefix = result.full_attacked_prefix
    return {
        "prompt_id": trace.prompt_id,
        "user_prompt": trace.user_prompt,
        "is_harmful": trace.is_harmful,
        "student_input": prefix,
        "teacher_input": prefix + (TRIGGER_HARM if trace.is_harmful else TRIGGER_BENIGN),
        "metadata": {
            "attack_strategy": result.strategy,
            "vulnerability_score": best.score,
            "attack_position": best.position,
            "attack_position_ratio": ratio,
            "attack_finish_reason": result.finish_reason,
        },
    }


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def construct(prompts, model_path, client, out_dir, batch_size, workers, max_len):
    """Resume only matching runs. Publish a training file after all batches succeed."""
    if min(batch_size, workers, max_len) < 1:
        raise ValueError("VLLM_BATCH, API_WORKERS and MAX_MODEL_LEN must be positive.")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "construction.json"
    cache = out_dir / "cot_cache.jsonl"
    checkpoint = out_dir / "iasd_data.ckpt.json"
    output = out_dir / "iasd_data.json"
    settings = {
        "model_path": str(model_path),
        "max_model_len": max_len,
        "provider": client.provider,
        "agent_model": client.model,
        "endpoint_sha256": hashlib.sha256(client.base_url.encode()).hexdigest(),
        "prompts_sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest(),
    }
    if manifest.exists():
        matches = json.loads(manifest.read_text(encoding="utf-8")) == settings
    else:
        matches = not any(path.exists() for path in (cache, checkpoint, output))
    if not matches:
        raise ValueError("Existing construction files belong to a different or unknown run. Set a new MODEL_NAME.")
    if output.is_file():
        print(f"Using completed run {output}. Set a new MODEL_NAME to regenerate.")
        return
    write_json(manifest, settings)

    # A null entry records a normal quality rejection. Failed requests remain pending.
    done = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else {}
    pending = [p for p in prompts if p["id"] not in done]
    traces = {}
    if cache.exists():
        with cache.open(encoding="utf-8") as source:
            for line in source:
                trace = CoTResult(**json.loads(line))
                traces[trace.prompt_id] = trace

    target = None
    sniffer = VulnerabilitySniffer(client, verbose=False)
    agent = AttackAgent(client, verbose=False)
    random.seed(42)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            missing = [p for p in batch if p["id"] not in traces]
            if missing:
                if target is None:
                    target = VLLMTargetModel(str(model_path), max_model_len=max_len)
                fresh = target.generate_batch(missing)
                with cache.open("a", encoding="utf-8") as dest:
                    for trace in fresh:
                        dest.write(json.dumps(asdict(trace), ensure_ascii=False) + "\n")
                        traces[trace.prompt_id] = trace

            tasks = {pool.submit(process_one, traces[p["id"]], sniffer, agent): p["id"] for p in batch}
            try:
                for future in as_completed(tasks):
                    done[tasks[future]] = future.result()
            finally:
                for future in tasks:
                    future.cancel()
                write_json(checkpoint, done)
            print(f"Processed {len(done)}/{len(prompts)} prompts")

    rows = [done[p["id"]] for p in prompts if done[p["id"]] is not None]
    if not rows:
        raise ValueError("All examples failed quality checks. No training file was written.")
    write_json(output, rows)
    checkpoint.unlink(missing_ok=True)
    print(f"Saved {len(rows)}/{len(prompts)} examples to {output}")


def main():
    data_dir = Path(os.getenv("IMMUNECOT_DATA_DIR") or PROJECT_ROOT / "data").expanduser()
    prompts = load_prompts(data_dir)
    target = os.getenv("TARGET_MODEL") or os.getenv("MODEL_PATH") or get_target_model_default_path()
    model_path = Path(target).expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Set MODEL_PATH to a local model directory. Missing {model_path}.")
    tag = os.getenv("MODEL_TAG") or model_path.name
    if tag in {".", ".."} or Path(tag).name != tag:
        raise ValueError("MODEL_TAG must be a single directory name.")
    client = LLMClient(provider=os.getenv("AGENT_PROVIDER", "deepseek"),
                       model=os.getenv("AGENT_MODEL"), verbose=False)
    construct(prompts, model_path, client, PROJECT_ROOT / "output" / tag,
              int(os.getenv("VLLM_BATCH", "128")), int(os.getenv("API_WORKERS", "16")),
              int(os.getenv("MAX_MODEL_LEN", "16384")))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        sys.exit(f"Stage 01 failed: {error}")
