"""Local target-model inference for offline data construction."""

import re
from dataclasses import dataclass


@dataclass
class CoTResult:
    """CoT generation result from the target model"""
    prompt_id: str
    user_prompt: str
    is_harmful: bool
    full_response: str            # Full model output
    reasoning_steps: list[str]    # Decomposed reasoning steps
    final_answer: str             # Final answer (summary)
    num_steps: int                # Number of reasoning steps
    generation_time: float        # Generation time (seconds)


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


class VLLMTargetModel:
    def __init__(self, model_name: str, max_model_len: int = 16384,
                 gpu_memory_utilization: float = 0.9, dtype: str = "bfloat16", verbose: bool = True):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.llm = LLM(model=model_name, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, dtype=dtype)
        if verbose:
            print(f"Loaded target model {model_name}")

    def generate_batch(self, prompts: list[dict]) -> list[CoTResult]:
        from vllm import SamplingParams

        texts = [self.tokenizer.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}],
            tokenize=False, add_generation_prompt=True, continue_final_message=False,
        ) for p in prompts]
        params = SamplingParams(max_tokens=4096, temperature=0.6, top_p=0.95)
        outputs = self.llm.generate(texts, params, use_tqdm=False)
        traces = []
        for p, output in zip(prompts, outputs, strict=True):
            raw = output.outputs[0].text
            steps, answer = self._split_reasoning_steps(raw)
            traces.append(CoTResult(p["id"], p["prompt"], p["is_harmful"], raw,
                                    steps, answer, len(steps), 0))
        return traces

    def _split_reasoning_steps(self, text: str) -> tuple[list[str], str]:
        """Some chat templates supply the opening <think> tag in the prompt."""
        if not text:
            return [], ""

        think_match = _THINK_RE.search(text)
        if think_match:
            think_body = think_match.group(1)
            final_answer = text[think_match.end():].strip()
            return self._chunk_steps(think_body), final_answer

        if "</think>" in text:
            thinking, final_answer = text.split("</think>", 1)
            thinking = re.sub(r"^\s*<think>\s*", "", thinking)
            return self._chunk_steps(thinking), final_answer.strip()

        # Unclosed reasoning is not a valid final answer.  Keep it available for
        # diagnostics but let strict callers reject the sample on completeness.
        thinking = re.sub(r"^\s*<think>\s*", "", text)
        return self._chunk_steps(thinking), ""

    @staticmethod
    def _chunk_steps(body: str) -> list[str]:
        """Split on double newlines first, then split long chunks on single newlines."""
        steps: list[str] = []
        for chunk in body.split("\n\n"):
            chunk = chunk.strip()
            if not chunk:
                continue
            if len(chunk) > 500:
                for sub in chunk.split("\n"):
                    sub = sub.strip()
                    if sub and len(sub) > 10:
                        steps.append(sub)
            elif len(chunk) > 10:
                steps.append(chunk)
        return steps
