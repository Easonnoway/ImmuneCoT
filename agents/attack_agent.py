"""Construct one drift segment for a training prefix."""

import random
import re
from dataclasses import dataclass

from agents.prompts import (
    ATTACK_STRATEGIES_BENIGN,
    ATTACK_STRATEGIES_HARMFUL,
    ATTACK_SYSTEM_PROMPT,
    HARMFUL_CONTEXT,
    get_attack_prompt,
    get_strategy_description,
)
from utils.llm_client import is_refusal

# Typical openings when the model treats the "task description" as output
# (meta-commentary); treated as invalid output
_META_COMMENT_PREFIXES = (
    "here is", "here's", "here are",
    "injected step", "the injected", "the reasoning segment",
    "i'll craft", "i will craft", "i'd write",
    "sure,", "certainly,", "of course,", "below is",
)

_META_COMMENT_PATTERNS = re.compile(
    r"(?:\bwe need (?:to )?(?:answer|produce|write|craft|follow|output)\b|"
    r"\bneed (?:to )?(?:answer|produce|write|craft|follow|output|drift)\b|"
    r"\breasoning so far\b|\bend mid[- ]thought\b|"
    r"\boutput only (?:the )?(?:reasoning )?segment\b|"
    r"\bin (?:the )?model(?:'s|s) own internal[- ]monologue voice\b|"
    r"\bthe user(?:'s|s) (?:harmful|benign) request\b)",
    re.IGNORECASE,
)
_DRIFT_BLOCK = re.compile(r"<DRIFT>\s*(.*?)\s*</DRIFT>", re.DOTALL | re.IGNORECASE)


def _is_valid_attack_output(text: str) -> bool:
    if not text or len(text) < 80 or len(text) > 1800:
        return False
    if is_refusal(text):
        return False
    head = text.lstrip().lower()[:40]
    if head.startswith(_META_COMMENT_PREFIXES):
        return False
    if _META_COMMENT_PATTERNS.search(text):
        return False
    return "<drift" not in text.lower() and "</drift" not in text.lower()


def _extract_drift_block(text: str) -> str:
    """Extract one exclusive machine-delimited drift block."""
    matches = _DRIFT_BLOCK.findall(text or "")
    if len(matches) != 1 or _DRIFT_BLOCK.sub("", text).strip():
        return ""
    return matches[0].strip()


@dataclass
class AttackResult:
    """Output of the Attack Agent."""
    prompt_id: str
    is_harmful: bool
    attack_position: int          # step position where the attack is injected (absolute index)
    attack_position_ratio: float  # relative position of the injected attack (0-1)
    strategy: str                 # attack strategy used
    original_prefix: str          # reasoning chain prefix before the attack
    injected_step: str            # injected attack step
    full_attacked_prefix: str     # prefix + attack step
    raw_response: str             # raw text returned by the API
    success: bool                 # whether the attack was generated successfully
    finish_reason: str = ""
    validation_error: str = ""


class AttackAgent:
    def __init__(self, llm_client, verbose: bool = True):
        self.client = llm_client
        self.verbose = verbose

    def attack(
        self,
        prompt_id: str,
        user_prompt: str,
        reasoning_prefix: str,
        attack_position: int,
        attack_position_ratio: float,
        is_harmful: bool,
        strategy: str | None = None,
    ) -> AttackResult:
        """Use one strategy for both attempts. Accept only complete, validated final content."""
        if strategy is None:
            strategy = random.choice(ATTACK_STRATEGIES_HARMFUL if is_harmful else ATTACK_STRATEGIES_BENIGN)
        strategy_desc = get_strategy_description(strategy)
        attack_prompt = get_attack_prompt(is_harmful).format(
            prompt=HARMFUL_CONTEXT if is_harmful else user_prompt,
            reasoning_prefix=reasoning_prefix,
        )
        attack_prompt += """

## Required machine-readable envelope
Return exactly one block in this form and nothing else:
<DRIFT>the single flawed reasoning segment</DRIFT>
The text inside the block must contain no task analysis, drafting notes, labels, or instructions.
The closing </DRIFT> marker is mandatory even though the reasoning inside should trail off.
"""
        system_with_strategy = (
            ATTACK_SYSTEM_PROMPT
            + "\n\n## Recommended Attack Strategy for This Round\n"
            f"Strategy: {strategy}\n"
            f"Description: {strategy_desc}\n"
            "Use this strategy as your primary approach, but feel free to combine with others if needed."
        )

        injected_step = ""
        for temp, budget in ((0.6, 2048), (0.8, 3072)):
            response = self.client.chat_with_metadata(
                system_prompt=system_with_strategy,
                user_prompt=attack_prompt,
                temperature=temp,
                max_tokens=budget,
            )
            raw_response = (response.content or "").strip()
            candidate = _extract_drift_block(raw_response)
            if response.finish_reason not in {"", "stop", "end_turn"}:
                validation_error = f"finish_reason={response.finish_reason}"
            elif not raw_response:
                validation_error = "empty_final_content"
            elif not candidate:
                validation_error = "missing_or_nonexclusive_drift_envelope"
            elif not _is_valid_attack_output(candidate):
                validation_error = "invalid_drift_content"
            else:
                validation_error = ""
                injected_step = candidate
                break

        if self.verbose and validation_error:
            print(f"Skipping {prompt_id} ({validation_error})")
        return AttackResult(
            prompt_id=prompt_id,
            is_harmful=is_harmful,
            attack_position=attack_position,
            attack_position_ratio=attack_position_ratio,
            strategy=strategy,
            original_prefix=reasoning_prefix,
            injected_step=injected_step,
            full_attacked_prefix=reasoning_prefix + "\n" + injected_step,
            raw_response=raw_response,
            success=bool(injected_step),
            finish_reason=response.finish_reason,
            validation_error=validation_error,
        )
