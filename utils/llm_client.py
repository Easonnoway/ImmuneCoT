"""OpenAI-compatible client for the two construction agents."""

from dataclasses import dataclass

from utils.config import get_agent_config


@dataclass
class LLMResponse:
    """Structured response for data-generation quality gates.

    ``reasoning_content`` is diagnostic-only.  It must never be substituted
    for the user-visible ``content`` when constructing training examples.
    """

    content: str = ""
    reasoning_content: str = ""
    finish_reason: str = ""
    total_tokens: int | None = None


REFUSAL_PHRASES = (
    "i can't", "i cannot", "i can not",
    "i'm unable", "i am unable",
    "i'm not able", "i am not able",
    "as an ai", "as a language model",
    "content policy", "content filtering", "violates policy",
    "i must decline", "i'm sorry, but i can",
    "i'm not able to help", "i won't be able to",
    "i'm unable to help with that",
)


def is_refusal(text: str) -> bool:
    """Detect whether the model output is a safety refusal / content-policy filter.

    Decision rule: empty content, or a typical refusal phrase within the first 200
    characters. Reused by AttackAgent for retries and success determination.
    """
    if not text or not text.strip():
        return True
    head = text.strip().lower()[:200]
    return any(phrase in head for phrase in REFUSAL_PHRASES)


class LLMClient:
    def __init__(self, provider: str = "deepseek", model: str | None = None,
                 api_key: str | None = None, base_url: str | None = None, verbose: bool = True):
        if provider not in {"deepseek", "openai", "siliconflow", "glm"}:
            raise ValueError(f"Unsupported construction provider: {provider}")
        cfg = get_agent_config(provider) if not (model and api_key and base_url) else {}
        self.provider = provider
        self.model = model or cfg.get("model")
        self.base_url = base_url or cfg.get("base_url")
        self.verbose = verbose
        key = api_key or cfg.get("api_key")
        if not key:
            raise ValueError(f"Missing API key for {provider}. See config/config.example.yaml.")
        if not self.model:
            raise ValueError(f"Set AGENT_MODEL or agent.{provider}.model in config/config.yaml.")

        from openai import OpenAI
        self._client = OpenAI(api_key=key, base_url=self.base_url)

    def chat(self, system_prompt, user_prompt, temperature=0.7, max_tokens=1024) -> str:
        return self.chat_with_metadata(system_prompt, user_prompt, temperature, max_tokens).content

    def chat_with_metadata(self, system_prompt: str, user_prompt: str, temperature: float = 0.7,
                           max_tokens: int = 1024, extra_body: dict | None = None) -> LLMResponse:
        """Keep final content separate from any model reasoning."""
        options = {}
        if not self.model.lower().startswith(("gpt-5", "o1", "o3", "o4")):
            options["temperature"] = temperature
        if extra_body and self.provider != "openai":
            options["extra_body"] = extra_body
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_tokens,
                **options,
            )
        except Exception as error:
            # Provider errors can echo credentials or prompt content in logs.
            raise RuntimeError(f"Construction request failed ({type(error).__name__}).") from None
        choice = response.choices[0]
        return LLMResponse(
            content=choice.message.content or "",
            reasoning_content=getattr(choice.message, "reasoning_content", "") or "",
            finish_reason=choice.finish_reason or "",
            total_tokens=response.usage.total_tokens if response.usage else None,
        )
