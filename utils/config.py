"""Configuration for the offline construction stage."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def _load():
    if not _CONFIG_PATH.is_file():
        raise FileNotFoundError("For stage 01, copy config/config.example.yaml to config/config.yaml.")
    import yaml

    with _CONFIG_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_agent_config(provider: str = "deepseek") -> dict:
    """Read only the selected provider's credentials."""
    cfg = _load().get("agent", {}).get(provider)
    if not cfg or not cfg.get("base_url"):
        raise ValueError(f"Configure agent.{provider}.base_url in config/config.yaml.")
    key_name = "DS_KEY" if provider == "siliconflow" else f"{provider.upper()}_API_KEY"
    return {
        "api_key": os.getenv(key_name) or cfg.get("api_key", ""),
        "base_url": cfg["base_url"],
        "model": cfg.get("model", ""),
    }


def get_target_model_default_path() -> str:
    path = _load().get("target_model", {}).get("default_path")
    if not path:
        raise ValueError("Set MODEL_PATH to a local model directory before running stage 01.")
    return str(PROJECT_ROOT / Path(path).expanduser())
