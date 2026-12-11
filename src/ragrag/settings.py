"""Local configuration; credentials never enter experiment artifacts."""

import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "false")


def provider_settings() -> dict[str, str]:
    local = dotenv_values(ROOT / ".env.local", encoding="utf-8-sig")
    source = os.environ.get("RAGRAG_CREDENTIALS_FILE") or local.get("RAGRAG_CREDENTIALS_FILE")
    values = dict(dotenv_values(source, encoding="utf-8-sig")) if source else {}
    llm_source = os.environ.get("RAGRAG_LLM_CREDENTIALS_FILE") or local.get("RAGRAG_LLM_CREDENTIALS_FILE")
    if llm_source:
        llm = dotenv_values(llm_source, encoding="utf-8-sig")
        for target, alternate in (("LLM_API_KEY", "OPENAI_API_KEY"),
                                  ("LLM_BASE_URL", "OPENAI_BASE_URL"), ("LLM_MODEL", "OPENAI_MODEL")):
            values[target] = llm.get(target) or llm.get(alternate)
    values.update({k: v for k, v in local.items() if v})
    for key in values.keys() | {"LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY",
                               "EMBEDDING_MODEL", "EMBEDDING_BASE_URL", "EMBEDDING_API_KEY"}:
        if os.environ.get(key):
            values[key] = os.environ[key]
    required = ["LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY",
                "EMBEDDING_MODEL", "EMBEDDING_BASE_URL", "EMBEDDING_API_KEY"]
    missing = [key for key in required if not values.get(key)]
    if missing:
        raise ValueError(f"Missing local settings: {', '.join(missing)}")
    return {k: str(v) for k, v in values.items() if v is not None}


def chat_kwargs(model: str, max_tokens: int, *, json_mode=False) -> dict:
    kwargs = {"max_tokens": max_tokens}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if model.startswith("kimi-") or "deepseek" in model.lower():
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    return kwargs
