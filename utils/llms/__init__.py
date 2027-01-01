"""Lazy clients for the GPT runner and the interactive evaluator."""

from .constant import (
    DEFAULT_TEMPERATURE,
    DEFAULT_MAX_TOKENS,
    COMMIT_TYPES,
    RESPONSE_SCHEMA,
    OPENAI_STRUCTURED_OUTPUT_FORMAT,
    LMSTUDIO_STRUCTURED_OUTPUT_FORMAT,
)


def openai_api_call(*args, **kwargs):
    from .openai import api_call as request

    return request(*args, **kwargs)


def lmstudio_api_call(*args, **kwargs):
    from .lmstudio import api_call as request

    return request(*args, **kwargs)


def api_call(
    provider: str,
    model_name: str,
    commit: str,
    system_prompt: str,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    api_key: str = "",
) -> list[str]:
    """Dispatch to the selected provider with its existing generation defaults."""
    if provider == "openai":
        return openai_api_call(
            api_key=api_key, commit=commit, system_prompt=system_prompt,
            model=model_name, temperature=temperature,
        )
    if provider == "lmstudio":
        return lmstudio_api_call(
            model_name=model_name, commit=commit, system_prompt=system_prompt,
            temperature=temperature, max_tokens=max_tokens,
        )
    raise ValueError(f"Invalid provider: {provider}")


__all__ = [
    "api_call",  # Unified API call (primary interface)
    "DEFAULT_TEMPERATURE",
    "DEFAULT_MAX_TOKENS",
    "COMMIT_TYPES",
    "RESPONSE_SCHEMA",
    "OPENAI_STRUCTURED_OUTPUT_FORMAT",
    "LMSTUDIO_STRUCTURED_OUTPUT_FORMAT",
]
