import inspect
import subprocess
import sys

import pytest


def test_importing_evaluation_does_not_load_providers():
    code = """
import sys
import utils.prompt, utils.eval, utils.llms
assert "utils.llms.constant" in sys.modules
assert not {"utils.llms.openai", "utils.llms.lmstudio", "torch"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_utils_public_exports_are_unchanged() -> None:
    import utils

    assert utils.__all__ == ["load_model_and_tokenizer", "get_prediction", "api_call", "calculate_metrics"]


def test_llms_public_exports_are_unchanged() -> None:
    import utils.llms as llms

    assert llms.__all__ == [
        "api_call", "DEFAULT_TEMPERATURE", "DEFAULT_MAX_TOKENS", "COMMIT_TYPES",
        "RESPONSE_SCHEMA", "OPENAI_STRUCTURED_OUTPUT_FORMAT", "LMSTUDIO_STRUCTURED_OUTPUT_FORMAT",
    ]


def test_utils_public_callables_still_resolve() -> None:
    import utils

    public_callables = (
        utils.load_model_and_tokenizer,
        utils.get_prediction,
        utils.api_call,
        utils.calculate_metrics,
    )

    assert all(callable(public_callable) for public_callable in public_callables)


def test_unified_api_call_signature_is_unchanged() -> None:
    import utils.llms as llms

    signature = inspect.signature(llms.api_call)

    assert str(signature) == (
        "(provider: str, model_name: str, commit: str, system_prompt: str, "
        "temperature: float = 0.3, max_tokens: int = 16384, api_key: str = '') "
        "-> list[str]"
    )


def test_unified_api_call_invalid_provider_message_is_unchanged() -> None:
    import utils.llms as llms

    with pytest.raises(ValueError) as raised:
        _ = llms.api_call(
            provider="invalid",
            model_name="model",
            commit="commit",
            system_prompt="prompt",
        )

    assert str(raised.value) == "Invalid provider: invalid"


def test_provider_call_aliases_still_resolve() -> None:
    import utils.llms as llms

    assert callable(llms.openai_api_call)
    assert callable(llms.lmstudio_api_call)
