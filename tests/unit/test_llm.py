import pytest
from src.config import Intent, LLMProvider, settings
from src.services.llm import _parse_intent, get_llm


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("policy", Intent.POLICY),
        ("ACTION\n", Intent.ACTION),
        ("  ambiguous ", Intent.AMBIGUOUS),
        ("no idea", Intent.AMBIGUOUS),
        ("", Intent.AMBIGUOUS),
    ],
)
def test_parse_intent_maps_labels(raw, expected):
    assert _parse_intent(raw) == expected


def test_get_llm_requires_api_key(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", LLMProvider.OPENAI)
    monkeypatch.setattr(settings, "openai_api_key", None)

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        get_llm()
