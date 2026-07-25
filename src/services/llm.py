from typing import Protocol

from openai import OpenAI

from src.config import Intent, LLMProvider, settings

_ROUTER_SYSTEM = """
    You are an intent router for an HR assistant. Classify the user's message as exactly one word: \n\n
    - policy: a question about HR policy (leave rules, benefits, WFH, payroll). \n
    - action: a request to perform an HR operation (check leave balance, apply for leave, fetch a payslip).\n
    - ambiguous: unclear, or a mix of both.\n
    Reply with only the label.
"""


class LLM(Protocol):
    def classify_intent(self, message: str) -> Intent | None:
        pass

    def complete(self, system: str, user: str) -> str | None:
        pass


def _parse_intent(text: str) -> Intent:
    try:
        return Intent(text.strip().lower())
    except ValueError:
        return Intent.AMBIGUOUS


class OpenAILLM:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def classify_intent(self, message: str) -> Intent:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _ROUTER_SYSTEM},
                {"role": "user", "content": message},
            ],
            temperature=0,
            max_tokens=6,
        )
        return _parse_intent(resp.choices[0].message.content or "")

    def complete(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content or ""


def get_llm() -> LLM:
    if settings.llm_provider == LLMProvider.OPENAI:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return OpenAILLM(settings.openai_api_key, settings.router_model)
    raise NotImplementedError(f"provider {settings.llm_provider.value} not wired yet")
