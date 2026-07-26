import json
from typing import Any, Protocol, cast

from openai import OpenAI

from src.config import Intent, LLMProvider, settings
from src.schemas import ToolCall
from src.services.observability import CostMeter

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

    def choose_tool(
        self, system: str, user: str, tools: list[dict]
    ) -> ToolCall | str: ...


def _parse_intent(text: str) -> Intent:
    try:
        return Intent(text.strip().lower())
    except ValueError:
        return Intent.AMBIGUOUS


class OpenAILLM:
    def __init__(
        self, api_key: str, model: str, meter: CostMeter | None = None
    ) -> None:
        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._meter = meter

    def _record(self, usage) -> None:
        if self._meter and usage:
            self._meter.record(
                self._model, usage.prompt_tokens, usage.completion_tokens
            )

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
        self._record(resp.usage)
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
        self._record(resp.usage)
        return resp.choices[0].message.content or ""

    def choose_tool(self, system: str, user: str, tools: list[dict]) -> ToolCall | str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tools=cast(Any, tools),  # valid tool-param dicts; SDK TypedDict can't be inferred
            tool_choice="auto",
            temperature=0,
        )
        self._record(resp.usage)
        message = resp.choices[0].message
        for call in message.tool_calls or []:
            if call.type == "function":
                return ToolCall(
                    name=call.function.name,
                    arguments=json.loads(call.function.arguments or "{}"),
                )
        return message.content or ""


def get_llm(meter: CostMeter | None = None) -> LLM:
    if settings.llm_provider == LLMProvider.OPENAI:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return OpenAILLM(settings.openai_api_key, settings.router_model, meter)
    raise NotImplementedError(f"provider {settings.llm_provider.value} not wired yet")
