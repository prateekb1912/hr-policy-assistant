from dataclasses import dataclass

from src.config import ErrorClass, ToolName
from src.services.llm import LLM
from src.services.tools import execute, openai_tools

_SELECT_SYSTEM = """
You are an HR assistant that performs actions for the current user via tools.
Always call the tool that matches the request, passing the values the user gave even if they
look unusual — the backend validates and reports any problem, so never pre-judge or refuse.
Use ISO dates (YYYY-MM-DD) and months (YYYY-MM). Only if the request is clearly not one of
the available HR actions, briefly say so instead of calling a tool.
"""

_FORMAT_SYSTEM = """
Write a short, friendly confirmation to the user from the tool result. State the key facts
(numbers, dates, ids) plainly. Do not add anything beyond the result.
"""

_UNAVAILABLE = "The HR system is temporarily unavailable — please try again in a moment."


@dataclass
class ActionResult:
    answer: str
    tool: ToolName | None = None
    ok: bool | None = None


class ActionAgent:
    """Turns a request into a tool call, runs it, and phrases the result (or the failure)."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def act(self, message: str, context: str = "") -> ActionResult:
        preamble = f"Conversation so far:\n{context}\n\n" if context else ""
        choice = self._llm.choose_tool(_SELECT_SYSTEM, f"{preamble}Request: {message}", openai_tools())
        if isinstance(choice, str):
            # The model answered / asked to clarify instead of calling a tool.
            return ActionResult(answer=choice or "I can't help with that action.")

        try:
            tool = ToolName(choice.name)
        except ValueError:
            return ActionResult(answer=f"I don't have a tool called {choice.name!r}.")

        result = execute(tool, choice.arguments)
        if result.ok:
            answer = self._llm.complete(
                _FORMAT_SYSTEM, f"{preamble}Request: {message}\nResult: {result.data}"
            )
            return ActionResult(answer=answer or str(result.data), tool=tool, ok=True)

        # Recoverable failures exhausted their retries — a transient, retry-later message.
        if result.error_class == ErrorClass.RECOVERABLE:
            return ActionResult(answer=_UNAVAILABLE, tool=tool, ok=False)

        # Unrecoverable: the tool's error text is already user-facing, so relay it directly
        # rather than round-trip through the model (which inverted "18 left / 99 requested").
        return ActionResult(answer=f"Sorry, I couldn't do that — {result.error}", tool=tool, ok=False)
