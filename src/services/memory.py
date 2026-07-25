from pydantic import BaseModel, Field

from src.schemas import TraceStep
from src.services.llm import LLM

_SUMMARY_SYSTEM = """
Maintain a short running summary of an HR chat (3-4 sentences max). Given the current summary
and the latest exchange, return an updated summary that keeps durable details the user may
refer back to — dates, day counts, the topic, any pending request. Drop chit-chat and reply
with the summary text only.
"""


class SessionState(BaseModel):
    summary: str = ""
    facts: dict = Field(default_factory=dict)
    last_trace: list[TraceStep] = Field(default_factory=list)


class SessionStore:
    """In-memory per-session state. Swap for Redis/Postgres behind this interface later."""

    def __init__(self) -> None:
        self._states: dict[str, SessionState] = {}

    def get(self, session_id: str) -> SessionState | None:
        return self._states.get(session_id)

    def load(self, session_id: str) -> SessionState:
        return self._states.get(session_id) or SessionState()

    def save(self, session_id: str, state: SessionState) -> None:
        self._states[session_id] = state


def update_summary(llm: LLM, summary: str, user_message: str, assistant_message: str) -> str:
    """Fold the latest exchange into the rolling summary (one cheap LLM call).

    Sending a bounded summary to the agents instead of the full transcript keeps the context
    window small — the core of the cost-optimisation story."""
    prompt = (
        f"Current summary:\n{summary or '(none yet)'}\n\n"
        f"Latest exchange:\nUser: {user_message}\nAssistant: {assistant_message}"
    )
    return llm.complete(_SUMMARY_SYSTEM, prompt) or summary
