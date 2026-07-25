import pytest
from src.config import Intent
from src.services.orchestrator import Orchestrator


class StubLLM:
    """Test double: deterministic keyword routing so graph wiring is exercised
    without calling OpenAI."""

    _ACTION_WORDS = ("apply", "balance", "payslip", "cancel", "book", "request", "submit")

    def classify_intent(self, message: str) -> Intent:
        text = message.lower()
        if any(word in text for word in self._ACTION_WORDS):
            return Intent.ACTION
        return Intent.POLICY


@pytest.fixture
def orchestrator():
    return Orchestrator(StubLLM())
