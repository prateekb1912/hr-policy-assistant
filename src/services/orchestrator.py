import time
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config import AgentName, Intent
from src.schemas import ChatResponse, TraceStep
from src.services.llm import LLM, get_llm


class AgentState(TypedDict):
    message: str
    session_id: str
    intent: Intent | None
    response: str | None
    facts: dict
    trace: Annotated[list[TraceStep], add]  # nodes append; reducer concatenates


class Orchestrator:
    """Router → sub-agent graph. Owns the LLM, builds the graph, runs a turn."""

    def __init__(self, llm: LLM | None = None) -> None:
        self._llm = llm
        self._graph = self._build_graph()

    @property
    def llm(self) -> LLM:
        # Resolved lazily so the app — and its /health probe — boots without credentials.
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    @staticmethod
    def _step(agent: AgentName, input_: str, output: str, started: float) -> TraceStep:
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return TraceStep(
            agent=agent, input=input_, output=output, latency_ms=latency_ms
        )

    def _route(self, state: AgentState) -> dict:
        started = time.perf_counter()
        intent = self.llm.classify_intent(state["message"]) or Intent.AMBIGUOUS
        return {
            "intent": intent,
            "trace": [
                self._step(AgentName.ROUTER, state["message"], intent.value, started)
            ],
        }

    def _policy(self, state: AgentState) -> dict:
        # Stub: grounded RAG retrieval arrives in the policy chunk.
        started = time.perf_counter()
        answer = f"[policy] would answer from policy docs: {state['message']}"
        return {
            "response": answer,
            "trace": [
                self._step(AgentName.POLICY_AGENT, state["message"], answer, started)
            ],
        }

    def _action(self, state: AgentState) -> dict:
        # Stub: real tool-calling arrives in the action chunk.
        started = time.perf_counter()
        answer = f"[action] would call an HR tool for: {state['message']}"
        return {
            "response": answer,
            "trace": [
                self._step(AgentName.ACTION_AGENT, state["message"], answer, started)
            ],
        }

    @staticmethod
    def _select_agent(state: AgentState) -> str:
        if state["intent"] == Intent.ACTION:
            return AgentName.ACTION_AGENT.value
        return AgentName.POLICY_AGENT.value

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node(AgentName.ROUTER.value, self._route)
        graph.add_node(AgentName.POLICY_AGENT.value, self._policy)
        graph.add_node(AgentName.ACTION_AGENT.value, self._action)

        graph.add_edge(START, AgentName.ROUTER.value)
        graph.add_conditional_edges(
            AgentName.ROUTER.value,
            self._select_agent,
            {
                AgentName.POLICY_AGENT.value: AgentName.POLICY_AGENT.value,
                AgentName.ACTION_AGENT.value: AgentName.ACTION_AGENT.value,
            },
        )
        graph.add_edge(AgentName.POLICY_AGENT.value, END)
        graph.add_edge(AgentName.ACTION_AGENT.value, END)
        return graph.compile()

    def run(self, message: str, session_id: str = "default") -> ChatResponse:
        result = self._graph.invoke(
            {
                "message": message,
                "session_id": session_id,
                "intent": None,
                "response": None,
                "facts": {},
                "trace": [],
            }
        )
        return ChatResponse(
            session_id=session_id,
            intent=result["intent"],
            response=result["response"],
            trace=result["trace"],
        )
