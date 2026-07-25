import time
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config import AgentName, Intent, settings
from src.schemas import ChatResponse, Citation, TraceStep
from src.services.action_agent import ActionAgent
from src.services.cache import CacheEntry, SemanticCache
from src.services.llm import LLM, get_llm
from src.services.memory import SessionState, SessionStore, update_summary
from src.services.observability import CostMeter
from src.services.policy_agent import PolicyAgent
from src.services.rag import PolicyIndex, get_embedder


class AgentState(TypedDict):
    message: str
    session_id: str
    intent: Intent | None
    response: str | None
    facts: dict
    context: str  # rolling summary of prior turns, injected into the sub-agents
    citations: list[Citation]
    trace: Annotated[list[TraceStep], add]  # nodes append; reducer concatenates


class Orchestrator:
    """Router → sub-agent graph. Owns the LLM and policy agent, builds the graph, runs a turn."""

    def __init__(
        self,
        llm: LLM | None = None,
        policy_agent: PolicyAgent | None = None,
        action_agent: ActionAgent | None = None,
    ) -> None:
        self._llm = llm
        self._policy_agent = policy_agent
        self._action_agent = action_agent
        self._cache: SemanticCache | None = None
        self._sessions = SessionStore()
        self._meter = CostMeter()
        self._graph = self._build_graph()

    @property
    def llm(self) -> LLM:
        # Resolved lazily so the app — and its /health probe — boots without credentials.
        if self._llm is None:
            self._llm = get_llm(self._meter)
        return self._llm

    @property
    def policy_agent(self) -> PolicyAgent:
        # Building the index embeds the corpus, so defer it until a policy turn runs.
        if self._policy_agent is None:
            index = PolicyIndex.from_pdf(settings.policy_doc_path, get_embedder(self._meter))
            self._policy_agent = PolicyAgent(index, self.llm)
        return self._policy_agent

    @property
    def action_agent(self) -> ActionAgent:
        if self._action_agent is None:
            self._action_agent = ActionAgent(self.llm)
        return self._action_agent

    @property
    def cache(self) -> SemanticCache:
        if self._cache is None:
            self._cache = SemanticCache(get_embedder(self._meter), settings.cache_threshold)
        return self._cache

    @staticmethod
    def _step(agent: AgentName, input_: str, output: str, started: float) -> TraceStep:
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return TraceStep(
            agent=agent, input=input_, output=output, latency_ms=latency_ms
        )

    def _route(self, state: AgentState) -> dict:
        started = time.perf_counter()
        message = state["message"]
        intent = self.llm.classify_intent(message) or Intent.AMBIGUOUS
        step = self._step(AgentName.ROUTER, message, intent.value, started)
        return {"intent": intent, "trace": [step]}

    def _policy(self, state: AgentState) -> dict:
        started = time.perf_counter()
        message = state["message"]
        result = self.policy_agent.answer(message, state["context"])
        step = self._step(AgentName.POLICY_AGENT, message, result.answer, started)
        return {"response": result.answer, "citations": result.citations, "trace": [step]}

    def _action(self, state: AgentState) -> dict:
        started = time.perf_counter()
        message = state["message"]
        result = self.action_agent.act(message, state["context"])
        step = self._step(AgentName.ACTION_AGENT, message, result.answer, started)
        return {"response": result.answer, "trace": [step]}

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
        started = time.perf_counter()
        state = self._sessions.load(session_id)
        self._meter.reset()

        # Semantic cache check (pre-routing): a hit skips the router, sub-agent, and summary.
        query_vec = None
        if settings.cache_enabled:
            query_vec, hit = self.cache.lookup(message)
            if hit is not None:
                step = self._step(AgentName.CACHE, message, hit.response, started)
                self._sessions.save(
                    session_id,
                    SessionState(summary=state.summary, facts=state.facts, last_trace=[step]),
                )
                return ChatResponse(
                    session_id=session_id,
                    intent=hit.intent,
                    response=hit.response,
                    trace=[step],
                    citations=hit.citations,
                    cost=self._meter.snapshot(),
                )

        result = self._graph.invoke(
            {
                "message": message,
                "session_id": session_id,
                "intent": None,
                "response": None,
                "facts": state.facts,
                "context": state.summary,
                "citations": [],
                "trace": [],
            }
        )
        response = result["response"] or ""
        summary = update_summary(self.llm, state.summary, message, response)
        self._sessions.save(
            session_id,
            SessionState(summary=summary, facts=state.facts, last_trace=result["trace"]),
        )
        # Only grounded policy answers are cacheable — action results are stateful.
        if query_vec is not None and result["intent"] == Intent.POLICY and result["citations"]:
            entry = CacheEntry(response=response, intent=Intent.POLICY, citations=result["citations"])
            self.cache.store(query_vec, entry)
        return ChatResponse(
            session_id=session_id,
            intent=result["intent"],
            response=response,
            trace=result["trace"],
            citations=result["citations"],
            cost=self._meter.snapshot(),
        )

    def get_trace(self, session_id: str) -> list[TraceStep] | None:
        state = self._sessions.get(session_id)
        return None if state is None else state.last_trace
