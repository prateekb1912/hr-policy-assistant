from dataclasses import dataclass, field

from src.schemas import Citation
from src.services.llm import LLM
from src.services.rag import PolicyIndex

_SYSTEM = """
    You are an HR policy assistant. Answer the question using ONLY the numbered policy
    excerpts provided. If the excerpts do not contain the answer, say you don't have that
    information in the policy documents. Do not invent policy. Reference the excerpt
    numbers you relied on.
"""

REFUSAL = """
    I don't have that in the policy documents. Please contact HR directly.
"""

_SNIPPET_CHARS = 160


@dataclass
class PolicyAnswer:
    answer: str
    grounded: bool
    citations: list[Citation] = field(default_factory=list)


class PolicyAgent:
    """Answers policy questions strictly from retrieved excerpts, or declines."""

    def __init__(self, index: PolicyIndex, llm: LLM) -> None:
        self._index = index
        self._llm = llm

    def answer(self, query: str, context: str = "") -> PolicyAnswer:
        hits = self._index.retrieve(query)
        if not hits:
            return PolicyAnswer(answer=REFUSAL, grounded=False)

        excerpts = "\n\n".join(
            f"[{n}] {h.chunk.text}" for n, h in enumerate(hits, start=1)
        )
        preamble = f"Conversation so far:\n{context}\n\n" if context else ""
        user = f"{preamble}Policy excerpts:\n{excerpts}\n\nQuestion: {query}"
        answer = self._llm.complete(_SYSTEM, user)
        if (
            not answer
        ):  # model returned nothing — decline rather than emit an empty answer
            return PolicyAnswer(answer=REFUSAL, grounded=False)
        citations = [
            Citation(chunk_id=h.chunk.id, snippet=h.chunk.text[:_SNIPPET_CHARS])
            for h in hits
        ]
        return PolicyAnswer(answer=answer, grounded=True, citations=citations)
