from dataclasses import dataclass, field

from src.config import Intent
from src.schemas import Citation
from src.services.rag import Embedder, Vector, cosine


@dataclass
class CacheEntry:
    response: str
    intent: Intent
    citations: list[Citation] = field(default_factory=list)


class SemanticCache:
    """Caches grounded answers by query embedding so paraphrased repeats skip the LLM.

    A lookup costs one small embedding call; a hit then avoids the router, sub-agent, and
    summary calls entirely — the biggest lever in the cost-optimisation story."""

    def __init__(self, embedder: Embedder, threshold: float) -> None:
        self._embedder = embedder
        self._threshold = threshold
        self._entries: list[tuple[Vector, CacheEntry]] = []

    def lookup(self, query: str) -> tuple[Vector, CacheEntry | None]:
        """Embed the query and return (query_vector, nearest entry above threshold or None).

        The vector is returned so the caller can store a miss without re-embedding."""
        query_vec = self._embedder.embed([query])[0]
        if not self._entries:
            return query_vec, None
        entry, score = max(
            ((entry, cosine(query_vec, vec)) for vec, entry in self._entries),
            key=lambda pair: pair[1],
        )
        return query_vec, (entry if score >= self._threshold else None)

    def store(self, query_vec: Vector, entry: CacheEntry) -> None:
        self._entries.append((query_vec, entry))
