import math
import re
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI
from pypdf import PdfReader

from src.config import settings
from src.services.observability import CostMeter

Vector = list[float]

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_HEADING_MAX_CHARS = 60


@dataclass(frozen=True)
class Chunk:
    id: int
    text: str


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


def load_pdf_text(path: str) -> str:
    """Extract the full text of a PDF, page after page."""
    reader = PdfReader(path)
    return "\n".join(page.extract_text() for page in reader.pages)


def _looks_like_heading(line: str) -> bool:
    """A short line that doesn't end like a sentence — e.g. a section title pulled out of
    the PDF ('Annual Leave'). Used to stop one section bleeding into the next."""
    return 0 < len(line) <= _HEADING_MAX_CHARS and line[-1] not in ".!?,;:"


def _sections(text: str) -> list[tuple[str, str]]:
    """Split extracted text into (heading, body) sections at heading lines. A document
    with no detectable headings yields a single ('', whole-text) section."""
    sections: list[tuple[str, str]] = []
    heading = ""
    body: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _looks_like_heading(line):
            if heading or body:
                sections.append((heading, " ".join(body)))
            heading, body = line, []
        else:
            body.append(line)
    if heading or body:
        sections.append((heading, " ".join(body)))
    return sections


def _pack_sentences(text: str, max_chars: int, overlap: int) -> list[str]:
    sentences = _SENTENCE_BOUNDARY.split(text.strip())
    chunks: list[str] = []
    start = 0
    while start < len(sentences):
        end, size = start, 0
        while end < len(sentences):
            addition = len(sentences[end]) + 1  # + separating space
            if end > start and size + addition > max_chars:
                break
            size += addition
            end += 1
        chunks.append(" ".join(sentences[start:end]))
        if end >= len(sentences):
            break
        start = max(end - overlap, start + 1)  # step back for overlap, always progress
    return chunks


def chunk_text(text: str, *, max_chars: int = 600, overlap_sentences: int = 1) -> list[str]:
    """Chunk flowing text (e.g. extracted from a PDF) for retrieval.

    Splits at heading lines so a chunk never straddles two topics, prefixes each chunk with
    its section heading so the heading's terms help it match, then packs sentences up to
    max_chars within a section with a sentence of overlap between chunks."""
    text = re.sub(r"[ \t]+", " ", text)
    chunks: list[str] = []
    for heading, body in _sections(text):
        body = body.strip()
        if not body:
            continue
        prefix = f"{heading}\n" if heading else ""
        budget = max(max_chars - len(prefix), 1)
        for packed in _pack_sentences(body, budget, overlap_sentences):
            chunks.append(prefix + packed)
    return chunks


def _cosine(a: Vector, b: Vector) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[Vector]: ...


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str, meter: CostMeter | None = None) -> None:
        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._meter = meter

    def embed(self, texts: list[str]) -> list[Vector]:
        resp = self._client.embeddings.create(model=self._model, input=texts)
        if self._meter and resp.usage:
            self._meter.record(self._model, resp.usage.prompt_tokens, 0)
        return [item.embedding for item in resp.data]


def get_embedder(meter: CostMeter | None = None) -> Embedder:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required for embeddings")
    return OpenAIEmbedder(settings.openai_api_key, settings.embedding_model, meter)


class PolicyIndex:
    """In-memory cosine index over the policy corpus. Sits behind a stable interface
    so a managed vector store (FAISS/Chroma) can drop in later without touching agents."""

    def __init__(self, chunks: list[Chunk], vectors: list[Vector], embedder: Embedder) -> None:
        self._chunks = chunks
        self._vectors = vectors
        self._embedder = embedder

    @classmethod
    def from_text(cls, text: str, embedder: Embedder, **chunk_kwargs) -> "PolicyIndex":
        texts = chunk_text(text, **chunk_kwargs)
        chunks = [Chunk(id=i, text=t) for i, t in enumerate(texts)]
        vectors = embedder.embed(texts) if texts else []
        return cls(chunks, vectors, embedder)

    @classmethod
    def from_pdf(cls, path: str, embedder: Embedder, **chunk_kwargs) -> "PolicyIndex":
        return cls.from_text(load_pdf_text(path), embedder, **chunk_kwargs)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[ScoredChunk]:
        """Top-k chunks scoring at or above the threshold, best first. An empty list
        means nothing is grounded — the policy agent must decline rather than invent."""
        top_k = settings.retrieval_top_k if top_k is None else top_k
        threshold = settings.retrieval_score_threshold if threshold is None else threshold
        if not self._chunks:
            return []

        query_vec = self._embedder.embed([query])[0]
        scored = [
            ScoredChunk(chunk=c, score=_cosine(query_vec, v))
            for c, v in zip(self._chunks, self._vectors)
        ]
        scored.sort(key=lambda s: s.score, reverse=True)
        return [s for s in scored[:top_k] if s.score >= threshold]
