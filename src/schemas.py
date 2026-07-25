from pydantic import BaseModel

from src.config import AgentName, Intent


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class TraceStep(BaseModel):
    agent: AgentName
    input: str
    output: str
    latency_ms: float


class Citation(BaseModel):
    chunk_id: int
    snippet: str


class ChatResponse(BaseModel):
    session_id: str
    intent: Intent
    response: str
    trace: list[TraceStep]
    citations: list[Citation] = []
