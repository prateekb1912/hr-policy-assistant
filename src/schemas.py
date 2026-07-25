from pydantic import BaseModel, Field

from src.config import AgentName, ErrorClass, Intent, ToolName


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


class Cost(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    usd: float = 0.0


class ChatResponse(BaseModel):
    session_id: str
    intent: Intent
    response: str
    trace: list[TraceStep]
    citations: list[Citation] = []
    cost: Cost = Field(default_factory=Cost)


class SessionTrace(BaseModel):
    session_id: str
    trace: list[TraceStep]


class LeaveBalanceArgs(BaseModel):
    pass  # operates on the current user; no args needed


class ApplyLeaveArgs(BaseModel):
    start_date: str = Field(description="ISO date, e.g. 2026-06-15", pattern=r"^\d{4}-\d{2}-\d{2}$")
    days: int = Field(gt=0, description="number of leave days to book")


class FetchPayslipArgs(BaseModel):
    month: str = Field(description="pay month as YYYY-MM", pattern=r"^\d{4}-\d{2}$")


class ToolResult(BaseModel):
    tool: ToolName
    ok: bool
    data: dict | None = None
    error: str | None = None
    error_class: ErrorClass | None = None
    attempts: int = 1


class ToolCall(BaseModel):
    name: str
    arguments: dict = {}
