from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request

from src.schemas import ChatRequest, ChatResponse, SessionTrace
from src.services.orchestrator import Orchestrator

router = APIRouter()


def _orchestrator(request: Request) -> Orchestrator:
    return request.app.state.orchestrator


OrchestratorDep = Annotated[Orchestrator, Depends(_orchestrator)]


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, orchestrator: OrchestratorDep) -> ChatResponse:
    session_id = payload.session_id or str(uuid4())
    return orchestrator.run(payload.message, session_id)


@router.get("/sessions/{session_id}/trace", response_model=SessionTrace)
def session_trace(session_id: str, orchestrator: OrchestratorDep) -> SessionTrace:
    trace = orchestrator.get_trace(session_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"unknown session {session_id!r}")
    return SessionTrace(session_id=session_id, trace=trace)
