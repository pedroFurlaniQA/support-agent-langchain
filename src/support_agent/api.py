"""HTTP API: chat, streaming chat, approvals and health."""
from __future__ import annotations

import json
from collections.abc import Iterator
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .guards import MAX_INPUT_CHARS
from .service import ChatResponse, ProvidersUnavailableError, SupportService, UnknownThreadError


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_INPUT_CHARS * 2)
    thread_id: str | None = Field(None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class Decision(BaseModel):
    approve: bool
    note: str = Field("", max_length=500)


@lru_cache
def get_service() -> SupportService:
    return SupportService()


app = FastAPI(title="Support agent", version="0.1.0")


@app.exception_handler(ProvidersUnavailableError)
def providers_down(_, exc: ProvidersUnavailableError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/health")
def health(service: SupportService = Depends(get_service)) -> dict:
    return service.health()


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, service: SupportService = Depends(get_service)) -> ChatResponse:
    return service.ask(request.message, request.thread_id)


@app.post("/chat/stream")
def chat_stream(request: ChatRequest, service: SupportService = Depends(get_service)) -> StreamingResponse:
    def events() -> Iterator[str]:
        for event in service.stream(request.message, request.thread_id):
            yield f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/threads/{thread_id}/decision", response_model=ChatResponse)
def decide(thread_id: str, decision: Decision, service: SupportService = Depends(get_service)) -> ChatResponse:
    try:
        return service.decide(thread_id, decision.approve, decision.note)
    except UnknownThreadError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
