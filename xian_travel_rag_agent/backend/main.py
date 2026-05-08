"""FastAPI backend for the Xi'an travel RAG Agent assistant."""

from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Iterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.agent import XianTravelAgent
from src.attractions import AttractionCatalog, get_catalog
from src.memory_store import MemoryStore
from src.rag import TravelRAG


app = FastAPI(title="西安旅游 RAG Agent 助手", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


@lru_cache(maxsize=1)
def get_memory_store() -> MemoryStore:
    return MemoryStore()


@lru_cache(maxsize=1)
def get_rag() -> TravelRAG:
    return TravelRAG()


@lru_cache(maxsize=1)
def get_agent() -> XianTravelAgent:
    return XianTravelAgent(rag=get_rag(), catalog=get_catalog())


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "xian-travel-rag-agent"}


@app.get("/api/recommendations")
def recommendations(limit: int = 8) -> dict[str, object]:
    catalog = get_catalog()
    return {"items": [item.to_dict() for item in catalog.recommendations(limit=limit)]}


@app.get("/api/attractions")
def attractions(keyword: str = "", level: str = "", district: str = "") -> dict[str, object]:
    catalog = get_catalog()
    items = catalog.search(keyword=keyword, level=level, district=district)
    return {
        "items": [item.to_dict() for item in items],
        "total": len(items),
        "levels": catalog.levels(),
        "districts": catalog.districts(),
    }


@app.get("/api/history")
def history(session_id: str, limit: int = 50) -> dict[str, object]:
    messages = get_memory_store().list_messages(session_id=session_id, limit=limit)
    return {"messages": [message.to_dict() for message in messages]}


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    return StreamingResponse(_stream_chat(request), media_type="text/event-stream")


def _stream_chat(request: ChatRequest) -> Iterator[str]:
    store = get_memory_store()
    try:
        store.add_message(request.session_id, "user", request.message)
        yield _sse("thinking", {"message": "思考中..."})
        time.sleep(1)

        agent = get_agent()
        memory_context = store.build_memory_context(session_id=request.session_id, limit=12)
        run = agent.prepare(request.message, memory_context=memory_context)
        answer = ""
        for chunk in agent.stream_answer(run):
            answer += chunk
            yield _sse("token", {"content": chunk})

        answer = answer.strip()
        if not answer:
            answer = "我没有生成有效回答，请换一种问法再试。"
            yield _sse("token", {"content": answer})
        store.add_message(request.session_id, "assistant", answer)
        yield _sse("done", {"answer": answer})
    except Exception as exc:
        yield _sse("error", {"message": str(exc)})


def _sse(event: str, data: dict[str, object]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
