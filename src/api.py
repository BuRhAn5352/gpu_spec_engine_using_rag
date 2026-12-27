"""FastAPI service for the local GPU Spec RAG engine""" 

from __future__ import annotations

import time
import pickle
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.graph import ANSWER_MODEL, FAST_MODEL, answer_question
from src.ingest import EMBEDDING_MODEL, INDEX_DIR, build_index

ROOT = Path(__file__).resolve().parents[1]

app = FastAPI(title="Self-Correcting GPU Spec RAG", version="1.0.0")


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Citation(BaseModel):
    id: int
    content: str
    source_file: str
    page: int
    section: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    trace_steps: list[str]
    retry_count: int
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    chunk_count: int
    models: dict[str, str]


def _index_chunk_count() -> int:
    """Read local index metadata without initializing a Cloudflare client"""
    chunks_path = INDEX_DIR / "chunks.pkl"
    if not chunks_path.exists():
        return 0
    try:
        with chunks_path.open("rb") as handle:
            chunks = pickle.load(handle)
        return len(chunks) if isinstance(chunks, list) else 0
    except Exception:
        return 0


@app.get("/")
def home() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    artifacts = [INDEX_DIR / "faiss.index", INDEX_DIR / "bm25.pkl", INDEX_DIR / "chunks.pkl"]
    chunk_count = _index_chunk_count()
    return HealthResponse(
        status="ok",
        index_ready=all(path.exists() for path in artifacts) and chunk_count > 0,
        chunk_count=chunk_count,
        models={"embedding": EMBEDDING_MODEL, "fast": FAST_MODEL, "synthesis": ANSWER_MODEL},
    )


@app.post("/ingest")
def ingest() -> dict[str, int | str]:
    try:
        return {"status": "ok", **build_index()}
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    started = time.perf_counter()
    try:
        state = answer_question(request.question)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        if getattr(error, "status_code", None) == 429:
            raise HTTPException(status_code=429, detail=str(error)) from error
        raise HTTPException(status_code=502, detail=f"{type(error).__name__}: {error}") from error
    answer = str(state["generation"]).strip()
    if not answer:
        raise HTTPException(status_code=502, detail="The synthesis model returned an empty answer.")
    return QueryResponse(answer=answer, citations=state["citations"], trace_steps=state["trace_steps"], retry_count=int(state["retry_count"]), latency_ms=round((time.perf_counter() - started) * 1000))
