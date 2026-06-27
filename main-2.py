"""FastAPI application — REST interface for the RAG pipeline."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.core.config import Settings
from src.core.interfaces import Document, RAGResponse
from src.core.pipeline import RAGPipeline

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App state
# ---------------------------------------------------------------------------

_pipeline: RAGPipeline | None = None
_settings: Settings | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _pipeline, _settings
    _settings = Settings()
    _pipeline = RAGPipeline.from_config("configs/config.yaml")
    logger.info("RAG pipeline ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="RAG Pipeline API",
    description="Production-ready Retrieval-Augmented Generation REST API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4096)
    collection: str = Field(..., min_length=1, max_length=128)
    top_k: int = Field(5, ge=1, le=20)
    filters: dict[str, Any] | None = None
    stream: bool = False


class SourceDoc(BaseModel):
    content: str
    score: float
    metadata: dict[str, Any]


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceDoc]
    query: str


class IngestRequest(BaseModel):
    documents: list[dict[str, Any]]
    collection: str


class IngestResponse(BaseModel):
    ingested: int
    ids: list[str]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest) -> QueryResponse:
    if _pipeline is None:
        raise HTTPException(503, "Pipeline not initialised")

    if req.stream:
        raise HTTPException(400, "Use /query/stream for streaming responses")

    response: RAGResponse = _pipeline.query(
        question=req.question,
        collection=req.collection,
        top_k=req.top_k,
        filters=req.filters,
    )
    return QueryResponse(
        answer=response.answer,
        sources=[
            SourceDoc(content=s.content, score=s.score, metadata=s.metadata)
            for s in response.sources
        ],
        query=response.query,
    )


@app.post("/query/stream")
async def query_stream(req: QueryRequest) -> StreamingResponse:
    if _pipeline is None:
        raise HTTPException(503, "Pipeline not initialised")

    query_embedding = _pipeline.embedder.embed_query(req.question)
    candidates = _pipeline.vector_store.similarity_search(
        query_embedding,
        collection=req.collection,
        top_k=req.top_k,
        filters=req.filters,
    )
    if _pipeline.reranker:
        candidates = _pipeline.reranker.rerank(req.question, candidates, req.top_k)

    context = _pipeline._build_context(candidates)
    prompt = _pipeline._prompt_template.format(context=context, question=req.question)

    async def token_generator() -> AsyncIterator[str]:
        async for token in _pipeline.llm_client.astream(prompt):
            yield token

    return StreamingResponse(token_generator(), media_type="text/plain")


@app.post("/ingest", response_model=IngestResponse)
async def ingest(req: IngestRequest) -> IngestResponse:
    if _pipeline is None:
        raise HTTPException(503, "Pipeline not initialised")

    docs = [Document(content=d["content"], metadata=d.get("metadata", {})) for d in req.documents]
    ids = _pipeline.ingest(docs, collection=req.collection)
    return IngestResponse(ingested=len(ids), ids=ids)


def run() -> None:
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8080, reload=False)
