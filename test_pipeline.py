"""Unit tests for core pipeline and chunker (no external dependencies)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.core.interfaces import Document, RAGResponse, RetrievedDocument
from src.core.pipeline import RAGPipeline
from src.ingestion.chunkers.recursive import RecursiveChunker


# ---------------------------------------------------------------------------
# RecursiveChunker
# ---------------------------------------------------------------------------

class TestRecursiveChunker:
    def test_short_text_is_single_chunk(self) -> None:
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=0)
        docs = [Document(content="Hello world")]
        result = chunker.split(docs)
        assert len(result) == 1
        assert result[0].content == "Hello world"

    def test_long_text_is_split(self) -> None:
        chunker = RecursiveChunker(chunk_size=20, chunk_overlap=0)
        text = "word " * 50  # 250 chars
        result = chunker.split([Document(content=text)])
        assert len(result) > 1
        for chunk in result:
            assert len(chunk.content) <= 20 + 5  # small tolerance for separators

    def test_metadata_is_preserved(self) -> None:
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=0)
        doc = Document(content="A" * 200, metadata={"source": "test.pdf"})
        result = chunker.split([doc])
        for chunk in result:
            assert chunk.metadata["source"] == "test.pdf"
            assert "chunk_index" in chunk.metadata

    def test_overlap_exceeds_chunk_size_raises(self) -> None:
        with pytest.raises(ValueError):
            RecursiveChunker(chunk_size=10, chunk_overlap=15)

    def test_empty_document_is_skipped(self) -> None:
        chunker = RecursiveChunker(chunk_size=100)
        result = chunker.split([Document(content="   ")])
        assert result == []


# ---------------------------------------------------------------------------
# RAGPipeline
# ---------------------------------------------------------------------------

class TestRAGPipeline:
    def _make_pipeline(self) -> tuple[RAGPipeline, MagicMock, MagicMock, MagicMock]:
        embedder = MagicMock()
        embedder.embed_query.return_value = [0.1] * 128
        embedder.embed_documents.return_value = [[0.1] * 128]

        vector_store = MagicMock()
        vector_store.similarity_search.return_value = [
            RetrievedDocument(content="Policy text", metadata={"source": "policy.pdf"}, score=0.9)
        ]
        vector_store.add_documents.return_value = ["id_0"]

        llm = MagicMock()
        llm.complete.return_value = "The refund period is 30 days."

        pipeline = RAGPipeline(
            embedder=embedder,
            vector_store=vector_store,
            llm_client=llm,
        )
        return pipeline, embedder, vector_store, llm

    def test_query_returns_rag_response(self) -> None:
        pipeline, _, _, _ = self._make_pipeline()
        response = pipeline.query("What is the refund policy?", collection="docs")
        assert isinstance(response, RAGResponse)
        assert "30 days" in response.answer
        assert len(response.sources) == 1

    def test_ingest_calls_store(self) -> None:
        pipeline, embedder, store, _ = self._make_pipeline()
        docs = [Document(content="Some text")]
        ids = pipeline.ingest(docs, collection="test")
        store.add_documents.assert_called_once()
        assert ids == ["id_0"]

    def test_query_with_reranker(self) -> None:
        pipeline, _, store, _ = self._make_pipeline()
        reranker = MagicMock()
        reranker.rerank.return_value = [
            RetrievedDocument(content="Reranked doc", metadata={}, score=0.95)
        ]
        pipeline.reranker = reranker

        response = pipeline.query("question", collection="docs")
        reranker.rerank.assert_called_once()
        assert response.sources[0].content == "Reranked doc"

    def test_context_builder(self) -> None:
        docs = [
            RetrievedDocument(content="First chunk", metadata={"source": "a.pdf"}, score=0.9),
            RetrievedDocument(content="Second chunk", metadata={"source": "b.pdf"}, score=0.8),
        ]
        ctx = RAGPipeline._build_context(docs)
        assert "[1]" in ctx
        assert "[2]" in ctx
        assert "First chunk" in ctx
