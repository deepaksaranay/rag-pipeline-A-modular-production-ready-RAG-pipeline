"""
Abstract base classes defining the RAG pipeline contracts.
All concrete implementations must satisfy these interfaces.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """A chunk of text with associated metadata."""
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None

    def __repr__(self) -> str:
        preview = self.content[:80].replace("\n", " ")
        return f"Document(content={preview!r}, metadata={self.metadata})"


@dataclass
class RetrievedDocument(Document):
    """A Document returned from retrieval, with a relevance score."""
    score: float = 0.0


@dataclass
class RAGResponse:
    """The final structured response from a RAG query."""
    answer: str
    sources: list[RetrievedDocument]
    query: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

class BaseLoader(ABC):
    """Load raw documents from a source (file, URL, database, …)."""

    @abstractmethod
    def load(self, source: str) -> list[Document]:
        """Load and return a list of Documents from *source*."""

    async def aload(self, source: str) -> list[Document]:
        """Async variant — defaults to running the sync version."""
        return self.load(source)


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

class BaseChunker(ABC):
    """Split Documents into smaller chunks suitable for embedding."""

    @abstractmethod
    def split(self, documents: list[Document]) -> list[Document]:
        """Return a flat list of chunk Documents."""


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------

class BaseEmbedder(ABC):
    """Compute dense vector embeddings for text."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


# ---------------------------------------------------------------------------
# Vector Store
# ---------------------------------------------------------------------------

class BaseVectorStore(ABC):
    """Persist and retrieve embeddings."""

    @abstractmethod
    def add_documents(
        self,
        documents: list[Document],
        collection: str,
    ) -> list[str]:
        """Upsert documents; return their IDs."""

    @abstractmethod
    def similarity_search(
        self,
        query_embedding: list[float],
        collection: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedDocument]:
        """Return the *top_k* most similar documents."""

    @abstractmethod
    def delete_collection(self, collection: str) -> None:
        """Drop an entire collection."""


# ---------------------------------------------------------------------------
# Reranker
# ---------------------------------------------------------------------------

class BaseReranker(ABC):
    """Reorder retrieved documents for improved relevance."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: list[RetrievedDocument],
        top_k: int,
    ) -> list[RetrievedDocument]:
        """Return at most *top_k* documents, best-first."""


# ---------------------------------------------------------------------------
# LLM Client
# ---------------------------------------------------------------------------

class BaseLLMClient(ABC):
    """Wrapper around a language model."""

    @abstractmethod
    def complete(self, prompt: str, **kwargs: Any) -> str:
        """Return a completion string."""

    @abstractmethod
    async def astream(self, prompt: str, **kwargs: Any) -> AsyncIterator[str]:
        """Yield completion tokens as they arrive."""
