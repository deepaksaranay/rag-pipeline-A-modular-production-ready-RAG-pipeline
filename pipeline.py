"""
RAGPipeline — top-level orchestrator that wires together ingestion,
retrieval, and generation components.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from src.core.interfaces import (
    BaseChunker,
    BaseEmbedder,
    BaseLLMClient,
    BaseReranker,
    BaseVectorStore,
    Document,
    RAGResponse,
    RetrievedDocument,
)

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Orchestrates the end-to-end RAG flow:

        Document sources
            → Loader → Chunker → Embedder → VectorStore   (ingestion)
            → VectorStore → Reranker → LLMClient           (query)
    """

    def __init__(
        self,
        *,
        embedder: BaseEmbedder,
        vector_store: BaseVectorStore,
        llm_client: BaseLLMClient,
        chunker: BaseChunker | None = None,
        reranker: BaseReranker | None = None,
        default_top_k: int = 5,
        prompt_template: str | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.chunker = chunker
        self.reranker = reranker
        self.default_top_k = default_top_k
        self._prompt_template = prompt_template or self._default_prompt_template()

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config_path: str | Path) -> "RAGPipeline":
        """Instantiate a pipeline from a YAML config file."""
        config = yaml.safe_load(Path(config_path).read_text())
        return cls._build_from_dict(config)

    @classmethod
    def _build_from_dict(cls, cfg: dict[str, Any]) -> "RAGPipeline":
        # Lazy imports so unused backends aren't required at install time
        from src.retrieval.embedders.openai_embedder import OpenAIEmbedder
        from src.retrieval.stores.chroma_store import ChromaVectorStore
        from src.generation.llm_clients.openai_client import OpenAIClient

        emb_cfg = cfg.get("embedding", {})
        embedder = OpenAIEmbedder(model=emb_cfg.get("model", "text-embedding-3-small"))

        vs_cfg = cfg.get("vector_store", {})
        vector_store = ChromaVectorStore(
            host=vs_cfg.get("host", "localhost"),
            port=vs_cfg.get("port", 8000),
        )

        gen_cfg = cfg.get("generation", {})
        llm_client = OpenAIClient(
            model=gen_cfg.get("model", "gpt-4o-mini"),
            temperature=gen_cfg.get("temperature", 0.2),
        )

        reranker = None
        if cfg.get("retrieval", {}).get("reranker_enabled", False):
            from src.retrieval.rerankers.cross_encoder import CrossEncoderReranker
            reranker = CrossEncoderReranker()

        chunker = None
        if cfg.get("ingestion", {}).get("chunker", "recursive") == "recursive":
            from src.ingestion.chunkers.recursive import RecursiveChunker
            chunker = RecursiveChunker(
                chunk_size=cfg["ingestion"].get("chunk_size", 512),
                chunk_overlap=cfg["ingestion"].get("chunk_overlap", 64),
            )

        return cls(
            embedder=embedder,
            vector_store=vector_store,
            llm_client=llm_client,
            chunker=chunker,
            reranker=reranker,
            default_top_k=cfg.get("retrieval", {}).get("top_k", 5),
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(
        self,
        documents: list[Document],
        collection: str,
    ) -> list[str]:
        """Chunk, embed, and store *documents* into *collection*."""
        if self.chunker:
            logger.info("Chunking %d documents …", len(documents))
            documents = self.chunker.split(documents)

        logger.info("Embedding %d chunks …", len(documents))
        texts = [d.content for d in documents]
        embeddings = self.embedder.embed_documents(texts)

        for doc, emb in zip(documents, embeddings):
            doc.embedding = emb

        ids = self.vector_store.add_documents(documents, collection)
        logger.info("Stored %d chunks into collection '%s'.", len(ids), collection)
        return ids

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        collection: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> RAGResponse:
        """Run a full RAG query and return a structured response."""
        top_k = top_k or self.default_top_k

        # 1. Embed the query
        query_embedding = self.embedder.embed_query(question)

        # 2. Retrieve candidates
        candidates: list[RetrievedDocument] = self.vector_store.similarity_search(
            query_embedding,
            collection=collection,
            top_k=top_k * 2 if self.reranker else top_k,
            filters=filters,
        )
        logger.debug("Retrieved %d candidates.", len(candidates))

        # 3. Rerank (optional)
        if self.reranker and candidates:
            candidates = self.reranker.rerank(question, candidates, top_k=top_k)
            logger.debug("Reranked to %d documents.", len(candidates))

        # 4. Build prompt & generate answer
        context = self._build_context(candidates)
        prompt = self._prompt_template.format(context=context, question=question)
        answer = self.llm_client.complete(prompt)

        return RAGResponse(
            answer=answer,
            sources=candidates[:top_k],
            query=question,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_context(documents: list[RetrievedDocument]) -> str:
        parts = []
        for i, doc in enumerate(documents, start=1):
            source = doc.metadata.get("source", "unknown")
            parts.append(f"[{i}] (source: {source})\n{doc.content}")
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _default_prompt_template() -> str:
        return (
            "You are a helpful assistant. Answer the question using only the "
            "provided context. If the context does not contain enough information, "
            "say so honestly.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer:"
        )
