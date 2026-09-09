"""Lazy adapter around the existing RAG retriever prototype."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import Any, Callable, Protocol

from pydantic import BaseModel, ConfigDict, Field

from inspection_agent.schemas.common import NonEmptyString, SourceReference


class RagChunk(BaseModel):
    """Bounded, traceable knowledge passed to the Analysis Tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: NonEmptyString = Field(max_length=256)
    source: NonEmptyString = Field(max_length=1024)
    content: NonEmptyString = Field(max_length=12000)
    page: int | None = Field(default=None, ge=1)
    title: NonEmptyString | None = Field(default=None, max_length=512)

    def to_source_reference(self) -> SourceReference:
        return SourceReference(
            source=self.source,
            page=self.page,
            chunk_id=self.chunk_id,
            title=self.title,
        )


class RagProvider(Protocol):
    def retrieve(self, query: str) -> tuple[RagChunk, ...]: ...


class RagTimeoutError(TimeoutError):
    """Raised when retrieval exceeds the configured application timeout."""


class RagAdapter:
    """Delay heavy RAG imports and normalize prototype retrieval results."""

    def __init__(
        self,
        retriever_factory: Callable[[], Any] | None = None,
        *,
        top_k: int = 5,
        timeout_seconds: float = 10.0,
        max_content_chars: int = 4000,
    ) -> None:
        self._retriever_factory = retriever_factory
        self._retriever: Any | None = None
        self.top_k = top_k
        self.timeout_seconds = timeout_seconds
        self.max_content_chars = max_content_chars

    def retrieve(self, query: str) -> tuple[RagChunk, ...]:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inspection-rag")
        future = executor.submit(self._retrieve, query)
        try:
            return future.result(timeout=self.timeout_seconds)
        except FutureTimeoutError as exc:
            future.cancel()
            raise RagTimeoutError(
                f"RAG retrieval exceeded {self.timeout_seconds:g} seconds."
            ) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _retrieve(self, query: str) -> tuple[RagChunk, ...]:
        retriever = self._get_retriever()
        raw_chunks = retriever.retrieve(query, self.top_k)
        chunks: list[RagChunk] = []
        for raw in raw_chunks:
            metadata = getattr(raw, "metadata", {}) or {}
            content = str(raw.content).strip()[: self.max_content_chars]
            chunks.append(
                RagChunk(
                    chunk_id=str(raw.chunk_id),
                    source=str(raw.source),
                    content=content,
                    page=getattr(raw, "page", None),
                    title=metadata.get("file_name"),
                )
            )
        return tuple(chunks)

    def _get_retriever(self) -> Any:
        if self._retriever is None:
            if self._retriever_factory is None:
                from rag.retrieve import Retriever

                self._retriever = Retriever()
            else:
                self._retriever = self._retriever_factory()
        return self._retriever
