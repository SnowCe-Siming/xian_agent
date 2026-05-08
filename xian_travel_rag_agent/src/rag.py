"""Lightweight local RAG retriever for Xi'an attractions."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from .attractions import get_catalog
from .config import DATA_DIR
from .qwen_models import QwenEmbeddings


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    score: float


class TravelRAG:
    """Build an in-memory vector index from Markdown and attraction catalog chunks."""

    def __init__(
        self,
        knowledge_path: Path | None = None,
        embeddings: QwenEmbeddings | None = None,
        top_k: int = 4,
    ) -> None:
        self.knowledge_path = knowledge_path or DATA_DIR / "knowledge_base.md"
        self.embeddings = embeddings or QwenEmbeddings()
        self.top_k = top_k
        self.chunks = self._load_chunks()
        self.embedding_error = ""
        self.vectors: list[list[float]] = []
        try:
            self.vectors = self.embeddings.embed_documents(self.chunks) if self.chunks else []
        except Exception as exc:
            self.embedding_error = str(exc)

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        if self.vectors:
            try:
                query_vector = self.embeddings.embed_query(query)
                scored = [
                    RetrievedChunk(text=chunk, score=_cosine_similarity(query_vector, vector))
                    for chunk, vector in zip(self.chunks, self.vectors, strict=True)
                ]
                return sorted(scored, key=lambda item: item.score, reverse=True)[: self.top_k]
            except Exception as exc:
                self.embedding_error = str(exc)
        return self._keyword_retrieve(query)

    def retrieve_context(self, query: str) -> str:
        chunks = self.retrieve(query)
        return "\n\n---\n\n".join(chunk.text for chunk in chunks)

    def _load_chunks(self) -> list[str]:
        chunks: list[str] = []
        if self.knowledge_path.exists():
            text = self.knowledge_path.read_text(encoding="utf-8")
            sections = [section.strip() for section in re.split(r"\n(?=## )", text) if section.strip()]
            chunks.extend(sections)
        chunks.extend(item.to_rag_chunk() for item in get_catalog().all())
        return chunks

    def _keyword_retrieve(self, query: str) -> list[RetrievedChunk]:
        tokens = [token for token in re.split(r"\W+", query.lower()) if token]
        query_chars = set(query.replace(" ", ""))
        scored: list[RetrievedChunk] = []
        for chunk in self.chunks:
            normalized = chunk.lower()
            score = sum(3 for token in tokens if token in normalized)
            score += len(query_chars & set(chunk)) / 20
            if score > 0:
                scored.append(RetrievedChunk(text=chunk, score=float(score)))
        return sorted(scored, key=lambda item: item.score, reverse=True)[: self.top_k]


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(value * value for value in left)) or 1.0
    right_norm = math.sqrt(sum(value * value for value in right)) or 1.0
    return dot / (left_norm * right_norm)
