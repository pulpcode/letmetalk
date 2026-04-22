from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config import AppSettings
from ..embeddings.bge_m3 import BgeM3Embedder
from ..indexing.milvus_store import MilvusStore


def _escape_filter_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _content_preview(content: str, *, max_chars: int) -> str:
    normalized = " ".join(content.split())
    if len(normalized) <= max_chars:
        return normalized
    if max_chars <= 3:
        return normalized[:max_chars]
    return normalized[: max_chars - 3].rstrip() + "..."


@dataclass(frozen=True)
class SearchRequest:
    query: str
    top_k: int = 5
    source_id: str | None = None
    framework: str | None = None
    language: str | None = None
    version: str | None = None
    doc_type: str | None = None

    def scalar_filter(self) -> str:
        clauses: list[str] = []
        for field_name, value in (
            ("source_id", self.source_id),
            ("framework", self.framework),
            ("language", self.language),
            ("version", self.version),
            ("doc_type", self.doc_type),
        ):
            if value:
                clauses.append(f"{field_name} == '{_escape_filter_value(value)}'")
        return " && ".join(clauses)

    def filters_dict(self) -> dict[str, str]:
        filters: dict[str, str] = {}
        for key, value in (
            ("source_id", self.source_id),
            ("framework", self.framework),
            ("language", self.language),
            ("version", self.version),
            ("doc_type", self.doc_type),
        ):
            if value:
                filters[key] = value
        return filters


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    score: float | None
    source_id: str
    title: str
    heading_path: str
    source_url: str
    framework: str
    language: str
    version: str
    doc_type: str
    authority_score: float
    chunk_order: int
    content: str

    def to_dict(self, *, preview_chars: int = 240) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "score": self.score,
            "source_id": self.source_id,
            "title": self.title,
            "heading_path": self.heading_path,
            "source_url": self.source_url,
            "framework": self.framework,
            "language": self.language,
            "version": self.version,
            "doc_type": self.doc_type,
            "authority_score": self.authority_score,
            "chunk_order": self.chunk_order,
            "content_preview": _content_preview(self.content, max_chars=preview_chars),
        }


@dataclass(frozen=True)
class SearchResult:
    query: str
    top_k: int
    scalar_filter: str
    applied_filters: dict[str, str]
    hits: tuple[SearchHit, ...]

    def to_dict(self, *, preview_chars: int = 240) -> dict[str, object]:
        return {
            "query": self.query,
            "top_k": self.top_k,
            "scalar_filter": self.scalar_filter,
            "applied_filters": self.applied_filters,
            "returned_hits": len(self.hits),
            "hits": [hit.to_dict(preview_chars=preview_chars) for hit in self.hits],
        }


def _coerce_score(raw_hit: dict[str, Any]) -> float | None:
    for key in ("distance", "score", "similarity"):
        value = raw_hit.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def _extract_field(raw_hit: dict[str, Any], field_name: str, default: Any) -> Any:
    entity = raw_hit.get("entity")
    if isinstance(entity, dict) and field_name in entity:
        return entity[field_name]
    return raw_hit.get(field_name, default)


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_hits(raw_hits: list[dict[str, Any]]) -> tuple[SearchHit, ...]:
    parsed_hits: list[SearchHit] = []
    for raw_hit in raw_hits:
        parsed_hits.append(
            SearchHit(
                chunk_id=str(_extract_field(raw_hit, "chunk_id", raw_hit.get("id", ""))),
                score=_coerce_score(raw_hit),
                source_id=str(_extract_field(raw_hit, "source_id", "")),
                title=str(_extract_field(raw_hit, "title", "")),
                heading_path=str(_extract_field(raw_hit, "heading_path", "")),
                source_url=str(_extract_field(raw_hit, "source_url", "")),
                framework=str(_extract_field(raw_hit, "framework", "")),
                language=str(_extract_field(raw_hit, "language", "")),
                version=str(_extract_field(raw_hit, "version", "")),
                doc_type=str(_extract_field(raw_hit, "doc_type", "")),
                authority_score=_coerce_float(_extract_field(raw_hit, "authority_score", 0.0)),
                chunk_order=_coerce_int(_extract_field(raw_hit, "chunk_order", 0)),
                content=str(_extract_field(raw_hit, "content", "")),
            )
        )
    return tuple(parsed_hits)


def search_knowledge(settings: AppSettings, request: SearchRequest) -> SearchResult:
    if not request.query.strip():
        raise ValueError("Query must not be empty.")

    embedder = BgeM3Embedder.from_settings(settings)
    vector = embedder.embed_texts([request.query])[0]
    scalar_filter = request.scalar_filter()

    store = MilvusStore.from_settings(settings)
    raw_hits = store.search(
        vector,
        limit=request.top_k,
        scalar_filter=scalar_filter,
        output_fields=[
            "chunk_id",
            "content",
            "framework",
            "language",
            "version",
            "doc_type",
            "source_id",
            "title",
            "heading_path",
            "source_url",
            "authority_score",
            "chunk_order",
        ],
    )
    return SearchResult(
        query=request.query,
        top_k=request.top_k,
        scalar_filter=scalar_filter,
        applied_filters=request.filters_dict(),
        hits=_parse_hits(raw_hits),
    )
