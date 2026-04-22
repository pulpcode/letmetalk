from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizedDocument:
    doc_id: str
    source_id: str
    framework: str
    language: str
    version: str
    doc_type: str
    title: str
    source_url: str
    content: str
    heading_tree: tuple[str, ...]
    publish_date: str | None
    fetched_at: str
    authority_score: float
    raw_path: str

    def to_dict(self) -> dict[str, object]:
        return {
            "doc_id": self.doc_id,
            "source_id": self.source_id,
            "framework": self.framework,
            "language": self.language,
            "version": self.version,
            "doc_type": self.doc_type,
            "title": self.title,
            "source_url": self.source_url,
            "content": self.content,
            "heading_tree": list(self.heading_tree),
            "publish_date": self.publish_date,
            "fetched_at": self.fetched_at,
            "authority_score": self.authority_score,
            "raw_path": self.raw_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "NormalizedDocument":
        return cls(
            doc_id=str(data["doc_id"]),
            source_id=str(data["source_id"]),
            framework=str(data["framework"]),
            language=str(data["language"]),
            version=str(data["version"]),
            doc_type=str(data["doc_type"]),
            title=str(data["title"]),
            source_url=str(data["source_url"]),
            content=str(data["content"]),
            heading_tree=tuple(str(item) for item in data.get("heading_tree", [])),
            publish_date=str(data["publish_date"]) if data.get("publish_date") else None,
            fetched_at=str(data["fetched_at"]),
            authority_score=float(data["authority_score"]),
            raw_path=str(data["raw_path"]),
        )


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    doc_id: str
    source_id: str
    framework: str
    language: str
    version: str
    doc_type: str
    title: str
    heading_path: tuple[str, ...]
    source_url: str
    content: str
    authority_score: float
    publish_ts: int
    chunk_order: int

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_id": self.source_id,
            "framework": self.framework,
            "language": self.language,
            "version": self.version,
            "doc_type": self.doc_type,
            "title": self.title,
            "heading_path": list(self.heading_path),
            "source_url": self.source_url,
            "content": self.content,
            "authority_score": self.authority_score,
            "publish_ts": self.publish_ts,
            "chunk_order": self.chunk_order,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "ChunkRecord":
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            source_id=str(data["source_id"]),
            framework=str(data["framework"]),
            language=str(data["language"]),
            version=str(data["version"]),
            doc_type=str(data["doc_type"]),
            title=str(data["title"]),
            heading_path=tuple(str(item) for item in data.get("heading_path", [])),
            source_url=str(data["source_url"]),
            content=str(data["content"]),
            authority_score=float(data["authority_score"]),
            publish_ts=int(data["publish_ts"]),
            chunk_order=int(data["chunk_order"]),
        )

    def to_milvus_row(self, embedding: list[float]) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "embedding": embedding,
            "content": self.content,
            "framework": self.framework,
            "language": self.language,
            "version": self.version,
            "doc_type": self.doc_type,
            "source_id": self.source_id,
            "title": self.title,
            "heading_path": " > ".join(self.heading_path),
            "source_url": self.source_url,
            "authority_score": self.authority_score,
            "publish_ts": self.publish_ts,
            "chunk_order": self.chunk_order,
        }
