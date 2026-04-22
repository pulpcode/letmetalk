from __future__ import annotations

from dataclasses import dataclass

from ..config import AppSettings
from ..embeddings.bge_m3 import BgeM3Embedder
from ..schemas.documents import ChunkRecord
from ..storage import read_jsonl
from .milvus_store import MilvusStore


@dataclass(frozen=True)
class IndexBuildResult:
    source_id: str
    chunks_file: str
    chunks_loaded: int
    chunks_indexed: int
    reset_source: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "source_id": self.source_id,
            "chunks_file": self.chunks_file,
            "chunks_loaded": self.chunks_loaded,
            "chunks_indexed": self.chunks_indexed,
            "reset_source": self.reset_source,
        }


def build_source_index(
    settings: AppSettings,
    source_id: str,
    *,
    reset_source: bool = False,
    limit: int | None = None,
) -> IndexBuildResult:
    chunks_file = settings.paths.chunks_file(source_id)
    chunks = [ChunkRecord.from_dict(row) for row in read_jsonl(chunks_file)]
    if limit is not None:
        chunks = chunks[:limit]

    store = MilvusStore.from_settings(settings)
    store.ensure_collection()
    if reset_source:
        store.delete_by_source(source_id)

    embedder = BgeM3Embedder.from_settings(settings)
    batch_size = max(1, settings.bge_m3.batch_size)
    indexed_count = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed_texts([chunk.content for chunk in batch])
        rows = [chunk.to_milvus_row(vector) for chunk, vector in zip(batch, vectors, strict=True)]
        store.upsert_rows(rows)
        indexed_count += len(rows)

    store.flush()
    return IndexBuildResult(
        source_id=source_id,
        chunks_file=str(chunks_file),
        chunks_loaded=len(chunks),
        chunks_indexed=indexed_count,
        reset_source=reset_source,
    )
