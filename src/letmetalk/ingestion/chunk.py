from __future__ import annotations

from dataclasses import dataclass
import re

from ..config import ProjectPaths
from ..schemas.documents import ChunkRecord, NormalizedDocument
from ..storage import read_jsonl, stable_sha1, write_jsonl
from .normalize import normalize_timestamp


@dataclass(frozen=True)
class ChunkingResult:
    source_id: str
    documents_file: str
    chunks_file: str
    documents_read: int
    chunks_written: int

    def to_dict(self) -> dict[str, object]:
        return {
            "source_id": self.source_id,
            "documents_file": self.documents_file,
            "chunks_file": self.chunks_file,
            "documents_read": self.documents_read,
            "chunks_written": self.chunks_written,
        }


def chunk_source_documents(
    paths: ProjectPaths,
    source_id: str,
    *,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> ChunkingResult:
    documents_file = paths.documents_file(source_id)
    chunks_file = paths.chunks_file(source_id)
    documents = [NormalizedDocument.from_dict(row) for row in read_jsonl(documents_file)]
    chunks: list[ChunkRecord] = []
    for document in documents:
        chunks.extend(chunk_document(document, max_chars=max_chars, overlap_chars=overlap_chars))

    write_jsonl(chunks_file, (chunk.to_dict() for chunk in chunks))
    return ChunkingResult(
        source_id=source_id,
        documents_file=str(documents_file),
        chunks_file=str(chunks_file),
        documents_read=len(documents),
        chunks_written=len(chunks),
    )


def chunk_document(
    document: NormalizedDocument,
    *,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[ChunkRecord]:
    paragraphs = [paragraph.strip() for paragraph in document.content.split("\n\n") if paragraph.strip()]
    if not paragraphs:
        return []

    chunks: list[ChunkRecord] = []
    current_heading = document.title
    current_chunk_heading = document.title
    current_parts: list[str] = []
    chunk_order = 0

    for paragraph in paragraphs:
        if _is_heading(paragraph):
            current_heading = paragraph.lstrip("#").strip()
            if not current_parts:
                current_chunk_heading = current_heading

        if not current_parts:
            current_chunk_heading = current_heading

        candidate_parts = [*current_parts, paragraph]
        candidate_text = _format_chunk_text(document.title, current_chunk_heading, candidate_parts)
        if current_parts and len(candidate_text) > max_chars:
            chunks.append(
                _make_chunk(
                    document=document,
                    heading=current_chunk_heading,
                    parts=current_parts,
                    chunk_order=chunk_order,
                )
            )
            chunk_order += 1

            overlap = _tail_overlap(
                _format_chunk_text(document.title, current_chunk_heading, current_parts),
                overlap_chars,
            )
            current_parts = [overlap, paragraph] if overlap else [paragraph]
            current_chunk_heading = current_heading
        else:
            current_parts = candidate_parts

    if current_parts:
        chunks.append(
            _make_chunk(
                document=document,
                heading=current_chunk_heading,
                parts=current_parts,
                chunk_order=chunk_order,
            )
        )
    return chunks


def _make_chunk(
    *,
    document: NormalizedDocument,
    heading: str,
    parts: list[str],
    chunk_order: int,
) -> ChunkRecord:
    heading_path = (document.title,) if heading == document.title else (document.title, heading)
    content = _format_chunk_text(document.title, heading, parts)
    return ChunkRecord(
        chunk_id=stable_sha1(document.doc_id, str(chunk_order), content),
        doc_id=document.doc_id,
        source_id=document.source_id,
        framework=document.framework,
        language=document.language,
        version=document.version,
        doc_type=document.doc_type,
        title=document.title,
        heading_path=heading_path,
        source_url=document.source_url,
        content=content,
        authority_score=document.authority_score,
        publish_ts=normalize_timestamp(document.publish_date),
        chunk_order=chunk_order,
    )


def _format_chunk_text(title: str, heading: str, parts: list[str]) -> str:
    normalized_parts = list(parts)
    if normalized_parts and _is_heading(normalized_parts[0]):
        first_heading = normalized_parts[0].lstrip("#").strip()
        if first_heading == heading:
            normalized_parts = normalized_parts[1:]

    prefix_lines = [f"# {title}"]
    if heading and heading != title:
        prefix_lines.append(f"## {heading}")
    body = "\n\n".join(part for part in normalized_parts if part).strip()
    if body:
        prefix_lines.append(body)
    return "\n\n".join(prefix_lines).strip()


def _tail_overlap(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    return text[-overlap_chars:].strip()


def _is_heading(paragraph: str) -> bool:
    return bool(re.match(r"^#{1,6}\s+\S", paragraph))
