from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceDefinition:
    source_id: str
    framework: str
    language: str
    version: str
    doc_type: str
    authority_score: float
    enabled: bool
    seed_urls: tuple[str, ...]
