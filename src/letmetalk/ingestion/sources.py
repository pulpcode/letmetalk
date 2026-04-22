from __future__ import annotations

import tomllib
from pathlib import Path

from ..schemas.sources import SourceDefinition


def load_sources(config_path: Path) -> list[SourceDefinition]:
    if not config_path.exists():
        raise FileNotFoundError(f"Source config not found: {config_path}")

    with config_path.open("rb") as file:
        data = tomllib.load(file)

    source_rows = data.get("sources", [])
    if not isinstance(source_rows, list):
        raise ValueError("The source config must define a 'sources' array.")

    sources: list[SourceDefinition] = []
    for item in source_rows:
        sources.append(
            SourceDefinition(
                source_id=str(item["source_id"]),
                framework=str(item["framework"]),
                language=str(item["language"]),
                version=str(item["version"]),
                doc_type=str(item["doc_type"]),
                authority_score=float(item.get("authority_score", 1.0)),
                enabled=bool(item.get("enabled", True)),
                seed_urls=tuple(str(url) for url in item.get("seed_urls", [])),
            )
        )
    return sources


def get_source(config_path: Path, source_id: str) -> SourceDefinition:
    for source in load_sources(config_path):
        if source.source_id == source_id:
            return source
    raise KeyError(f"Unknown source_id: {source_id}")
