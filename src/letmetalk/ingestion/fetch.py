from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urldefrag, urlparse, urlsplit, urlunsplit

import httpx

from ..config import ProjectPaths
from ..schemas.documents import NormalizedDocument
from ..schemas.sources import SourceDefinition
from ..storage import stable_sha1, write_jsonl
from .normalize import normalize_html_page, utc_now_iso


@dataclass(frozen=True)
class FetchResult:
    source_id: str
    documents_file: str
    raw_pages_dir: str
    fetched_urls: int
    stored_documents: int

    def to_dict(self) -> dict[str, object]:
        return {
            "source_id": self.source_id,
            "documents_file": self.documents_file,
            "raw_pages_dir": self.raw_pages_dir,
            "fetched_urls": self.fetched_urls,
            "stored_documents": self.stored_documents,
        }


class SourceFetcher:
    def __init__(self, paths: ProjectPaths, *, timeout_seconds: float = 20.0) -> None:
        self.paths = paths
        self.timeout_seconds = timeout_seconds

    def fetch_source(
        self,
        source: SourceDefinition,
        *,
        max_pages: int = 10,
        max_depth: int = 1,
    ) -> FetchResult:
        raw_dir = self.paths.raw_pages_dir(source.source_id)
        raw_dir.mkdir(parents=True, exist_ok=True)

        queue = deque((self._canonicalize_url(seed_url), 0) for seed_url in source.seed_urls)
        seen: set[str] = set()
        documents: list[NormalizedDocument] = []
        stored_doc_ids: set[str] = set()
        allowed_netlocs = {urlparse(self._canonicalize_url(url)).netloc for url in source.seed_urls}
        allowed_prefixes = tuple(self._allowed_path_prefix(self._canonicalize_url(url)) for url in source.seed_urls)

        with httpx.Client(
            follow_redirects=True,
            timeout=self.timeout_seconds,
            headers={"User-Agent": "LetMeTalkBot/0.1 (+https://github.com/)"},
        ) as client:
            while queue and len(documents) < max_pages:
                url, depth = queue.popleft()
                if url in seen:
                    continue
                seen.add(url)

                response = client.get(url)
                response.raise_for_status()
                response_url = self._canonicalize_url(str(response.url))
                html = response.text
                raw_path = self._write_raw_page(raw_dir, response_url, html)
                fetched_at = utc_now_iso()
                document, links = normalize_html_page(
                    source,
                    url=response_url,
                    html=html,
                    fetched_at=fetched_at,
                    raw_path=str(raw_path),
                )

                if response_url not in seen:
                    seen.add(response_url)

                if document.content and document.doc_id not in stored_doc_ids:
                    documents.append(document)
                    stored_doc_ids.add(document.doc_id)

                if depth >= max_depth:
                    continue

                for link in links:
                    canonical_link = self._canonicalize_url(link)
                    parsed = urlparse(canonical_link)
                    if canonical_link in seen:
                        continue
                    if parsed.netloc not in allowed_netlocs:
                        continue
                    if not any(parsed.path.startswith(prefix) for prefix in allowed_prefixes):
                        continue
                    queue.append((canonical_link, depth + 1))

        documents_file = self.paths.documents_file(source.source_id)
        write_jsonl(documents_file, (document.to_dict() for document in documents))
        return FetchResult(
            source_id=source.source_id,
            documents_file=str(documents_file),
            raw_pages_dir=str(raw_dir),
            fetched_urls=len(seen),
            stored_documents=len(documents),
        )

    @staticmethod
    def _allowed_path_prefix(seed_url: str) -> str:
        path = urlparse(seed_url).path.rstrip("/")
        if not path:
            return "/"
        segments = [segment for segment in path.split("/") if segment]
        if len(segments) <= 1:
            return "/" + segments[0]
        return "/" + "/".join(segments[:-1])

    @staticmethod
    def _canonicalize_url(url: str) -> str:
        cleaned = urldefrag(url).url.strip()
        parsed = urlsplit(cleaned)
        path = parsed.path or "/"
        if path != "/":
            path = path.rstrip("/")
        return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, "", ""))

    @staticmethod
    def _write_raw_page(raw_dir: Path, url: str, html: str) -> Path:
        filename = stable_sha1(url) + ".html"
        path = raw_dir / filename
        path.write_text(html, encoding="utf-8")
        return path
