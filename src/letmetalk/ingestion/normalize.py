from __future__ import annotations

from datetime import datetime, timezone
import re
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup

from ..schemas.documents import NormalizedDocument
from ..schemas.sources import SourceDefinition
from ..storage import stable_sha1

REMOVABLE_TAGS = {
    "script",
    "style",
    "noscript",
    "svg",
    "button",
    "form",
    "input",
}

TEXT_TAGS = {"p", "li", "blockquote"}
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
CODE_TAGS = {"pre"}
CRAWL_ROOT_SELECTORS = (
    "#sidebar",
    "#sidebar-content",
    "#navigation-items",
    "#table-of-contents-content",
)
NON_CRAWLABLE_EXTENSIONS = (
    ".css",
    ".ico",
    ".jpeg",
    ".jpg",
    ".js",
    ".json",
    ".pdf",
    ".png",
    ".svg",
    ".txt",
    ".webp",
    ".woff",
    ".woff2",
    ".xml",
    ".zip",
)


def normalize_html_page(
    source: SourceDefinition,
    *,
    url: str,
    html: str,
    fetched_at: str,
    raw_path: str,
) -> tuple[NormalizedDocument, list[str]]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(REMOVABLE_TAGS):
        tag.decompose()

    main = (
        soup.select_one("#content-area")
        or soup.find("main")
        or soup.find("article")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )
    links = _extract_links(soup, main, url)
    for tag in main.find_all(["nav", "aside", "header", "footer"]):
        tag.decompose()
    title = _extract_title(soup, main)
    content, heading_tree = _extract_content(main, title)
    publish_date = _extract_publish_date(soup)

    document = NormalizedDocument(
        doc_id=stable_sha1(source.source_id, url),
        source_id=source.source_id,
        framework=source.framework,
        language=source.language,
        version=source.version,
        doc_type=source.doc_type,
        title=title,
        source_url=url,
        content=content,
        heading_tree=tuple(heading_tree),
        publish_date=publish_date,
        fetched_at=fetched_at,
        authority_score=source.authority_score,
        raw_path=raw_path,
    )
    return document, links


def normalize_timestamp(value: str | None) -> int:
    if not value:
        return 0

    candidate = value.strip()
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return 0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp())


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_title(soup: BeautifulSoup, main: BeautifulSoup) -> str:
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content"):
        return _clean_inline_text(str(og_title["content"]).replace(" - Docs by LangChain", ""))

    heading = main.find(["h1", "h2"])
    if heading:
        text = _clean_inline_text(heading.get_text(" ", strip=True))
        if text:
            return text

    if soup.title and soup.title.string:
        text = _clean_inline_text(soup.title.string.strip().replace(" - Docs by LangChain", ""))
        if text:
            return text
    return "Untitled Document"


def _extract_links(soup: BeautifulSoup, main: BeautifulSoup, base_url: str) -> list[str]:
    links: list[str] = []
    seen: set[str] = set()
    roots: list[BeautifulSoup] = []

    for selector in CRAWL_ROOT_SELECTORS:
        root = soup.select_one(selector)
        if root is not None and root not in roots:
            roots.append(root)

    if main not in roots:
        roots.append(main)

    for root in roots:
        for anchor in root.find_all("a", href=True):
            href = anchor.get("href", "").strip()
            normalized = _normalize_crawlable_link(base_url, href)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            links.append(normalized)
    return links


def _normalize_crawlable_link(base_url: str, href: str) -> str | None:
    if not href:
        return None

    lowered = href.lower()
    if lowered.startswith(("#", "javascript:", "mailto:", "tel:")):
        return None

    normalized = urldefrag(urljoin(base_url, href)).url
    parsed = urlsplit(normalized)
    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.path.lower().endswith(NON_CRAWLABLE_EXTENSIONS):
        return None

    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _extract_publish_date(soup: BeautifulSoup) -> str | None:
    meta_keys = (
        {"property": "article:published_time"},
        {"property": "article:modified_time"},
        {"name": "last-modified"},
        {"name": "last_updated"},
    )
    for attrs in meta_keys:
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            return tag["content"].strip()
    return None


def _extract_content(main: BeautifulSoup, title: str) -> tuple[str, list[str]]:
    lines: list[str] = []
    headings: list[str] = [title]

    for tag in main.find_all(list(HEADING_TAGS | TEXT_TAGS | CODE_TAGS)):
        name = tag.name.lower()
        if name in CODE_TAGS:
            code_text = _clean_code_text(tag.get_text(" ", strip=True))
            if code_text:
                lines.append(f"```\n{code_text}\n```")
            continue

        text = _clean_inline_text(tag.get_text(" ", strip=True))
        if not text:
            continue

        if name in HEADING_TAGS:
            prefix = "#" * int(name[1])
            lines.append(f"{prefix} {text}")
            if text not in headings:
                headings.append(text)
            continue

        if name == "li":
            lines.append(f"- {text}")
            continue

        lines.append(text)

    normalized_lines: list[str] = []
    previous = ""
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") and stripped.endswith("```"):
            candidate = stripped
        else:
            candidate = _clean_inline_text(stripped)
        if candidate and candidate != previous:
            if candidate in {"Was this page helpful?", "Resources", "Company"}:
                continue
            normalized_lines.append(candidate)
            previous = candidate

    content = "\n\n".join(normalized_lines).strip()
    return content, headings[:50]


def _clean_inline_text(text: str) -> str:
    candidate = re.sub(r"\s+", " ", text)
    candidate = candidate.replace("\u00a0", " ")
    candidate = candidate.replace("\u200b", " ")
    candidate = candidate.replace("鈥?", "")
    candidate = candidate.replace("—", " - ")
    return re.sub(r"\s+", " ", candidate).strip(" -")


def _clean_code_text(text: str) -> str:
    candidate = text.replace("\u00a0", " ")
    candidate = candidate.replace("鈥?", "")
    candidate = re.sub(r"\s+", " ", candidate)
    return candidate.strip()
