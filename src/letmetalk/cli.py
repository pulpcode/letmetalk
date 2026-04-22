from __future__ import annotations

import argparse
import json
import platform
import sys
from typing import Sequence

from .config import load_settings
from .embeddings.bge_m3 import BgeM3Embedder
from .embeddings.base import EmbeddingProviderUnavailable
from .indexing.build_index import build_source_index
from .indexing.milvus_store import MilvusStore, MilvusStoreError, MilvusStoreUnavailable
from .ingestion.chunk import chunk_source_documents
from .ingestion.fetch import SourceFetcher
from .ingestion.sources import get_source, load_sources
from .retrieval.search import SearchRequest, search_knowledge


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="letmetalk",
        description="LetMeTalk CLI for the version-aware LLM learning assistant MVP.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor_parser = subparsers.add_parser("doctor", help="Show local environment and dependency status.")
    doctor_parser.set_defaults(handler=handle_doctor)

    sources_parser = subparsers.add_parser("sources", help="Inspect configured knowledge sources.")
    sources_subparsers = sources_parser.add_subparsers(dest="sources_command", required=True)
    sources_list_parser = sources_subparsers.add_parser("list", help="List configured sources.")
    sources_list_parser.set_defaults(handler=handle_sources_list)

    ingest_parser = subparsers.add_parser("ingest", help="Fetch and prepare source documents.")
    ingest_subparsers = ingest_parser.add_subparsers(dest="ingest_command", required=True)
    ingest_fetch_parser = ingest_subparsers.add_parser("fetch", help="Fetch one configured source.")
    ingest_fetch_parser.add_argument("--source", required=True, help="Source ID to fetch.")
    ingest_fetch_parser.add_argument("--max-pages", type=int, default=10, help="Maximum pages to fetch.")
    ingest_fetch_parser.add_argument("--max-depth", type=int, default=1, help="Maximum crawl depth from seed URLs.")
    ingest_fetch_parser.set_defaults(handler=handle_ingest_fetch)

    ingest_chunk_parser = ingest_subparsers.add_parser("chunk", help="Chunk fetched source documents.")
    ingest_chunk_parser.add_argument("--source", required=True, help="Source ID to chunk.")
    ingest_chunk_parser.add_argument("--max-chars", type=int, default=1200, help="Target max characters per chunk.")
    ingest_chunk_parser.add_argument(
        "--overlap-chars",
        type=int,
        default=150,
        help="Approximate overlap characters preserved between adjacent chunks.",
    )
    ingest_chunk_parser.set_defaults(handler=handle_ingest_chunk)

    index_parser = subparsers.add_parser("index", help="Manage the local Milvus collection.")
    index_subparsers = index_parser.add_subparsers(dest="index_command", required=True)
    index_init_parser = index_subparsers.add_parser("init", help="Create the knowledge_chunks collection.")
    index_init_parser.add_argument(
        "--drop-existing",
        action="store_true",
        help="Drop the existing collection before recreating it.",
    )
    index_init_parser.set_defaults(handler=handle_index_init)
    index_build_parser = index_subparsers.add_parser("build", help="Embed chunk artifacts and upsert them into Milvus.")
    index_build_parser.add_argument("--source", required=True, help="Source ID to index.")
    index_build_parser.add_argument(
        "--reset-source",
        action="store_true",
        help="Delete existing rows for the source before upserting fresh chunks.",
    )
    index_build_parser.add_argument("--limit", type=int, help="Optional cap on the number of chunks to index.")
    index_build_parser.set_defaults(handler=handle_index_build)

    embed_parser = subparsers.add_parser("embed", help="Run local embedding diagnostics.")
    embed_subparsers = embed_parser.add_subparsers(dest="embed_command", required=True)
    embed_demo_parser = embed_subparsers.add_parser("demo", help="Encode a short text with BGE-M3.")
    embed_demo_parser.add_argument("text", help="Text to encode.")
    embed_demo_parser.set_defaults(handler=handle_embed_demo)

    search_parser = subparsers.add_parser("search", help="Search indexed chunks in Milvus.")
    search_parser.add_argument("query", help="Natural-language search query.")
    search_parser.add_argument("--top-k", type=int, default=5, help="Maximum number of hits to return.")
    search_parser.add_argument("--source", help="Optional source ID filter.")
    search_parser.add_argument("--framework", help="Optional framework filter.")
    search_parser.add_argument("--language", help="Optional language filter.")
    search_parser.add_argument("--version", help="Optional version filter.")
    search_parser.add_argument("--doc-type", help="Optional document type filter.")
    search_parser.add_argument(
        "--preview-chars",
        type=int,
        default=240,
        help="Maximum content preview length for each hit.",
    )
    search_parser.set_defaults(handler=handle_search)

    return parser


def handle_doctor(_: argparse.Namespace) -> int:
    settings = load_settings()
    sources = load_sources(settings.paths.sources_config_path)
    bge_available, bge_message = BgeM3Embedder.dependency_status()
    store = MilvusStore.from_settings(settings)
    milvus_available, milvus_message = store.dependency_status()

    report = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "project_root": str(settings.paths.root),
        "sources_config_path": str(settings.paths.sources_config_path),
        "sources_config_exists": settings.paths.sources_config_path.exists(),
        "configured_sources": len(sources),
        "embedding_provider": settings.embedding_provider,
        "bge_model_name": settings.bge_m3.model_name,
        "bge_status": {"available": bge_available, "message": bge_message},
        "milvus_status": {"available": milvus_available, "message": milvus_message},
        "milvus_uri": settings.milvus.uri,
        "milvus_collection": settings.milvus.collection_name,
        "minimax_configured": bool(settings.minimax_api_key),
        "minimax_base_url": settings.minimax_base_url or "",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def handle_sources_list(_: argparse.Namespace) -> int:
    settings = load_settings()
    sources = load_sources(settings.paths.sources_config_path)
    if not sources:
        print("No sources are configured.")
        return 0

    for source in sources:
        status = "enabled" if source.enabled else "disabled"
        print(
            f"{source.source_id} [{status}] "
            f"framework={source.framework} language={source.language} "
            f"version={source.version} doc_type={source.doc_type} seeds={len(source.seed_urls)}"
        )
    return 0


def handle_ingest_fetch(args: argparse.Namespace) -> int:
    settings = load_settings()
    try:
        source = get_source(settings.paths.sources_config_path, args.source)
    except KeyError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    fetcher = SourceFetcher(settings.paths)
    try:
        result = fetcher.fetch_source(source, max_pages=args.max_pages, max_depth=args.max_depth)
    except Exception as exc:
        print(f"Failed to fetch source: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0


def handle_ingest_chunk(args: argparse.Namespace) -> int:
    settings = load_settings()
    try:
        get_source(settings.paths.sources_config_path, args.source)
    except KeyError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        result = chunk_source_documents(
            settings.paths,
            args.source,
            max_chars=args.max_chars,
            overlap_chars=args.overlap_chars,
        )
    except Exception as exc:
        print(f"Failed to chunk source documents: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0


def handle_index_init(args: argparse.Namespace) -> int:
    settings = load_settings()
    store = MilvusStore.from_settings(settings)
    try:
        result = store.ensure_collection(drop_existing=args.drop_existing)
    except MilvusStoreUnavailable as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except MilvusStoreError as exc:
        print(f"Failed to initialize collection: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def handle_index_build(args: argparse.Namespace) -> int:
    settings = load_settings()
    try:
        get_source(settings.paths.sources_config_path, args.source)
    except KeyError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        result = build_source_index(
            settings,
            args.source,
            reset_source=args.reset_source,
            limit=args.limit,
        )
    except (MilvusStoreUnavailable, MilvusStoreError, EmbeddingProviderUnavailable) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Failed to build index: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0


def handle_embed_demo(args: argparse.Namespace) -> int:
    settings = load_settings()
    embedder = BgeM3Embedder.from_settings(settings)
    try:
        vectors = embedder.embed_texts([args.text])
    except EmbeddingProviderUnavailable as exc:
        print(str(exc), file=sys.stderr)
        return 1

    first_vector = vectors[0]
    preview = [round(value, 6) for value in first_vector[:8]]
    print(
        json.dumps(
            {
                "model_name": embedder.model_name,
                "dimension": len(first_vector),
                "preview": preview,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def handle_search(args: argparse.Namespace) -> int:
    settings = load_settings()
    request = SearchRequest(
        query=args.query,
        top_k=max(1, args.top_k),
        source_id=args.source,
        framework=args.framework,
        language=args.language,
        version=args.version,
        doc_type=args.doc_type,
    )

    try:
        result = search_knowledge(settings, request)
    except (MilvusStoreUnavailable, MilvusStoreError, EmbeddingProviderUnavailable, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Failed to search knowledge base: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result.to_dict(preview_chars=max(20, args.preview_chars)), indent=2, ensure_ascii=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1
    return handler(args)
