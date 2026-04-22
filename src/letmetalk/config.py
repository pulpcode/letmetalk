from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional at runtime
    load_dotenv = None


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    src_dir: Path
    configs_dir: Path
    data_dir: Path
    milvus_dir: Path
    env_file: Path
    sources_config_path: Path

    @classmethod
    def discover(cls) -> "ProjectPaths":
        root = Path(__file__).resolve().parents[2]
        return cls(
            root=root,
            src_dir=root / "src",
            configs_dir=root / "configs",
            data_dir=root / "data",
            milvus_dir=root / "milvus_db",
            env_file=root / ".env",
            sources_config_path=root / "configs" / "sources.toml",
        )

    def ensure_runtime_dirs(self) -> None:
        for path in (
            self.data_dir / "raw" / "pages",
            self.data_dir / "processed" / "documents",
            self.data_dir / "processed" / "chunks",
            self.data_dir / "eval",
            self.data_dir / "cache",
            self.milvus_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def raw_pages_dir(self, source_id: str) -> Path:
        return self.data_dir / "raw" / "pages" / source_id

    def documents_file(self, source_id: str) -> Path:
        return self.data_dir / "processed" / "documents" / f"{source_id}.jsonl"

    def chunks_file(self, source_id: str) -> Path:
        return self.data_dir / "processed" / "chunks" / f"{source_id}.jsonl"


@dataclass(frozen=True)
class BgeM3Settings:
    model_name: str
    use_fp16: bool
    max_length: int
    batch_size: int


@dataclass(frozen=True)
class MilvusSettings:
    uri: str
    collection_name: str
    token: str | None
    timeout_seconds: float
    dense_dim: int = 1024


@dataclass(frozen=True)
class AppSettings:
    paths: ProjectPaths
    embedding_provider: str
    bge_m3: BgeM3Settings
    milvus: MilvusSettings
    minimax_api_key: str | None
    minimax_base_url: str | None


def load_settings() -> AppSettings:
    paths = ProjectPaths.discover()
    if load_dotenv is not None and paths.env_file.exists():
        load_dotenv(paths.env_file, override=False)

    paths.ensure_runtime_dirs()

    embedding_provider = os.getenv("LETMETALK_EMBEDDING_PROVIDER", "bge_m3")
    bge_m3 = BgeM3Settings(
        model_name=os.getenv("LETMETALK_BGE_MODEL_NAME", "BAAI/bge-m3"),
        use_fp16=_parse_bool(os.getenv("LETMETALK_BGE_USE_FP16"), True),
        max_length=_parse_int(os.getenv("LETMETALK_BGE_MAX_LENGTH"), 512),
        batch_size=_parse_int(os.getenv("LETMETALK_BGE_BATCH_SIZE"), 8),
    )

    milvus_uri = os.getenv("LETMETALK_MILVUS_URI", str(paths.milvus_dir / "letmetalk.db"))
    milvus = MilvusSettings(
        uri=milvus_uri,
        collection_name=os.getenv("LETMETALK_MILVUS_COLLECTION", "knowledge_chunks"),
        token=os.getenv("LETMETALK_MILVUS_TOKEN"),
        timeout_seconds=float(os.getenv("LETMETALK_MILVUS_TIMEOUT_SECONDS", "10")),
    )

    return AppSettings(
        paths=paths,
        embedding_provider=embedding_provider,
        bge_m3=bge_m3,
        milvus=milvus,
        minimax_api_key=os.getenv("MINIMAX_API_KEY"),
        minimax_base_url=os.getenv("MINIMAX_BASE_URL"),
    )
