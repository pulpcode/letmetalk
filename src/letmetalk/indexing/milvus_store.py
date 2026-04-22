from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pymilvus import DataType, MilvusClient
from pymilvus.exceptions import ConnectionConfigException, MilvusException


class MilvusStoreError(RuntimeError):
    """Base error for Milvus store operations."""


class MilvusStoreUnavailable(MilvusStoreError):
    """Raised when local Milvus usage is unavailable in the environment."""


@dataclass(frozen=True)
class MilvusStore:
    uri: str
    collection_name: str
    token: str | None = None
    timeout_seconds: float = 10.0
    dense_dim: int = 1024

    @classmethod
    def from_settings(cls, settings: Any) -> "MilvusStore":
        return cls(
            uri=settings.milvus.uri,
            collection_name=settings.milvus.collection_name,
            token=settings.milvus.token,
            timeout_seconds=settings.milvus.timeout_seconds,
            dense_dim=settings.milvus.dense_dim,
        )

    @property
    def is_local_uri(self) -> bool:
        return "://" not in self.uri

    def dependency_status(self) -> tuple[bool, str]:
        if importlib.util.find_spec("pymilvus") is None:
            return False, "pymilvus is not installed."
        if self.is_local_uri and importlib.util.find_spec("milvus_lite") is None:
            if os.name == "nt":
                return (
                    False,
                    "Local Milvus Lite is unavailable in this Windows environment. "
                    "Use WSL2, Docker, or a remote Milvus server and set LETMETALK_MILVUS_URI accordingly.",
                )
            return (
                False,
                "milvus_lite is not installed. Local Milvus files require "
                "`pip install pymilvus[milvus_lite]` or `pip install milvus-lite`.",
            )
        if self.is_local_uri:
            return True, "pymilvus and milvus_lite are available for local file-based Milvus."
        return True, "pymilvus is available for a remote Milvus connection."

    def _create_client(self) -> MilvusClient:
        available, message = self.dependency_status()
        if not available:
            raise MilvusStoreUnavailable(message)

        if self.is_local_uri:
            Path(self.uri).parent.mkdir(parents=True, exist_ok=True)
        try:
            if self.is_local_uri:
                return MilvusClient(uri=self.uri, timeout=self.timeout_seconds)
            if self.token:
                return MilvusClient(uri=self.uri, token=self.token, timeout=self.timeout_seconds)
            return MilvusClient(uri=self.uri, timeout=self.timeout_seconds)
        except ConnectionConfigException as exc:
            raise MilvusStoreUnavailable(
                "Unable to open the configured Milvus connection. "
                "Check the URI, token, and whether the server is reachable."
            ) from exc

    def _build_schema(self) -> Any:
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="chunk_id", datatype=DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=32768)
        schema.add_field(field_name="framework", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name="language", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="version", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="doc_type", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="source_id", datatype=DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="heading_path", datatype=DataType.VARCHAR, max_length=1024)
        schema.add_field(field_name="source_url", datatype=DataType.VARCHAR, max_length=2048)
        schema.add_field(field_name="authority_score", datatype=DataType.FLOAT)
        schema.add_field(field_name="publish_ts", datatype=DataType.INT64)
        schema.add_field(field_name="chunk_order", datatype=DataType.INT64)
        return schema

    def _build_index_params(self) -> Any:
        index_params = MilvusClient.prepare_index_params()
        index_params.add_index(field_name="embedding", index_type="AUTOINDEX", metric_type="COSINE")
        return index_params

    def ensure_collection(self, *, drop_existing: bool = False) -> dict[str, Any]:
        client = self._create_client()
        existed_before_call = client.has_collection(self.collection_name)
        existed = existed_before_call

        if existed and drop_existing:
            client.drop_collection(self.collection_name)
            existed = False

        created = False
        if not existed:
            client.create_collection(
                collection_name=self.collection_name,
                schema=self._build_schema(),
                index_params=self._build_index_params(),
            )
            created = True

        return {
            "collection_name": self.collection_name,
            "uri": self.uri,
            "created": created,
            "existed_before_call": existed_before_call,
        }

    def delete_by_source(self, source_id: str) -> dict[str, int]:
        client = self._create_client()
        escaped = source_id.replace("\\", "\\\\").replace("'", "\\'")
        return client.delete(
            collection_name=self.collection_name,
            filter=f"source_id == '{escaped}'",
        )

    def upsert_rows(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        client = self._create_client()
        return client.upsert(self.collection_name, rows)

    def search(
        self,
        query_vector: list[float],
        *,
        limit: int = 5,
        scalar_filter: str = "",
        output_fields: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        client = self._create_client()
        try:
            if not client.has_collection(self.collection_name):
                raise MilvusStoreError(
                    f"Milvus collection '{self.collection_name}' does not exist. Run `letmetalk index init` first."
                )
            result = client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                filter=scalar_filter,
                limit=limit,
                output_fields=output_fields,
                search_params={"metric_type": "COSINE"},
                anns_field="embedding",
                timeout=self.timeout_seconds,
            )
        except MilvusException as exc:
            raise MilvusStoreError(f"Milvus search failed: {exc}") from exc

        if not result:
            return []
        return result[0]

    def flush(self) -> None:
        client = self._create_client()
        client.flush(self.collection_name)
