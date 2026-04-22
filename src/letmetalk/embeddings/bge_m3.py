from __future__ import annotations

import importlib.util
from typing import Any, Sequence

from .base import BaseEmbeddingProvider, EmbeddingProviderUnavailable


class BgeM3Embedder(BaseEmbeddingProvider):
    DEFAULT_DIMENSION = 1024

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        *,
        use_fp16: bool = True,
        max_length: int = 512,
        batch_size: int = 8,
    ) -> None:
        self.model_name = model_name
        self.use_fp16 = use_fp16
        self.max_length = max_length
        self.batch_size = batch_size
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._device: str | None = None

    @classmethod
    def from_settings(cls, settings: Any) -> "BgeM3Embedder":
        return cls(
            model_name=settings.bge_m3.model_name,
            use_fp16=settings.bge_m3.use_fp16,
            max_length=settings.bge_m3.max_length,
            batch_size=settings.bge_m3.batch_size,
        )

    @staticmethod
    def dependency_status() -> tuple[bool, str]:
        if importlib.util.find_spec("torch") is None:
            return (
                False,
                "PyTorch is not installed. Install local embedding dependencies with "
                "`uv sync --extra local-embedding`.",
            )
        if importlib.util.find_spec("transformers") is None:
            return (
                False,
                "transformers is not installed. Install local embedding dependencies with "
                "`uv sync --extra local-embedding`.",
            )
        return True, "torch and transformers are available."

    @property
    def dimension(self) -> int:
        return self.DEFAULT_DIMENSION

    def _resolve_runtime(self) -> tuple[str, Any]:
        import torch

        use_cuda = torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        dtype = torch.float16 if use_cuda and self.use_fp16 else torch.float32
        return device, dtype

    def _load_model(self) -> Any:
        available, message = self.dependency_status()
        if not available:
            raise EmbeddingProviderUnavailable(message)

        if self._model is not None and self._tokenizer is not None and self._device is not None:
            return self._model, self._tokenizer, self._device

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - guarded by dependency_status
            raise EmbeddingProviderUnavailable(message) from exc

        device, dtype = self._resolve_runtime()

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                dtype=dtype,
            )
            self._model.to(device)
            self._model.eval()
            self._device = device
        except Exception as exc:
            raise EmbeddingProviderUnavailable(
                "Failed to load the BGE-M3 model. Ensure the model is reachable from Hugging Face "
                "or already present in the local cache."
            ) from exc

        return self._model, self._tokenizer, self._device

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        import torch
        import torch.nn.functional as functional

        model, tokenizer, device = self._load_model()
        encoded_input = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded_input = {key: value.to(device) for key, value in encoded_input.items()}

        with torch.no_grad():
            model_output = model(**encoded_input)
            # BGE models use the CLS token embedding as the sentence representation.
            sentence_embeddings = model_output[0][:, 0]
            sentence_embeddings = functional.normalize(sentence_embeddings, p=2, dim=1)

        return sentence_embeddings.cpu().tolist()
