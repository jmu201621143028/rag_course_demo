"""Embedding model wrapper based on sentence-transformers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass
class EmbeddingModel:
    """Encode texts with sentence-transformers, with an optional local fallback."""

    model_name: str
    normalize: bool = True
    batch_size: int = 32
    allow_hash_fallback: bool = True
    hash_dim: int = 384

    def __post_init__(self) -> None:
        self._model = None
        self._using_hash_fallback = False
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        except Exception as exc:  # pragma: no cover - depends on local model/network
            if not self.allow_hash_fallback:
                raise RuntimeError(
                    f"加载 embedding 模型失败: {self.model_name}。可检查网络或在 config.yaml 切换模型。"
                ) from exc
            self._using_hash_fallback = True
            print(
                f"[WARN] 无法加载 sentence-transformers 模型 {self.model_name}，"
                "已启用 deterministic hash embedding fallback，仅用于流程演示。"
            )

    @property
    def dimension(self) -> int:
        """Return embedding dimension."""
        if self._using_hash_fallback:
            return self.hash_dim
        dim = self._model.get_sentence_embedding_dimension()
        return int(dim)

    @property
    def backend_name(self) -> str:
        """Return active embedding backend name."""
        return "hash_fallback" if self._using_hash_fallback else self.model_name

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into a float32 numpy matrix."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        if self._using_hash_fallback:
            embeddings = np.vstack([self._hash_embed(text) for text in texts]).astype("float32")
        else:
            embeddings = self._model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > self.batch_size,
            ).astype("float32")
        if self.normalize and embeddings.size:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.maximum(norms, 1e-12)
        return embeddings

    def _hash_embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.hash_dim, dtype=np.float32)
        tokens = list(text)
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.hash_dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        return vec

