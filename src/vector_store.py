"""FAISS vector store with JSONL metadata."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .utils import read_jsonl, write_jsonl


class FaissVectorStore:
    """Build, save, load, and search a FAISS inner-product index."""

    def __init__(self, index=None, chunks: list[dict] | None = None):
        self.index = index
        self.chunks = chunks or []

    @classmethod
    def build(cls, embeddings: np.ndarray, chunks: list[dict]) -> "FaissVectorStore":
        """Build an IndexFlatIP over normalized embeddings."""
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValueError("embeddings 必须是非空二维矩阵")
        if embeddings.shape[0] != len(chunks):
            raise ValueError("embedding 数量与 chunk 数量不一致")
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("构建向量索引需要安装 faiss-cpu: pip install faiss-cpu") from exc
        index = faiss.IndexFlatIP(int(embeddings.shape[1]))
        index.add(embeddings.astype("float32"))
        return cls(index=index, chunks=chunks)

    def save(self, output_dir: str | Path) -> None:
        """Save FAISS index and chunk metadata."""
        if self.index is None:
            raise ValueError("没有可保存的 FAISS index")
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("保存向量索引需要安装 faiss-cpu: pip install faiss-cpu") from exc
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(output_dir / "faiss.index"))
        write_jsonl(output_dir / "chunks.jsonl", self.chunks)

    @classmethod
    def load(cls, output_dir: str | Path) -> "FaissVectorStore":
        """Load FAISS index and chunk metadata from an output directory."""
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("加载向量索引需要安装 faiss-cpu: pip install faiss-cpu") from exc
        output_dir = Path(output_dir)
        index_path = output_dir / "faiss.index"
        chunks_path = output_dir / "chunks.jsonl"
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"缺少索引文件，请先运行 build_index.py。需要: {index_path} 和 {chunks_path}"
            )
        return cls(index=faiss.read_index(str(index_path)), chunks=read_jsonl(chunks_path))

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        """Search top-k chunks by inner product score."""
        if self.index is None:
            raise ValueError("FAISS index 尚未加载")
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        scores, indices = self.index.search(query_embedding.astype("float32"), top_k)
        results: list[dict] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.chunks):
                continue
            item = dict(self.chunks[int(idx)])
            item["rank"] = rank
            item["score"] = float(score)
            results.append(item)
        return results

