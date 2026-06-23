"""Build a FAISS index from local documents."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.document_loader import load_documents
from src.embeddings import EmbeddingModel
from src.text_splitter import split_documents
from src.utils import load_config
from src.vector_store import FaissVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 RAG 文档向量索引")
    parser.add_argument("--docs", default="data/docs", help="文档目录")
    parser.add_argument("--output", default="outputs", help="索引输出目录")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(ROOT / args.config)
    docs_dir = ROOT / args.docs if not Path(args.docs).is_absolute() else Path(args.docs)
    output_dir = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)

    documents = load_documents(docs_dir)
    chunks = split_documents(
        documents,
        chunk_size=int(config.get("chunk_size", 500)),
        chunk_overlap=int(config.get("chunk_overlap", 80)),
    )
    if not chunks:
        raise RuntimeError("文档加载成功，但未生成任何 chunk，请检查文档内容。")

    embedder = EmbeddingModel(
        model_name=config.get("embedding_model", "BAAI/bge-small-zh-v1.5"),
        normalize=bool(config.get("normalize_embeddings", True)),
        batch_size=int(config.get("embedding_batch_size", 32)),
        allow_hash_fallback=bool(config.get("allow_hash_fallback", True)),
        hash_dim=int(config.get("hash_embedding_dim", 384)),
    )
    embeddings = embedder.encode([chunk["text"] for chunk in chunks])
    store = FaissVectorStore.build(embeddings, chunks)
    store.save(output_dir)

    print(f"文档数量: {len(documents)}")
    print(f"chunk 数量: {len(chunks)}")
    print(f"embedding 维度: {embeddings.shape[1]}")
    print(f"embedding backend: {embedder.backend_name}")
    print(f"索引保存到: {output_dir}")


if __name__ == "__main__":
    main()

