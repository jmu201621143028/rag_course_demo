"""Ask one question against a built RAG index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.embeddings import EmbeddingModel
from src.llm_client import LLMClient
from src.rag_pipeline import RAGPipeline
from src.retriever import Retriever
from src.utils import load_config
from src.vector_store import FaissVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG 单条问答")
    parser.add_argument("--question", required=True, help="用户问题")
    parser.add_argument("--top-k", type=int, default=None, help="检索 top-k")
    parser.add_argument("--index-dir", default="outputs", help="索引目录")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(ROOT / args.config)
    index_dir = ROOT / args.index_dir if not Path(args.index_dir).is_absolute() else Path(args.index_dir)
    top_k = args.top_k or int(config.get("top_k", 5))

    embedder = EmbeddingModel(
        model_name=config.get("embedding_model", "BAAI/bge-small-zh-v1.5"),
        normalize=bool(config.get("normalize_embeddings", True)),
        batch_size=int(config.get("embedding_batch_size", 32)),
        allow_hash_fallback=bool(config.get("allow_hash_fallback", True)),
        hash_dim=int(config.get("hash_embedding_dim", 384)),
    )
    store = FaissVectorStore.load(index_dir)
    pipeline = RAGPipeline(
        Retriever(embedder, store),
        LLMClient(config.get("llm", {})),
        top_k=top_k,
    )
    result = pipeline.answer(args.question, top_k=top_k)

    print(f"问题: {result['question']}\n")
    print(f"答案:\n{result['answer']}\n")
    print("检索片段:")
    for i, src in enumerate(result["sources"], start=1):
        text = src["text"].replace("\n", " ")
        print(f"[{i}] source={src['source']} score={src['score']:.4f} chunk_id={src['chunk_id']}")
        print(f"    {text[:240]}")


if __name__ == "__main__":
    main()

