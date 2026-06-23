"""Run batch QA over a JSON question set."""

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
from src.utils import read_json, write_jsonl, load_config
from src.vector_store import FaissVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG 批量问答")
    parser.add_argument("--questions", default="data/questions.json", help="问题 JSON 文件")
    parser.add_argument("--output", default="outputs/answers.jsonl", help="答案输出 JSONL")
    parser.add_argument("--index-dir", default="outputs", help="索引目录")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(ROOT / args.config)
    questions_path = ROOT / args.questions if not Path(args.questions).is_absolute() else Path(args.questions)
    output_path = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    index_dir = ROOT / args.index_dir if not Path(args.index_dir).is_absolute() else Path(args.index_dir)

    embedder = EmbeddingModel(
        model_name=config.get("embedding_model", "BAAI/bge-small-zh-v1.5"),
        normalize=bool(config.get("normalize_embeddings", True)),
        batch_size=int(config.get("embedding_batch_size", 32)),
        allow_hash_fallback=bool(config.get("allow_hash_fallback", True)),
        hash_dim=int(config.get("hash_embedding_dim", 384)),
    )
    pipeline = RAGPipeline(
        Retriever(embedder, FaissVectorStore.load(index_dir)),
        LLMClient(config.get("llm", {})),
        top_k=int(config.get("top_k", 5)),
    )

    rows = []
    for item in read_json(questions_path):
        result = pipeline.answer(item["question"])
        result["id"] = item.get("id", "")
        result["reference_keywords"] = item.get("reference_keywords", [])
        rows.append(result)
        print(f"完成: {result['id']} {result['question']}")
    write_jsonl(output_path, rows)
    print(f"答案写入: {output_path}")


if __name__ == "__main__":
    main()

