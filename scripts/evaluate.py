"""Evaluate batch QA results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluator import evaluate_answers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="轻量级 RAG 结果评价")
    parser.add_argument("--answers", default="outputs/answers.jsonl", help="answers JSONL 文件")
    parser.add_argument("--output", default="outputs/evaluation.csv", help="评价 CSV 输出路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    answers_path = ROOT / args.answers if not Path(args.answers).is_absolute() else Path(args.answers)
    output_path = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    metrics = evaluate_answers(answers_path, output_path)
    print(f"评价样本数: {len(metrics)}")
    print(f"评价结果写入: {output_path}")


if __name__ == "__main__":
    main()

