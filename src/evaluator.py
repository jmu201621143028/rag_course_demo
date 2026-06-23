"""Lightweight keyword-based evaluation for course experiments."""

from __future__ import annotations

import csv
from pathlib import Path

from .utils import read_jsonl


def contains_any(text: str, keywords: list[str]) -> bool:
    """Return whether text contains any keyword."""
    return any(keyword and keyword in text for keyword in keywords)


def evaluate_answers(answers_path: str | Path, output_path: str | Path) -> list[dict]:
    """Evaluate JSONL answers and write CSV metrics."""
    rows = read_jsonl(answers_path)
    metrics: list[dict] = []
    for row in rows:
        keywords = row.get("reference_keywords", [])
        retrieval_text = "\n".join(src.get("text", "") for src in row.get("sources", []))
        answer = row.get("answer", "")
        metrics.append(
            {
                "id": row.get("id", ""),
                "question": row.get("question", ""),
                "retrieval_hit": int(contains_any(retrieval_text, keywords)),
                "answer_keyword_hit": int(contains_any(answer, keywords)),
                "num_sources": len(row.get("sources", [])),
                "answer_length": len(answer),
            }
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "question", "retrieval_hit", "answer_keyword_hit", "num_sources", "answer_length"],
        )
        writer.writeheader()
        writer.writerows(metrics)
    return metrics

