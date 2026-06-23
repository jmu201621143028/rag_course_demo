"""Chinese-friendly text chunking."""

from __future__ import annotations

import re
from typing import Iterable


BOUNDARY_PATTERN = re.compile(r"(?<=[。！？；;!?])|[\n]+")


def _candidate_segments(text: str) -> Iterable[tuple[str, int, int]]:
    cursor = 0
    for match in BOUNDARY_PATTERN.finditer(text):
        end = match.end()
        segment = text[cursor:end].strip()
        if segment:
            start = text.find(segment, cursor, end)
            yield segment, start, start + len(segment)
        cursor = end
    tail = text[cursor:].strip()
    if tail:
        start = text.find(tail, cursor)
        yield tail, start, start + len(tail)


def split_document(
    document: dict[str, str],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[dict[str, object]]:
    """Split one loaded document into overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须满足 0 <= chunk_overlap < chunk_size")

    text = document["text"]
    chunks: list[dict[str, object]] = []
    buffer = ""
    start_char: int | None = None
    end_char = 0

    def flush() -> None:
        nonlocal buffer, start_char, end_char
        content = buffer.strip()
        if not content or start_char is None:
            buffer = ""
            start_char = None
            return
        chunk_index = len(chunks)
        chunks.append(
            {
                "chunk_id": f"{document['doc_id']}_chunk_{chunk_index:04d}",
                "doc_id": document["doc_id"],
                "source": document["source"],
                "text": content,
                "start_char": start_char,
                "end_char": end_char,
            }
        )
        if chunk_overlap > 0:
            overlap_text = content[-chunk_overlap:]
            overlap_start = max(end_char - len(overlap_text), start_char)
            buffer = overlap_text
            start_char = overlap_start
        else:
            buffer = ""
            start_char = None

    for segment, seg_start, seg_end in _candidate_segments(text):
        if len(segment) > chunk_size:
            if buffer.strip():
                flush()
            step = chunk_size - chunk_overlap
            for pos in range(0, len(segment), step):
                piece = segment[pos : pos + chunk_size].strip()
                if not piece:
                    continue
                piece_start = seg_start + pos
                chunks.append(
                    {
                        "chunk_id": f"{document['doc_id']}_chunk_{len(chunks):04d}",
                        "doc_id": document["doc_id"],
                        "source": document["source"],
                        "text": piece,
                        "start_char": piece_start,
                        "end_char": piece_start + len(piece),
                    }
                )
                if pos + chunk_size >= len(segment):
                    break
            buffer = ""
            start_char = None
            continue

        separator = "\n" if buffer else ""
        projected_len = len(buffer) + len(separator) + len(segment)
        if buffer and projected_len > chunk_size:
            flush()
            separator = "\n" if buffer else ""

        if start_char is None:
            start_char = seg_start
        buffer = f"{buffer}{separator}{segment}"
        end_char = seg_end

    if buffer.strip():
        flush()
    return chunks


def split_documents(
    documents: list[dict[str, str]],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[dict[str, object]]:
    """Split many loaded documents into chunks."""
    chunks: list[dict[str, object]] = []
    for doc in documents:
        chunks.extend(split_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return chunks

