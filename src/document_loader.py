"""Load local TXT, Markdown, DOCX, and PDF documents."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .utils import normalize_text


SUPPORTED_EXTENSIONS = {".txt", ".md", ".docx", ".pdf"}


def _doc_id(path: Path) -> str:
    digest = hashlib.md5(str(path.resolve()).encode("utf-8")).hexdigest()[:10]
    return f"{path.stem}-{digest}"


def _read_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError("读取 .docx 需要安装 python-docx: pip install python-docx") from exc
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("读取 .pdf 需要安装 pypdf: pip install pypdf") from exc
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages)


def load_document(path: str | Path) -> dict[str, str]:
    """Load one supported document into a normalized dictionary."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"不支持的文档格式: {path}")

    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
    elif suffix == ".docx":
        text = _read_docx(path)
    else:
        text = _read_pdf(path)

    return {
        "doc_id": _doc_id(path),
        "source": str(path),
        "text": normalize_text(text),
    }


def load_documents(docs_dir: str | Path) -> list[dict[str, str]]:
    """Load all supported documents from a directory recursively."""
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"文档目录不存在: {docs_path}")
    paths = sorted(p for p in docs_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f"未在 {docs_path} 中找到支持格式文档: {sorted(SUPPORTED_EXTENSIONS)}")

    docs = [load_document(path) for path in paths]
    return [doc for doc in docs if doc["text"]]

