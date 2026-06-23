from src.text_splitter import split_document


def test_split_document_keeps_metadata_and_limits_size():
    doc = {
        "doc_id": "demo",
        "source": "demo.md",
        "text": "第一段介绍 RAG。第二段介绍文档切分很重要。第三段介绍向量检索和来源引用。",
    }

    chunks = split_document(doc, chunk_size=22, chunk_overlap=5)

    assert chunks
    assert all(chunk["doc_id"] == "demo" for chunk in chunks)
    assert all(chunk["source"] == "demo.md" for chunk in chunks)
    assert all(len(chunk["text"]) <= 22 for chunk in chunks)
    assert chunks[0]["chunk_id"] == "demo_chunk_0000"


def test_split_document_rejects_invalid_overlap():
    doc = {"doc_id": "demo", "source": "demo.md", "text": "文本。"}

    try:
        split_document(doc, chunk_size=10, chunk_overlap=10)
    except ValueError as exc:
        assert "chunk_overlap" in str(exc)
    else:
        raise AssertionError("expected ValueError")

