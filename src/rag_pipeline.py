"""End-to-end RAG pipeline."""

from __future__ import annotations

from .llm_client import LLMClient
from .retriever import Retriever


SYSTEM_INSTRUCTION = """你是一个严谨的文档问答助手。
请只根据给定的参考资料回答问题，不要引入资料外的设定。
如果参考资料中直接包含答案，或可以由资料中的句子直接推出答案，请给出简洁明确的回答。
只有在所有参考资料都没有相关信息时，才回答“根据当前文档无法确定”。
回答后请列出使用到的资料编号。"""


class RAGPipeline:
    """Retrieve context, build prompt, call LLM, and return sources."""

    def __init__(self, retriever: Retriever, llm_client: LLMClient, top_k: int = 5):
        self.retriever = retriever
        self.llm_client = llm_client
        self.top_k = top_k

    def answer(self, question: str, top_k: int | None = None) -> dict:
        """Answer one question with citations."""
        k = top_k or self.top_k
        contexts = self.retriever.retrieve(question, top_k=k)
        prompt = self.build_prompt(question, contexts)
        answer = self.llm_client.generate(prompt, contexts)
        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"source": c["source"], "chunk_id": c["chunk_id"], "text": c["text"], "score": c["score"]}
                for c in contexts
            ],
        }

    @staticmethod
    def build_prompt(question: str, contexts: list[dict]) -> str:
        """Construct a Chinese RAG prompt."""
        context_text = "\n\n".join(
            f"[资料{i}] 来源: {ctx['source']}\n内容: {ctx['text']}" for i, ctx in enumerate(contexts, start=1)
        )
        return f"{SYSTEM_INSTRUCTION}\n\n参考资料:\n{context_text}\n\n问题: {question}\n答案:"
