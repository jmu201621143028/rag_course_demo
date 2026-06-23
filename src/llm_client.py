"""OpenAI-compatible LLM client with no-key fallback."""

from __future__ import annotations

import os


class LLMClient:
    """Call an OpenAI-compatible chat API or generate a retrieval-only fallback."""

    def __init__(self, config: dict):
        self.config = config
        self.model = os.getenv("LLM_MODEL") or config.get("model", "qwen-plus")
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.base_url = os.getenv("OPENAI_BASE_URL")

    @property
    def available(self) -> bool:
        """Whether an API key is available."""
        return bool(self.api_key)

    def generate(self, prompt: str, contexts: list[dict]) -> str:
        """Generate an answer from the prompt, or return a fallback answer."""
        if not self.available:
            return self._fallback_answer(contexts)

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("调用大模型需要安装 openai: pip install openai") from exc

        client_kwargs = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        client = OpenAI(**client_kwargs)
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=float(self.config.get("temperature", 0.2)),
            max_tokens=int(self.config.get("max_tokens", 800)),
        )
        return response.choices[0].message.content or ""

    def _fallback_answer(self, contexts: list[dict]) -> str:
        if not contexts:
            return "根据当前文档无法确定。"
        snippets = []
        for idx, ctx in enumerate(contexts, start=1):
            text = ctx["text"].replace("\n", " ")
            snippets.append(f"资料{idx}: {text[:220]}")
        return (
            "未检测到 OPENAI_API_KEY，以下为基于检索片段的 fallback 答案，"
            "可用于验证检索流程：\n" + "\n".join(snippets) + "\n使用资料编号: "
            + "、".join(str(i) for i in range(1, len(contexts) + 1))
        )

