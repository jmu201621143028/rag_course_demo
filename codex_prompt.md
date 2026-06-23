你是一个资深 Python/NLP 工程师。请帮我创建一个“小型 RAG 文档问答系统”工程，用于 NLP 课程论文中的工程实践章节。目标不是做复杂算法创新，而是复现一个典型 RAG pipeline，并生成可用于论文写作的实验结果。

## 一、项目目标

实现一个面向课程文档/论文文档的中文 RAG 问答系统，支持：

1. 从本地文档中构建知识库；
2. 对文档进行文本抽取、切分、向量化和索引；
3. 根据用户问题检索相关片段；
4. 将检索片段拼接到 prompt 中，调用大模型生成答案；
5. 输出答案和引用来源片段；
6. 支持一组固定问题的批量测试，生成实验结果文件，便于写入论文。

系统不需要训练模型，只需要完成一个可运行、可复现的工程原型。

## 二、技术选型

请优先使用简单、稳定、容易复现的方案：

* Python 3.10+
* sentence-transformers 作为 embedding 模型
* 默认 embedding 模型使用：

  * `BAAI/bge-small-zh-v1.5`
  * 如果下载失败，允许在配置文件中切换为其他 sentence-transformers 模型
* FAISS 作为向量索引
* 文档支持：

  * `.txt`
  * `.md`
  * `.docx`
  * `.pdf`
* 大模型调用：

  * 支持 OpenAI-compatible API
  * API Key 从环境变量读取，不要写死在代码里
  * 允许配置 `OPENAI_API_KEY`
  * 允许配置 `OPENAI_BASE_URL`
  * 允许配置 `LLM_MODEL`
* 如果没有 API Key，系统应提供一个 fallback 模式：

  * 只返回检索片段摘要或直接拼接 top-k 片段
  * 保证工程仍然可以运行和测试检索流程

## 三、项目结构

请创建如下结构：

```text
rag_course_demo/
├── README.md
├── requirements.txt
├── config.yaml
├── data/
│   ├── docs/
│   └── questions.json
├── outputs/
│   ├── answers.jsonl
│   ├── retrieval_results.jsonl
│   └── evaluation.csv
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm_client.py
│   ├── rag_pipeline.py
│   ├── evaluator.py
│   └── utils.py
├── scripts/
│   ├── build_index.py
│   ├── ask.py
│   ├── batch_qa.py
│   └── evaluate.py
└── tests/
    └── test_splitter.py
```

## 四、核心功能要求

### 1. 文档加载

在 `document_loader.py` 中实现：

* 读取 `data/docs/` 目录下所有支持格式文档；
* 每个文档返回统一结构：

```python
{
    "doc_id": "...",
    "source": "文件路径",
    "text": "文档文本内容"
}
```

要求：

* `.txt` 和 `.md` 直接读取；
* `.docx` 使用 `python-docx`；
* `.pdf` 使用 `pypdf` 或 `pymupdf`；
* 文本中去除多余空行和连续空格；
* 保留文档来源信息，后续用于引用。

### 2. 文档切分

在 `text_splitter.py` 中实现中文友好的 chunk 切分：

* 默认 `chunk_size=500`
* 默认 `chunk_overlap=80`
* 尽量按段落、句号、分号、换行切分；
* 每个 chunk 返回：

```python
{
    "chunk_id": "...",
    "doc_id": "...",
    "source": "...",
    "text": "...",
    "start_char": 0,
    "end_char": 500
}
```

### 3. 向量化与索引

在 `embeddings.py` 中封装 sentence-transformers：

* 支持 batch encode；
* 支持 normalize embeddings；
* 使用配置文件指定模型名称。

在 `vector_store.py` 中封装 FAISS：

* 构建索引；
* 保存索引到本地；
* 保存 chunk metadata 到本地；
* 加载已有索引；
* 支持 top-k 检索。

索引保存路径：

```text
outputs/faiss.index
outputs/chunks.jsonl
```

### 4. 检索模块

在 `retriever.py` 中实现：

```python
retrieve(query: str, top_k: int = 5) -> list[dict]
```

每个结果包含：

```python
{
    "rank": 1,
    "score": 0.82,
    "source": "...",
    "chunk_id": "...",
    "text": "..."
}
```

### 5. RAG 生成模块

在 `rag_pipeline.py` 中实现完整流程：

```text
用户问题
↓
向量检索 top-k chunk
↓
构造 prompt
↓
调用大模型
↓
返回答案 + 引用来源
```

Prompt 要求：

```text
你是一个严谨的课程文档问答助手。
请只根据给定的参考资料回答问题。
如果参考资料中没有答案，请回答“根据当前文档无法确定”。
回答后请列出使用到的资料编号。
```

上下文格式：

```text
[资料1] 来源: xxx
内容: xxx

[资料2] 来源: xxx
内容: xxx
```

输出格式：

```json
{
  "question": "...",
  "answer": "...",
  "sources": [
    {
      "source": "...",
      "chunk_id": "...",
      "text": "..."
    }
  ]
}
```

### 6. 命令行脚本

实现以下脚本：

#### 构建索引

```bash
python scripts/build_index.py --docs data/docs --output outputs
```

功能：

* 加载文档；
* 切分 chunk；
* 生成 embedding；
* 构建 FAISS；
* 保存索引和 metadata；
* 打印文档数量、chunk 数量、embedding 维度。

#### 单条问答

```bash
python scripts/ask.py --question "RAG 为什么能够缓解大模型幻觉？" --top-k 5
```

输出：

* 用户问题；
* 生成答案；
* 检索到的 top-k 片段；
* 每个片段的 source 和 score。

#### 批量问答

```bash
python scripts/batch_qa.py --questions data/questions.json --output outputs/answers.jsonl
```

`questions.json` 格式：

```json
[
  {
    "id": "q1",
    "question": "RAG 为什么能够缓解大模型幻觉？",
    "reference_keywords": ["外部知识", "证据", "参数化知识", "可追溯"]
  }
]
```

#### 简单评价

```bash
python scripts/evaluate.py --answers outputs/answers.jsonl --output outputs/evaluation.csv
```

实现一个轻量级评价，不依赖复杂模型：

* `retrieval_hit`：检索片段是否包含 reference_keywords 中任意关键词；
* `answer_keyword_hit`：答案是否包含 reference_keywords 中任意关键词；
* `num_sources`：引用来源数量；
* `answer_length`：答案长度。

输出 CSV 字段：

```text
id,question,retrieval_hit,answer_keyword_hit,num_sources,answer_length
```

### 7. 示例问题

请在 `data/questions.json` 中内置 10 个适合 RAG 论文主题的问题，例如：

```json
[
  {
    "id": "q1",
    "question": "RAG 为什么能够缓解大语言模型的幻觉问题？",
    "reference_keywords": ["外部知识", "证据", "幻觉", "可追溯"]
  },
  {
    "id": "q2",
    "question": "RAG 系统中的文档切分为什么重要？",
    "reference_keywords": ["切分", "上下文", "chunk", "文档"]
  },
  {
    "id": "q3",
    "question": "稀疏检索和稠密检索有什么区别？",
    "reference_keywords": ["稀疏检索", "稠密检索", "关键词", "向量"]
  },
  {
    "id": "q4",
    "question": "为什么长上下文不能完全替代 RAG？",
    "reference_keywords": ["长上下文", "检索", "证据", "上下文"]
  },
  {
    "id": "q5",
    "question": "RAG 在文档问答场景中有什么优势？",
    "reference_keywords": ["文档问答", "来源", "证据", "知识库"]
  }
]
```

请补充到 10 个问题。

## 五、配置文件

`config.yaml` 至少包含：

```yaml
embedding_model: "BAAI/bge-small-zh-v1.5"
chunk_size: 500
chunk_overlap: 80
top_k: 5

llm:
  provider: "openai_compatible"
  model: "qwen-plus"
  temperature: 0.2
  max_tokens: 800
```

要求所有核心参数都从配置文件读取。

## 六、README 要求

请写清楚：

1. 项目简介；
2. 环境安装；
3. 如何放置文档；
4. 如何构建索引；
5. 如何单条提问；
6. 如何批量测试；
7. 如何查看实验结果；
8. 如何在论文中描述该工程实践。

README 中请给出一段可直接写进论文的简短描述：

```text
本文构建了一个小型课程文档 RAG 问答原型，用于验证检索增强生成在文档问答场景中的基本流程。系统首先对课程文档进行文本抽取和分块处理，随后利用中文向量表示模型生成文本嵌入，并通过 FAISS 建立向量索引。在问答阶段，系统根据用户问题检索 top-k 相关片段，将其作为上下文输入生成模型，最终输出答案及对应来源。该原型不涉及模型训练，重点在于复现 RAG 的文档切分、向量检索、上下文构造、答案生成和来源引用等关键环节。
```

## 七、代码质量要求

* 代码要清晰、模块化；
* 每个文件职责单一；
* 关键函数添加 docstring；
* 命令行参数使用 argparse；
* 路径处理使用 pathlib；
* 不要硬编码 API Key；
* 对缺少文档、缺少索引、API Key 不存在等情况给出友好错误提示；
* 保证在没有 API Key 的情况下也能完成检索和 fallback 答案输出；
* 生成的结果文件应适合直接截图或整理进论文。

## 八、最终交付

请完成完整工程代码，并确保以下命令可以运行：

```bash
pip install -r requirements.txt

python scripts/build_index.py --docs data/docs --output outputs

python scripts/ask.py --question "RAG 为什么能够缓解大模型幻觉？" --top-k 5

python scripts/batch_qa.py --questions data/questions.json --output outputs/answers.jsonl

python scripts/evaluate.py --answers outputs/answers.jsonl --output outputs/evaluation.csv
```

最后请给出一个简短说明，告诉我：

1. 工程实现了哪些模块；
2. 如何运行；
3. 论文中可以展示哪些实验结果；
4. 还有哪些可以继续改进的方向。
