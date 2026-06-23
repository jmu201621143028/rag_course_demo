# 小型 RAG 文档问答系统

这是一个用于 NLP 课程论文工程实践章节的小型中文 RAG 文档问答原型。系统支持从本地 `.txt`、`.md`、`.docx`、`.pdf` 文档构建知识库，完成文本抽取、中文友好切分、向量化、FAISS 索引、top-k 检索、OpenAI-compatible 大模型生成和来源引用输出。

项目目标不是训练新模型或提出复杂算法，而是复现一个典型、可运行、可复现的 RAG pipeline，并生成便于论文展示的批量问答结果和轻量级评价文件。

## 项目结构

```text
rag_course_demo/
├── README.md
├── requirements.txt
├── config.yaml
├── data/
│   ├── docs/
│   └── questions.json
├── outputs/
├── src/
├── scripts/
└── tests/
```

## 环境安装

建议使用 Python 3.10+。

```bash
cd rag_course_demo
pip install -r requirements.txt
```

默认 embedding 模型为 `BAAI/bge-small-zh-v1.5`。如果模型下载失败，可以在 `config.yaml` 中替换为其他 sentence-transformers 模型。工程也提供 deterministic hash embedding fallback，便于在离线或模型不可用时先跑通流程；该模式只适合工程演示，不适合作为正式检索效果结论。

## 放置文档

把课程资料、论文笔记或实验说明放入：

```text
data/docs/
```

支持格式包括 `.txt`、`.md`、`.docx`、`.pdf`。仓库内已放入一份 `data/docs/rag_overview.md` 示例文档，便于首次运行。

## 构建索引

```bash
python scripts/build_index.py --docs data/docs --output outputs
```

脚本会输出文档数量、chunk 数量、embedding 维度和索引保存路径。生成文件包括：

```text
outputs/faiss.index
outputs/chunks.jsonl
```

## 单条提问

```bash
python scripts/ask.py --question "RAG 为什么能够缓解大模型幻觉？" --top-k 5
```

如果设置了 `OPENAI_API_KEY`，系统会调用 OpenAI-compatible Chat API。可选环境变量：

```bash
export OPENAI_API_KEY="你的 API Key"
export OPENAI_BASE_URL="https://api.example.com/v1"
export LLM_MODEL="qwen-plus"
```

如果没有 API Key，系统会进入 fallback 模式，直接基于检索到的 top-k 片段生成可读输出，保证检索流程仍然可以测试。

## 批量测试

`data/questions.json` 内置了 10 个适合 RAG 论文主题的问题，每个问题包含 `id`、`question` 和 `reference_keywords`。

```bash
python scripts/batch_qa.py --questions data/questions.json --output outputs/answers.jsonl
```

输出文件 `outputs/answers.jsonl` 每行包含问题、答案、引用来源和人工关键词，可直接用于论文结果整理。

## 简单评价

```bash
python scripts/evaluate.py --answers outputs/answers.jsonl --output outputs/evaluation.csv
```

评价字段包括：

- `retrieval_hit`：检索片段是否包含任一 reference keyword；
- `answer_keyword_hit`：答案是否包含任一 reference keyword；
- `num_sources`：引用来源数量；
- `answer_length`：答案长度。

`outputs/evaluation.csv` 可直接截图、制表或汇总到课程论文中。

## 配置说明

核心参数位于 `config.yaml`：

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

可以调整 `chunk_size`、`chunk_overlap` 和 `top_k`，观察它们对检索命中、答案长度和引用数量的影响。

## 论文描述示例

本文构建了一个小型课程文档 RAG 问答原型，用于验证检索增强生成在文档问答场景中的基本流程。系统首先对课程文档进行文本抽取和分块处理，随后利用中文向量表示模型生成文本嵌入，并通过 FAISS 建立向量索引。在问答阶段，系统根据用户问题检索 top-k 相关片段，将其作为上下文输入生成模型，最终输出答案及对应来源。该原型不涉及模型训练，重点在于复现 RAG 的文档切分、向量检索、上下文构造、答案生成和来源引用等关键环节。

## 可展示的实验结果

课程论文中可以展示以下内容：

- 文档数量、chunk 数量、embedding 维度；
- 单条问题的检索 top-k 片段、score、source 和 chunk_id；
- 批量问答输出样例；
- `evaluation.csv` 中的 keyword hit、来源数量和答案长度；
- 不同 `top_k`、`chunk_size`、`chunk_overlap` 设置下的对比表。

## 可继续改进方向

- 增加 BM25 与向量检索的混合检索；
- 引入 reranker 对 top-k 结果重排序；
- 使用更严格的人工标注或 LLM-as-a-judge 评价答案质量；
- 增加 Web UI 或 Streamlit 页面；
- 对 PDF 版面解析、表格抽取和多文档去重做增强。

