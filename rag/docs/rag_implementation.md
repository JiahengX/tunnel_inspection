# RAG System Implementation

> 隧道检测 RAG（检索增强生成）系统的技术实现文档

## 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                         RAG System                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌─────────┐ │
│  │ parser.py│ ──► │ ingest.py│ ──► │retrieve.py│ ──► │chat.py │ │
│  └──────────┘     └──────────┘     └──────────┘     └─────────┘ │
│       │                │                 │                │       │
│       ▼                ▼                 ▼                ▼       │
│   PDF 解析        分块+向量化        向量检索          问答生成     │
│                  +建索引           +MMR重排           +LLM调用     │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## 模块说明

### 1. parser.py - PDF 解析器

**功能**：读取原始 PDF 文件，提取文本和表格

**核心类**：`PDFParser`

**主要方法**：
- `parse_pdf(pdf_path)` → `list[ParsedChunk]`：解析单个 PDF
- `parse_all_pdfs()` → `list[ParsedChunk]`：解析所有 PDF

**输出数据结构** `ParsedChunk`：
```python
@dataclass
class ParsedChunk:
    chunk_id: str           # 唯一标识
    doc_id: str             # 文档 ID
    source: str             # 原始文件路径
    page: int               # 页码
    content_type: str       # "text" 或 "table"
    content: str            # 文本内容
    metadata: dict           # 附加元数据
```

---

### 2. ingest.py - 数据入库流水线

**功能**：将解析后的文本分块、向量化、构建 FAISS 索引

**核心类**：`IngestPipeline`

**主要方法**：
- `run()` → `(faiss.Index, list[IndexedChunk])`：执行完整入库流程
- `build_indexed_chunks(parsed_chunks)`：将 ParsedChunk 转换为 IndexedChunk
- `split_text(text)` → `list[str]`：滑动窗口分块
- `embed_texts(texts)` → `np.ndarray`：文本向量化
- `build_faiss_index(indexed_chunks)` → `faiss.Index`：构建向量索引

**分块策略**：
- `CHUNK_SIZE = 500`：每个 chunk 最大字符数
- `CHUNK_OVERLAP = 100`：相邻 chunk 重叠字符数
- 步长 = CHUNK_SIZE - CHUNK_OVERLAP = 400

**输出文件**：
| 文件 | 说明 |
|------|------|
| `data/parsed/parsed_chunks.jsonl` | 解析后的 JSONL 数据 |
| `data/index/faiss.index` | FAISS 向量索引 |
| `data/index/faiss_metadata.json` | 索引元数据（chunk_id、content 等） |
| `data/index/faiss_embeddings.npy` | 所有 chunk 的向量（用于 MMR） |

**使用方式**：
```python
# 修改 config.py 中 REBUILD_INDEX=True 可强制重建索引
python build_index.py
```

---

### 3. retrieve.py - 检索器

**功能**：加载 FAISS 索引，执行向量检索和 MMR 多样化

**核心类**：`Retriever`

**主要方法**：
- `retrieve(query, top_k, use_mmr, lambda_param)` → `list[RetrievedChunk]`：检索相关 chunk
- `_mmr_select(candidates, select_k, lambda_param)`：MMR 贪心选择算法
- `_rerank(query, candidates, top_k)`：CrossEncoder 重排序

**检索流程**：

```
Query → 向量化 → FAISS 搜索 → [MMR 阶段1] → [重排序] → [MMR 阶段2] → 返回结果
                    ↓
              top_k * 4 候选
```

**MMR（最大边际相关性）算法**：

公式：
```
MMR_score = λ * sim(query, doc) - (1-λ) * max_sim(doc, selected_docs)
```

- λ 接近 1：更注重相关性
- λ 接近 0：更注重多样性

MMR 贪心选择流程：
1. 选择与 query 相似度最高的 chunk 作为首个
2. 迭代选择 MMR 分数最高的未选 chunk
3. 直到选出 select_k 个

**配置参数**（config.py）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `TOP_K` | 15 | 返回的 chunk 数量 |
| `USE_MMR` | True | 是否启用 MMR |
| `MMR_LAMBDA` | 0.7 | 相似度权重 |
| `USE_RERANK` | False | 是否启用 CrossEncoder 重排序 |

**输出数据结构** `RetrievedChunk`：
```python
@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    source: str
    page: int
    content_type: str
    content: str
    metadata: dict
    score: float          # 相似度分数
    rank: int             # 排名（1-based）
    embedding: np.ndarray # 向量（用于 MMR）
```

---

### 4. chat.py - 问答系统

**功能**：集成检索和 LLM，生成结构化答案

**核心类**：`QASystem`

**主要方法**：
- `ask(query)` → `QAAnswer`：执行问答
- `build_prompt(query, contexts)`：构建 prompt
- `call_llm(prompt, system_instruction)`：调用 LLM

**输出数据结构** `QAAnswer`：
```python
@dataclass
class QAAnswer:
    answer: str           # 原始答案
    definition: str      # 定义
    severity: str        # 严重程度
    solution: str        # 解决方案
    sources: list        # 引用来源
```

---

## 技术细节

### 向量化模型

- **Embedding 模型**：`BAAI/bge-small-z1.5`
  - 维度：512
  - 中英文支持
  - 已归一化（可直接用内积近似余弦相似度）

### FAISS 索引

- **索引类型**：`IndexFlatIP`（内积索引）
- 适合中小规模数据（当前 521 个向量）
- 优点：简单、稳定、精确

### LLM 配置

- **模型**：`deepseek-chat`
- **温度**：0.3（较低，保持稳定性）
- **API 配置**：通过 `config_api.py` 管理（不提交到 GitHub）

---

## 常见问题

### 1. Mac 上运行段错误（exit code 139）

**原因**：PyTorch 多线程问题

**解决方案**：在 `retrieve.py` 开头添加环境变量限制：
```python
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)
```

### 2. MMR 不生效

**原因**：未保存 chunk embeddings

**解决方案**：重建索引以生成 `faiss_embeddings.npy`

### 3. 检索结果重复

**说明**：同一页面的多个 chunk 可能讨论不同内容，MMR 保留它们是正确的行为

---

## 后续优化方向

1. **页面级多样性**：在 MMR 中增加页面惩罚
2. **混合检索**：结合关键词检索（如 BM25）
3. **增量索引**：支持新增文档时增量更新索引
4. **重排模型**：启用 `USE_RERANK=True` 使用 CrossEncoder

---

## 修改记录

| 日期 | 版本 | 修改内容 |
|------|------|----------|
| 2026-04-21 | v1.0 | 初始实现：PDF 解析、分块、向量化、FAISS 索引 |
| 2026-04-21 | v1.1 | 添加 MMR 多样性检索（两阶段） |
