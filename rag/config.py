from pathlib import Path

# 路径配置
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PARSED_DATA_DIR = DATA_DIR / "parsed"
INDEX_DIR = DATA_DIR / "index"

FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
INDEX_EMBEDDINGS_PATH = INDEX_DIR / "faiss_embeddings.npy"

# 文档处理
PDF_GLOB = "*.pdf"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# 向量模型配置
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBEDDING_DEVICE = "cpu"

EMBEDDING_BATCH_SIZE = 32

# 向量数据库配置
VECTOR_DB_TYPE = "faiss"
REBUILD_INDEX = False

# 检索配置
TOP_K = 15

USE_RERANK = False
RERANK_MODEL_NAME = "BAAI/bge-reranker-base"

# MMR（最大边际相关性）配置
USE_MMR = True                    # 是否启用 MMR
MMR_LAMBDA = 0.7                 # 相似度权重 [0, 1]，接近1=更注重相关性，接近0=更注重多样性

# 输出结构（定义 / 严重程度 / 解决方案）
OUTPUT_SCHEMA = {
    "definition": "",
    "severity": "",
    "solution": ""
}

# 表格解析配置
TABLE_PARSE_MODE = "structured"
TABLE_TO_TEXT = True

# 大模型配置
LLM_MODEL_NAME = "deepseek-chat"
LLM_TEMPERATURE = 0.3

# 调试模式
DEBUG = True


