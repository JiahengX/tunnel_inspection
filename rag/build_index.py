#!/usr/bin/env python3
"""
索引构建入口脚本。

功能：
    • 调用 ingest pipeline 解析 PDF 文档
    • 将文本分块 (chunking)
    • 生成向量嵌入 (embedding)
    • 建立 FAISS 向量索引
    • 保存索引和元数据

执行方式：
    python build_index.py
"""

from ingest import IngestPipeline


def main() -> None:
    """
    构建索引的主函数。
    """
    print("开始构建 RAG 索引...")

    pipeline = IngestPipeline()
    index, indexed_chunks = pipeline.run()

    print(f"\n索引构建完成！")
    print(f"• 总 chunk 数量: {len(indexed_chunks)}")
    print(f"• 向量索引大小: {index.ntotal}")
    print(f"• 索引文件: {index.index.filename if hasattr(index.index, 'filename') else '内存索引'}")
    print(f"• 元数据文件: rag/data/index/faiss_metadata.json")
    print(f"• 解析数据: rag/data/parsed/parsed_chunks.jsonl")


if __name__ == "__main__":
    main()