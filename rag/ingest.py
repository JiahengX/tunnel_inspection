"""
负责批量扫描文件夹，把所有原始文件喂给 parser.py，然后得到标准化后的中间结果。

比如输出到：
	•	jsonl
	•	processed_docs.pkl
	•	processed_chunks.json

这一步相当于“原始资料 → 干净知识对象”。
"""