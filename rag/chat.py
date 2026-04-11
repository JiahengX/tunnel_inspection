from __future__ import annotations

from typing import Any, Optional
from dataclasses import dataclass

from config import (
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    TOP_K,
    DEBUG,
)
from retrieve import Retriever, RetrievedChunk


@dataclass
class QAAnswer:
    """
    QA 系统返回的答案结构。

    字段说明：
        answer: LLM 生成的答案文本。
        citations: 引用的 chunk 列表。
        structured_output: 按 OUTPUT_SCHEMA 生成的格式化输出（如果支持）。
        raw_response: LLM 的原始响应（用于调试）。
    """
    answer: str
    citations: list[RetrievedChunk]
    structured_output: Optional[dict[str, Any]]
    raw_response: Optional[str]


class QASystem:
    """
    问答系统，负责：
        • 调用检索器获取相关上下文
        • 构建 LLM prompt
        • 调用 LLM 生成答案
        • 解析和格式化输出
    """

    def __init__(self, retriever: Optional[Retriever] = None) -> None:
        """
        初始化问答系统。

        参数：
            retriever: 检索器实例。如果为 None，则新建一个。
        """
        print("初始化问答系统...")

        self.retriever = retriever or Retriever()
        self.model_name = LLM_MODEL_NAME
        self.temperature = LLM_TEMPERATURE
        self.top_k = TOP_K

        # 初始化 LLM 客户端
        self.llm_client = self._init_llm_client()

    def _init_llm_client(self):
        """
        初始化 LLM 客户端。

        支持：
            - OpenAI 兼容 API（包括通义千问、DeepSeek 等）
            - 优先从 config_api.py 读取配置
            - 回退到环境变量 OPENAI_API_KEY 和 OPENAI_BASE_URL

        返回：
            LLM 客户端实例。
        """
        try:
            import openai
        except ImportError:
            raise ImportError("请安装 openai 库：pip install openai")

        import os

        # 优先尝试从 config_api.py 读取配置
        api_key = None
        base_url = None

        try:
            import config_api
            api_key = getattr(config_api, "OPENAI_API_KEY", None)
            base_url = getattr(config_api, "OPENAI_BASE_URL", None)

            if api_key and api_key != "your-deepseek-api-key-here":
                print("使用 config_api.py 中的 API 配置")
            elif api_key == "your-deepseek-api-key-here":
                print("警告：config_api.py 中使用的是示例 API 密钥，请替换为实际密钥")
                api_key = None  # 重置，以便回退到环境变量
        except ImportError:
            print("config_api.py 未找到，将使用环境变量")

        # 回退到环境变量
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY")
        if not base_url:
            base_url = os.getenv("OPENAI_BASE_URL")

        if not api_key:
            print("警告：未找到 API 密钥。请设置以下任一方式：")
            print("  1. 创建 rag/config_api.py 文件并设置 OPENAI_API_KEY")
            print("  2. 设置环境变量 OPENAI_API_KEY")
            print("  3. 直接在 chat.py 中配置")
            print("LLM 调用将失败，请先配置 API 密钥")

        client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
        )

        print(f"LLM 客户端初始化完成，模型: {self.model_name}")
        return client

    def build_prompt(self, query: str, contexts: list[RetrievedChunk]) -> tuple[str, str]:
        """
        构建 LLM prompt。

        参数：
            query: 用户查询。
            contexts: 检索到的相关上下文。

        返回：
            一个二元组：
            - system_instruction: 系统级指令
            - prompt: 用户消息内容（上下文 + 问题）
        """
        # 1. 系统指令
        system_instruction = """你是一个专业的隧道病害检测专家，根据提供的标准文档回答问题。

要求：
1. 仅使用提供的上下文信息回答问题，不要编造信息。
2. 如果上下文没有相关信息，如实回答“根据提供的资料，没有找到相关信息”。
3. 答案应准确、专业、简洁。
4. 如果涉及病害，请尽量按照以下结构组织答案：
   - 定义：病害的基本定义和特征
   - 严重程度：根据标准判断的严重程度等级
   - 解决方案：推荐的修复和处理方案
"""

        # 2. 格式化上下文
        context_parts = []
        for i, ctx in enumerate(contexts, 1):
            context_parts.append(f"[文献 {i}]")
            context_parts.append(f"来源：{ctx.source}，第 {ctx.page} 页")
            context_parts.append(f"内容：{ctx.content}")
            context_parts.append("")

        contexts_text = "\n".join(context_parts)

        # 3. 用户查询
        user_query = f"问题：{query}"

        # 4. 完整 prompt（仅包含上下文和用户问题）
        prompt = f"""以下是检索到的参考资料：

{contexts_text}

{user_query}

请根据以上信息回答问题："""

        return system_instruction, prompt

    def call_llm(self, prompt: str, system_instruction: str) -> str:
        """
        调用 LLM 生成答案。

        参数：
            prompt: 用户消息内容（上下文 + 问题）。
            system_instruction: 系统级指令。

        返回：
            LLM 生成的文本。
        """
        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=1000,
            )

            answer = response.choices[0].message.content
            if DEBUG:
                print(f"LLM 响应：{answer}")

            return answer.strip()

        except Exception as e:
            error_msg = f"LLM 调用失败：{str(e)}"
            print(error_msg)
            if DEBUG:
                import traceback
                traceback.print_exc()
            return f"抱歉，生成答案时出现错误：{error_msg}"

    def extract_structured_output(self, answer: str) -> Optional[dict[str, Any]]:
        """
        从 LLM 答案中提取结构化输出（如果可能）。

        参数：
            answer: LLM 生成的答案。

        返回：
            符合 OUTPUT_SCHEMA 的字典，如果无法提取则返回 None。
        """
        # 简单尝试提取结构化信息
        # 这里可以根据实际需求实现更复杂的解析逻辑
        structured = {
            "definition": "",
            "severity": "",
            "solution": ""
        }

        # 简单关键词匹配（实际应用中可能需要更复杂的解析）
        lines = answer.split('\n')
        for line in lines:
            line_lower = line.lower()
            if "定义" in line or "definition" in line_lower:
                structured["definition"] = line.split("：", 1)[-1].split(":", 1)[-1].strip()
            elif "严重程度" in line or "severity" in line_lower:
                structured["severity"] = line.split("：", 1)[-1].split(":", 1)[-1].strip()
            elif "解决方案" in line or "solution" in line_lower:
                structured["solution"] = line.split("：", 1)[-1].split(":", 1)[-1].strip()

        # 如果所有字段都为空，返回 None
        if not any(structured.values()):
            return None

        return structured

    def ask(self, query: str) -> QAAnswer:
        """
        执行问答流程。

        参数：
            query: 用户查询。

        返回：
            QAAnswer 对象。
        """
        print(f"\n处理查询：「{query}」")

        # 1. 检索相关上下文
        contexts = self.retriever.retrieve(query, self.top_k)
        if not contexts:
            return QAAnswer(
                answer="根据提供的资料，没有找到相关信息。",
                citations=[],
                structured_output=None,
                raw_response=None,
            )

        if DEBUG:
            print(f"检索到 {len(contexts)} 个相关上下文")

        # 2. 构建 prompt
        system_instruction, prompt = self.build_prompt(query, contexts)
        if DEBUG:
            print(f"Prompt 长度：{len(prompt)} 字符")

        # 3. 调用 LLM
        raw_answer = self.call_llm(prompt, system_instruction)

        # 4. 提取结构化输出
        structured_output = self.extract_structured_output(raw_answer)

        # 5. 返回结果
        return QAAnswer(
            answer=raw_answer,
            citations=contexts,
            structured_output=structured_output,
            raw_response=raw_answer if DEBUG else None,
        )

    def print_answer(self, answer: QAAnswer) -> None:
        """
        格式化打印问答结果。

        参数：
            answer: QAAnswer 对象。
        """
        print("\n" + "=" * 80)
        print("答案：")
        print("=" * 80)
        print(answer.answer)
        print()

        if answer.structured_output:
            print("结构化输出：")
            for key, value in answer.structured_output.items():
                if value:
                    print(f"  • {key}: {value}")
            print()

        if answer.citations:
            print(f"引用来源 ({len(answer.citations)} 个)：")
            for i, citation in enumerate(answer.citations, 1):
                print(f"  [{i}] {citation.content[:100]}... (分数: {citation.score:.4f})")
                print(f"      来源：{citation.source}，第 {citation.page} 页")
                print()


def main() -> None:
    """
    问答系统命令行入口。
    """
    import sys

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("请输入问题: ").strip()

    if not query:
        print("问题不能为空")
        return

    qa_system = QASystem()
    answer = qa_system.ask(query)
    qa_system.print_answer(answer)


if __name__ == "__main__":
    main()