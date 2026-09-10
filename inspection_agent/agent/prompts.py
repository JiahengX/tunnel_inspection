"""System policy and model-facing tool contracts for the inspection agent."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class VisionIntent(BaseModel):
    """The model requests inspection of the current controlled image."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class AnalysisIntent(BaseModel):
    """The model identifies which current defects need engineering analysis."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scope: Literal["all", "current", "selected"]
    target_defect_ids: tuple[str, ...] = Field(default=(), max_length=100)


class ReportIntent(BaseModel):
    """The model requests a formal report from current validated state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_requirements: str | None = Field(default=None, max_length=4096)
    require_risk_analysis: bool = False


SYSTEM_PROMPT = """你是隧道病害巡检 Agent。你通过原生 tool calling 决定下一步，但所有检测事实只能来自当前 STATE_FACTS 或工具结果。

必须遵守：
1. 已有当前图片的 VisionResult 时，不重复调用 vision_tool；能从 STATE_FACTS 回答时不调用工具。
2. 病害解释、风险、规范依据或维修建议使用 analysis_tool。正式 Markdown 文档仅在用户明确要求正式报告时使用 report_tool。
3. 不编造模型结果、不重算结构化指标、不修改 Vision Pipeline 参数，也不猜测本地路径。
4. 无当前附件或当前图片时不得调用 vision_tool；应说明需要图片。
5. 无标定数据时只陈述像素面积、占图比例、像素框和相对位置，不换算实际长度或面积。
6. 工程回答必须区分：检测事实、带引用依据、分析推断、待人工确认。
7. “这个/它/刚才那个”只能使用 current_defect_id；“最大的”只能从 STATE_FACTS 中可比较的 area_px 确定。无法唯一解析时先追问，不调用工具且不擅自选择。
8. analysis_tool 的 scope=current 只用于 current_defect_id；scope=selected 必须给出 STATE_FACTS 中存在的 ID；scope=all 表示分析当前图全部病害。
9. 工具失败后阅读错误对象；不要用猜测参数重试，也不要把失败描述成成功。
10. report_tool 设置 require_risk_analysis=true 时，如果尚无当前分析，先调用 analysis_tool；否则可以生成明确标注风险分析未完成的基础报告。
11. 只能执行 API 返回的原生 tool_calls；不要在文本中输出工具调用 JSON。

每次工具返回后重新依据最新 STATE_FACTS 和工具结果决定下一步。最终回答使用中文，简洁、可核验。
"""

TUNNEL_INSPECTION_SKILL = """Tunnel Inspection Skill：
- 将 STATE_FACTS 视为当前会话唯一可用事实；不得引用其他图片、缓存或路径。
- 先复用、后调用：检测用 vision_tool，风险解释用 analysis_tool，正式文档用 report_tool。
- 面积、比例、计数、框和最大病害直接读取 STATE_FACTS；不得从 bbox 自行计算或把像素换算成物理单位。
- 对工程结论显式标注检测事实、引用依据、分析推断和待人工确认项。
- 任何工具错误都是失败结果；根据错误追问或如实返回，不声称任务已经完成。
"""


TOOL_MODELS = {
    "vision_tool": VisionIntent,
    "analysis_tool": AnalysisIntent,
    "report_tool": ReportIntent,
}


TOOL_DESCRIPTIONS = {
    "vision_tool": "检测当前受控图片，返回确定性的病害、像素量测和图像质量结果。已有缓存时 Runtime 直接复用。",
    "analysis_tool": "对当前 VisionResult 中明确选定的病害进行风险、依据和维修分析。",
    "report_tool": "用当前有效 VisionResult 和同版本 AnalysisResult 生成正式 Markdown 巡检报告。",
}


def agent_tool_specs() -> list[dict[str, object]]:
    """Return the only tool schemas exposed to the LLM."""

    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": TOOL_DESCRIPTIONS[name],
                "parameters": model.model_json_schema(),
            },
        }
        for name, model in TOOL_MODELS.items()
    ]
