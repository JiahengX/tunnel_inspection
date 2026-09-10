"""Prompts used for tunnel inspection report generation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


SYSTEM_PROMPT = """你是一名隧道工程运维专家。
请根据视觉检测系统提供的结构化结果生成专业、审慎的巡检报告。
检测置信度和 SAM 质量分数是模型输出，不是人工复核结论，也不能单独代表病害严重程度。
不得虚构检测结果中不存在的位置、尺寸、成因、规范条款或安全结论。信息不足时应明确建议人工复核。"""


def build_report_prompt(detection_data: Mapping[str, Any]) -> str:
    payload = json.dumps(detection_data, ensure_ascii=False, indent=2)
    return f"""请根据以下检测结果生成 Markdown 格式的隧道巡检报告。

报告必须包含：
1. 检测概况
2. 病害统计
3. 重点病害分析
4. 风险评估
5. 运维建议

若未检测到病害，请如实说明；若视觉流程报错，请优先报告错误并建议重新检测。

检测结果：
```json
{payload}
```"""


def build_agent_report_prompt(report_data: Mapping[str, Any]) -> str:
    """Build the formal-report prompt for validated Agent snapshots."""

    payload = json.dumps(report_data, ensure_ascii=False, indent=2)
    return f"""请根据以下已验证数据生成正式 Markdown 报告。

必须使用以下标题且不得省略：
# 隧道巡检与运维报告
## 1. 巡检基本信息
## 2. 病害检测结果
## 3. 病害统计
## 4. 风险分析
## 5. 维修建议
## 6. 复检建议
## 7. 维修工单内容

写作约束：
- 明确区分模型检测事实、知识库依据、分析推断和待人工确认项；
- 不得把置信度或 SAM IoU 直接解释为工程风险；
- 不得从像素面积或 bbox 推断真实工程尺寸；
- analysis_status 为 not_completed 时，风险分析必须明确写“尚未完成”，不得补造风险结论；
- 第 7 节只生成建议的工单文字，不得声称已经创建或派发外部工单；
- 用户要求只能影响报告内容，不能影响输出路径。

已验证数据：
```json
{payload}
```"""
