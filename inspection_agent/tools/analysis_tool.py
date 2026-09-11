"""Evidence-aware structured analysis over an existing VisionResult."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from inspection_agent.phase0.check_llm_capabilities import build_client, load_llm_config
from inspection_agent.schemas.analysis import AnalysisRequest, AnalysisResult, RiskLevel
from inspection_agent.schemas.common import NonEmptyString, ToolError, ToolErrorEnvelope
from inspection_agent.tools.rag_adapter import RagChunk, RagProvider, RagTimeoutError


RAG_NOT_CONFIGURED = "RAG_NOT_CONFIGURED"
RAG_NO_RESULTS = "RAG_NO_RESULTS"
RAG_TIMEOUT = "RAG_TIMEOUT"
RAG_UNAVAILABLE = "RAG_UNAVAILABLE"
NO_TRACEABLE_STANDARD = "NO_TRACEABLE_STANDARD"


class AnalysisLLM(Protocol):
    """Text-only JSON completion boundary used by the Analysis Tool."""

    def complete_json(self, messages: list[dict[str, str]]) -> str: ...


class OpenAICompatibleAnalysisLLM:
    """JSON-mode client for OpenAI-compatible endpoints such as DeepSeek."""

    def __init__(
        self,
        client: OpenAI,
        model: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    @classmethod
    def from_config(cls, config_path: str | Path) -> "OpenAICompatibleAnalysisLLM":
        config = load_llm_config(Path(config_path))
        return cls(
            client=build_client(config),
            model=str(config["model"]),
            temperature=float(config.get("temperature", 0.2)),
            max_tokens=int(config.get("max_tokens", 2048)),
        )

    def complete_json(self, messages: list[dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""


class AnalysisDraft(BaseModel):
    """Only fields the LLM may supply; provenance is application-owned."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: NonEmptyString = Field(max_length=8192)
    risk_level: RiskLevel = RiskLevel.UNKNOWN
    reasoning_summary: NonEmptyString = Field(max_length=8192)
    maintenance_advice: tuple[NonEmptyString, ...] = ()
    reinspection_advice: tuple[NonEmptyString, ...] = ()
    assumptions: tuple[NonEmptyString, ...] = ()
    warnings: tuple[NonEmptyString, ...] = ()
    used_reference_chunk_ids: tuple[NonEmptyString, ...] = ()

    @model_validator(mode="after")
    def validate_reference_ids(self) -> "AnalysisDraft":
        if len(self.used_reference_chunk_ids) != len(set(self.used_reference_chunk_ids)):
            raise ValueError("used_reference_chunk_ids cannot contain duplicates")
        return self


class AnalysisToolAdapter:
    """Generate a locally validated analysis without mutating session state."""

    def __init__(
        self,
        llm: AnalysisLLM,
        rag_provider: RagProvider | None = None,
        *,
        max_validation_repairs: int = 1,
    ) -> None:
        if max_validation_repairs < 0:
            raise ValueError("max_validation_repairs must be non-negative")
        self.llm = llm
        self.rag_provider = rag_provider
        self.max_validation_repairs = max_validation_repairs

    def __call__(self, request: AnalysisRequest | dict[str, Any]) -> AnalysisResult | ToolErrorEnvelope:
        try:
            request = AnalysisRequest.model_validate(request)
        except ValidationError as exc:
            return _error("INVALID_ANALYSIS_REQUEST", str(exc))

        target_defect_ids = request.target_defect_ids or tuple(
            defect.defect_id for defect in request.vision_result.defects
        )
        chunks, rag_warnings = self._retrieve(request, target_defect_ids)
        messages = _build_messages(request, target_defect_ids, chunks)

        draft: AnalysisDraft | None = None
        validation_error = ""
        for attempt in range(self.max_validation_repairs + 1):
            if attempt:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "上一条输出未通过 schema 校验。请只返回修正后的 JSON，不要添加 Markdown。"
                            f"\n校验错误：{validation_error}"
                        ),
                    }
                )
            try:
                raw = self.llm.complete_json(messages)
            except Exception as exc:
                return _error("ANALYSIS_LLM_FAILED", str(exc), retryable=True)
            try:
                candidate = AnalysisDraft.model_validate_json(raw)
                _validate_draft_references(candidate, chunks)
                draft = candidate
                validation_error = ""
                break
            except (ValidationError, ValueError) as exc:
                validation_error = str(exc)
                messages.append({"role": "assistant", "content": raw})

        if draft is None:
            return _error("ANALYSIS_OUTPUT_INVALID", validation_error)

        references_by_id = {chunk.chunk_id: chunk.to_source_reference() for chunk in chunks}
        references = tuple(
            references_by_id[chunk_id] for chunk_id in draft.used_reference_chunk_ids
        )
        warnings = list(dict.fromkeys((*rag_warnings, *draft.warnings)))
        assumptions = list(draft.assumptions)
        reinspection_advice = list(draft.reinspection_advice)
        risk_level = draft.risk_level
        if not chunks:
            risk_level = RiskLevel.UNKNOWN
            warnings = list(dict.fromkeys((*warnings, NO_TRACEABLE_STANDARD)))
            assumptions.append("本次分析未获得可追溯的领域规范依据。")
            reinspection_advice.append("建议由隧道工程专业人员结合现场检测和适用规范复核。")

        return AnalysisResult(
            analysis_id=f"analysis-{uuid4().hex}",
            source_vision_cache_key=request.vision_result.cache_key,
            target_defect_ids=target_defect_ids,
            user_question=request.user_question,
            summary=draft.summary,
            risk_level=risk_level,
            reasoning_summary=draft.reasoning_summary,
            maintenance_advice=draft.maintenance_advice,
            reinspection_advice=tuple(dict.fromkeys(reinspection_advice)),
            references=references,
            assumptions=tuple(dict.fromkeys(assumptions)),
            warnings=tuple(warnings),
            generated_at=datetime.now(timezone.utc),
        )

    def _retrieve(
        self,
        request: AnalysisRequest,
        target_defect_ids: tuple[str, ...],
    ) -> tuple[tuple[RagChunk, ...], tuple[str, ...]]:
        if self.rag_provider is None:
            return (), (RAG_NOT_CONFIGURED,)
        query = _build_rag_query(request, target_defect_ids)
        try:
            chunks = self.rag_provider.retrieve(query)
        except RagTimeoutError:
            return (), (RAG_TIMEOUT,)
        except Exception:
            return (), (RAG_UNAVAILABLE,)
        if not chunks:
            return (), (RAG_NO_RESULTS,)
        return chunks, ()


def validate_analysis_reuse(
    result: AnalysisResult,
    request: AnalysisRequest,
) -> AnalysisResult | ToolErrorEnvelope:
    """Reject reuse across vision versions, target sets, or user questions."""

    expected_targets = request.target_defect_ids or tuple(
        defect.defect_id for defect in request.vision_result.defects
    )
    if (
        result.source_vision_cache_key != request.vision_result.cache_key
        or result.target_defect_ids != expected_targets
        or result.user_question != request.user_question
    ):
        return _error(
            "ANALYSIS_REUSE_MISMATCH",
            "AnalysisResult provenance does not match the requested vision result, targets, and question.",
        )
    return result


def _validate_draft_references(draft: AnalysisDraft, chunks: tuple[RagChunk, ...]) -> None:
    available = {chunk.chunk_id for chunk in chunks}
    unknown = set(draft.used_reference_chunk_ids) - available
    if unknown:
        raise ValueError(f"Unknown reference chunk ids: {sorted(unknown)}")
    if chunks and not draft.used_reference_chunk_ids:
        raise ValueError("At least one retrieved reference must be selected.")
    if not chunks and draft.used_reference_chunk_ids:
        raise ValueError("References cannot be selected when retrieval returned no results.")


def _build_rag_query(request: AnalysisRequest, target_ids: tuple[str, ...]) -> str:
    defects = [
        defect
        for defect in request.vision_result.defects
        if defect.defect_id in set(target_ids)
    ]
    classes = ", ".join(dict.fromkeys(defect.class_name for defect in defects)) or "未检测到病害"
    return f"隧道病害类型：{classes}。用户问题：{request.user_question}"


def _build_messages(
    request: AnalysisRequest,
    target_ids: tuple[str, ...],
    chunks: tuple[RagChunk, ...],
) -> list[dict[str, str]]:
    selected = [
        defect.model_dump(
            mode="json",
            exclude={"confidence", "sam_predicted_iou"},
        )
        for defect in request.vision_result.defects
        if defect.defect_id in set(target_ids)
    ]
    knowledge = [
        {
            "chunk_id": chunk.chunk_id,
            "source": chunk.source,
            "page": chunk.page,
            "content": chunk.content,
        }
        for chunk in chunks
    ]
    payload = {
        "output_schema": AnalysisDraft.model_json_schema(),
        "vision_cache_key": request.vision_result.cache_key,
        "image_statistics": request.vision_result.statistics.model_dump(mode="json"),
        "selected_defects": selected,
        "location": None if request.location is None else request.location.model_dump(mode="json"),
        "user_question": request.user_question,
        "retrieved_knowledge": knowledge,
    }
    system = (
        "你是隧道病害分析助手。只分析输入中已有的视觉事实，不得推测、评价或报告"
        "检测置信度及分割质量分数，不得从 bbox、mask 像素面积推断真实尺寸、成因或结构安全结论。"
        "规范性结论只能引用 retrieved_knowledge，并在 used_reference_chunk_ids 中列出真实 chunk_id。"
        "证据不足时 risk_level 使用 unknown，并建议现场人工复核。只返回符合 AnalysisDraft 的 JSON 对象。"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _error(
    code: str,
    message: str,
    *,
    retryable: bool = False,
) -> ToolErrorEnvelope:
    return ToolErrorEnvelope(
        error=ToolError(
            code=code,
            message=(message or code)[:2048],
            retryable=retryable,
        )
    )
