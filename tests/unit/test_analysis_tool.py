from __future__ import annotations

import json
import time
from types import SimpleNamespace

from inspection_agent.agent.state import InspectionState
from inspection_agent.schemas.common import ToolErrorEnvelope
from inspection_agent.schemas.vision import VisionResult
from inspection_agent.schemas.analysis import AnalysisRequest, AnalysisResult, RiskLevel
from inspection_agent.tools.analysis_tool import (
    NO_TRACEABLE_STANDARD,
    RAG_NO_RESULTS,
    RAG_TIMEOUT,
    AnalysisToolAdapter,
    validate_analysis_reuse,
)
from inspection_agent.tools.rag_adapter import RagAdapter, RagChunk, RagTimeoutError


def _draft(*, references=("chunk-1",), risk="medium") -> str:
    return json.dumps(
        {
            "summary": "检测到一处需要关注的病害。",
            "risk_level": risk,
            "reasoning_summary": "视觉结果显示病害存在，风险判断参考了检索资料。",
            "maintenance_advice": ["安排专业人员现场检查。"],
            "reinspection_advice": ["记录后续变化。"],
            "assumptions": [],
            "warnings": [],
            "used_reference_chunk_ids": list(references),
        },
        ensure_ascii=False,
    )


class FakeLLM:
    def __init__(self, outputs) -> None:
        self.outputs = list(outputs)
        self.calls: list[list[dict[str, str]]] = []

    def complete_json(self, messages):
        self.calls.append([dict(message) for message in messages])
        output = self.outputs[len(self.calls) - 1]
        if isinstance(output, Exception):
            raise output
        return output


class FakeRag:
    def __init__(self, chunks=(), exception=None) -> None:
        self.chunks = tuple(chunks)
        self.exception = exception
        self.queries: list[str] = []

    def retrieve(self, query):
        self.queries.append(query)
        if self.exception:
            raise self.exception
        return self.chunks


def _request(vision_result: VisionResult, target_ids=()) -> AnalysisRequest:
    return AnalysisRequest(
        vision_result=vision_result,
        user_question="请解释病害风险并给出维修和复检建议。",
        target_defect_ids=target_ids,
    )


def _chunks() -> tuple[RagChunk, ...]:
    return (
        RagChunk(
            chunk_id="chunk-1",
            source="standard.pdf",
            page=8,
            title="隧道病害检测标准",
            content="裂缝应结合现场测量结果进行分级。",
        ),
        RagChunk(
            chunk_id="chunk-2",
            source="maintenance.pdf",
            page=12,
            title="养护指南",
            content="维修后应安排复检并记录变化。",
        ),
    )


def test_valid_vision_result_produces_traceable_analysis(vision_result) -> None:
    before = vision_result.model_dump_json()
    llm = FakeLLM([_draft()])
    rag = FakeRag(_chunks())

    result = AnalysisToolAdapter(llm, rag)(_request(vision_result))

    assert isinstance(result, AnalysisResult)
    assert result.source_vision_cache_key == vision_result.cache_key
    assert result.target_defect_ids == tuple(
        defect.defect_id for defect in vision_result.defects
    )
    assert result.user_question == "请解释病害风险并给出维修和复检建议。"
    assert result.risk_level == RiskLevel.MEDIUM
    assert result.references == (_chunks()[0].to_source_reference(),)
    assert rag.queries and "Crack" in rag.queries[0]
    llm_payload = json.loads(llm.calls[0][1]["content"])
    assert "confidence" not in llm_payload["selected_defects"][0]
    assert "sam_predicted_iou" not in llm_payload["selected_defects"][0]
    assert AnalysisResult.model_validate_json(result.model_dump_json()) == result
    assert vision_result.model_dump_json() == before


def test_selected_reference_must_correspond_to_retrieval_result(vision_result) -> None:
    result = AnalysisToolAdapter(
        FakeLLM([_draft(references=("chunk-2",))]),
        FakeRag(_chunks()),
    )(_request(vision_result))

    assert isinstance(result, AnalysisResult)
    assert len(result.references) == 1
    assert result.references[0].chunk_id == "chunk-2"
    assert result.references[0].source == "maintenance.pdf"
    assert result.references[0].page == 12


def test_no_rag_results_degrades_to_unknown_with_warning(vision_result) -> None:
    result = AnalysisToolAdapter(
        FakeLLM([_draft(references=(), risk="high")]),
        FakeRag(),
    )(_request(vision_result))

    assert isinstance(result, AnalysisResult)
    assert result.risk_level == RiskLevel.UNKNOWN
    assert result.references == ()
    assert RAG_NO_RESULTS in result.warnings
    assert NO_TRACEABLE_STANDARD in result.warnings
    assert any("专业人员" in advice for advice in result.reinspection_advice)


def test_rag_timeout_degrades_without_failing_analysis(vision_result) -> None:
    result = AnalysisToolAdapter(
        FakeLLM([_draft(references=())]),
        FakeRag(exception=RagTimeoutError("timeout")),
    )(_request(vision_result))

    assert isinstance(result, AnalysisResult)
    assert RAG_TIMEOUT in result.warnings
    assert result.risk_level == RiskLevel.UNKNOWN


def test_missing_vision_result_returns_clear_error() -> None:
    llm = FakeLLM([_draft(references=())])

    result = AnalysisToolAdapter(llm)({"user_question": "分析风险"})

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "INVALID_ANALYSIS_REQUEST"
    assert llm.calls == []


def test_invalid_llm_output_is_repaired_once(vision_result) -> None:
    llm = FakeLLM(["not-json", _draft()])

    result = AnalysisToolAdapter(llm, FakeRag(_chunks()))(_request(vision_result))

    assert isinstance(result, AnalysisResult)
    assert len(llm.calls) == 2
    assert "校验错误" in llm.calls[1][-1]["content"]


def test_invalid_llm_output_never_enters_state(vision_result) -> None:
    llm = FakeLLM(["not-json", json.dumps({"summary": "still invalid"})])
    state = InspectionState(session_id="session-1")
    state.set_vision_result(vision_result, "/internal/image.jpg")

    result = AnalysisToolAdapter(llm, FakeRag(_chunks()))(_request(vision_result))

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "ANALYSIS_OUTPUT_INVALID"
    assert len(llm.calls) == 2
    assert state.analysis_results_by_id == {}


def test_unknown_llm_reference_is_rejected(vision_result) -> None:
    llm = FakeLLM([_draft(references=("invented",)), _draft(references=("invented",))])

    result = AnalysisToolAdapter(llm, FakeRag(_chunks()))(_request(vision_result))

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "ANALYSIS_OUTPUT_INVALID"


def test_reuse_rejects_vision_version_and_target_mismatch(vision_result) -> None:
    request = _request(vision_result)
    analysis = AnalysisToolAdapter(FakeLLM([_draft()]), FakeRag(_chunks()))(request)
    assert isinstance(analysis, AnalysisResult)

    other_metadata = vision_result.metadata.model_copy(
        update={"pipeline_fingerprint": "another-pipeline"}
    )
    other_vision = vision_result.model_copy(update={"metadata": other_metadata})
    version_mismatch = validate_analysis_reuse(analysis, _request(other_vision))
    target_mismatch = validate_analysis_reuse(
        analysis,
        _request(vision_result, target_ids=(vision_result.defects[0].defect_id,)),
    )

    assert isinstance(version_mismatch, ToolErrorEnvelope)
    assert version_mismatch.error.code == "ANALYSIS_REUSE_MISMATCH"
    # The only detected defect is equivalent to the default all-defects target.
    assert target_mismatch == analysis


def test_reuse_rejects_different_explicit_target_set(vision_result) -> None:
    request = _request(vision_result)
    analysis = AnalysisToolAdapter(FakeLLM([_draft()]), FakeRag(_chunks()))(request)
    assert isinstance(analysis, AnalysisResult)
    altered = analysis.model_copy(update={"target_defect_ids": ()})

    result = validate_analysis_reuse(altered, request)

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "ANALYSIS_REUSE_MISMATCH"


def test_rag_adapter_initializes_lazily_and_converts_chunks() -> None:
    factory_calls = []

    class Retriever:
        def retrieve(self, query, top_k):
            assert query == "裂缝风险"
            assert top_k == 3
            return [
                SimpleNamespace(
                    chunk_id="chunk-1",
                    source="standard.pdf",
                    page=8,
                    content="x" * 20,
                    metadata={"file_name": "标准"},
                )
            ]

    adapter = RagAdapter(
        retriever_factory=lambda: factory_calls.append(True) or Retriever(),
        top_k=3,
        max_content_chars=10,
    )
    assert factory_calls == []

    chunks = adapter.retrieve("裂缝风险")

    assert factory_calls == [True]
    assert chunks[0].content == "x" * 10
    assert chunks[0].title == "标准"


def test_rag_adapter_enforces_timeout() -> None:
    class SlowRetriever:
        def retrieve(self, query, top_k):
            time.sleep(0.05)
            return []

    adapter = RagAdapter(
        retriever_factory=SlowRetriever,
        timeout_seconds=0.001,
    )

    try:
        adapter.retrieve("query")
    except RagTimeoutError:
        pass
    else:
        raise AssertionError("Expected RagTimeoutError")
