from types import UnionType
from typing import get_args, get_type_hints

import pytest

from inspection_agent.schemas.analysis import AnalysisRequest, AnalysisResult
from inspection_agent.schemas.common import ToolErrorEnvelope
from inspection_agent.schemas.report import ReportRequest, ReportResult
from inspection_agent.schemas.vision import VisionRequest, VisionResult
from inspection_agent.tools import AnalysisTool, ReportTool, VisionTool


@pytest.mark.parametrize(
    "contract,request_type,result_type",
    [
        (VisionTool, VisionRequest, VisionResult),
        (AnalysisTool, AnalysisRequest, AnalysisResult),
        (ReportTool, ReportRequest, ReportResult),
    ],
)
def test_callable_tool_contract_signature(contract, request_type, result_type) -> None:
    hints = get_type_hints(contract.__call__)

    assert hints["request"] is request_type
    assert isinstance(hints["return"], UnionType)
    assert set(get_args(hints["return"])) == {result_type, ToolErrorEnvelope}
    assert contract.__call__.__doc__
