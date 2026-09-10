"""Opt-in smoke test for configured real YOLO/SAM execution."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest


pytestmark = [
    pytest.mark.real_vision,
    pytest.mark.skipif(
        os.getenv("RUN_REAL_VISION_TESTS") != "1",
        reason="set RUN_REAL_VISION_TESTS=1 when weights and a usable device are available",
    ),
]


def test_real_vision_tool_on_fixed_repository_image() -> None:
    from mcp import Client

    from inspection_agent.agent import AgentRuntime, InspectionState
    from inspection_agent.artifact_policy import ArtifactPolicy, PROJECT_ROOT
    from inspection_agent.mcp.server import server
    from inspection_agent.schemas.vision import VisionRequest, VisionResult

    class UnusedGateway:
        async def call_tool(self, name, request):  # type: ignore[no-untyped-def]
            raise AssertionError("registration must not call a tool")

    policy = ArtifactPolicy.repository_default()
    runtime = AgentRuntime(
        state=InspectionState(session_id="phase8-real-vision"),
        tools=UnusedGateway(),
        artifact_policy=policy,
        pipeline_fingerprint="registration-only",
    )
    image = PROJECT_ROOT / "data" / "original_data_9b" / "H8_4.jpg"
    registered = runtime.register_image(image)
    request = VisionRequest(
        image_reference=registered.reference,
        expected_image_sha256=registered.image_hash,
    )

    async def scenario() -> VisionResult:
        async with Client(server) as client:
            response = await client.call_tool(
                "vision_tool", {"request": request.model_dump(mode="json")}
            )
            assert response.is_error is False
            return VisionResult.model_validate(response.structured_content["result"])

    result = asyncio.run(scenario())

    assert result.image_hash == registered.image_hash
    assert result.metadata.pipeline_fingerprint
