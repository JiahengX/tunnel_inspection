"""Application-layer coordinator for current-session VisionResult reuse."""

from __future__ import annotations

import hashlib
from pathlib import Path

from inspection_agent.agent.state import InspectionState
from inspection_agent.schemas.common import ToolError, ToolErrorEnvelope
from inspection_agent.schemas.vision import VisionRequest, VisionResult
from inspection_agent.tools.contracts import VisionTool


class VisionResultCacheCoordinator:
    """Centralize cache lookup, Vision Tool execution, and successful writes."""

    def get_or_run(
        self,
        state: InspectionState,
        request: VisionRequest,
        image_path: str | Path,
        pipeline_fingerprint: str,
        vision_tool: VisionTool,
    ) -> VisionResult | ToolErrorEnvelope:
        image_path = Path(image_path)
        try:
            image_hash = _sha256_file(image_path)
        except OSError as exc:
            return _error("IMAGE_READ_FAILED", str(exc))

        if image_hash != request.expected_image_sha256:
            return _error(
                "IMAGE_HASH_MISMATCH",
                "Image content does not match expected_image_sha256.",
            )

        cached = state.get_vision_result(image_hash, pipeline_fingerprint)
        if cached is not None:
            state.activate_vision_result(image_hash, pipeline_fingerprint, image_path)
            return cached

        result = vision_tool(request)
        if isinstance(result, ToolErrorEnvelope):
            return result
        if (
            result.image_hash != image_hash
            or result.metadata.pipeline_fingerprint != pipeline_fingerprint
        ):
            return _error(
                "VISION_RESULT_IDENTITY_MISMATCH",
                "Vision Tool result does not match the requested image and pipeline fingerprint.",
            )

        state.set_vision_result(result, image_path)
        return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _error(code: str, message: str) -> ToolErrorEnvelope:
    return ToolErrorEnvelope(error=ToolError(code=code, message=message))
