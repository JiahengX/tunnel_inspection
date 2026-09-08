import pytest
from pydantic import ValidationError

from inspection_agent.schemas.common import ArtifactReference, ToolError, ToolErrorEnvelope


def test_artifact_reference_rejects_absolute_and_traversal_paths() -> None:
    for path in ("/tmp/mask.png", "../mask.png", "masks/../../mask.png", r"C:\mask.png"):
        with pytest.raises(ValidationError):
            ArtifactReference(artifact_id="mask-1", relative_path=path)


def test_tool_error_envelope_round_trip() -> None:
    envelope = ToolErrorEnvelope(
        error=ToolError(
            code="INVALID_INPUT",
            message="The request is invalid.",
            retryable=False,
            details={"field": "bbox", "attempt": 1},
        )
    )

    restored = ToolErrorEnvelope.model_validate_json(envelope.model_dump_json())

    assert restored == envelope
    assert restored.schema_version == "1.0"
    assert restored.ok is False


def test_tool_error_details_reject_non_json_values() -> None:
    with pytest.raises(ValidationError):
        ToolError(code="INVALID_VALUE", message="Invalid", details={"value": object()})


def test_contract_rejects_unknown_schema_version() -> None:
    with pytest.raises(ValidationError):
        ToolErrorEnvelope(
            schema_version="2.0",
            error=ToolError(code="INVALID_VERSION", message="Unsupported schema version"),
        )
