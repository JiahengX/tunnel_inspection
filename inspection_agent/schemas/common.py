"""Small shared value objects used by the Phase 1 tool contracts."""

from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, field_validator


SCHEMA_VERSION = "1.0"
SchemaVersion = Literal["1.0"]
NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class ArtifactReference(BaseModel):
    """Reference to a file below the configured agent artifact root."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: NonEmptyString = Field(max_length=128)
    relative_path: NonEmptyString = Field(max_length=1024)
    media_type: NonEmptyString | None = Field(default=None, max_length=128)
    sha256: Sha256 | None = None

    @field_validator("relative_path")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        if "\\" in value:
            raise ValueError("artifact paths must use POSIX separators")
        path = PurePosixPath(value)
        if path.is_absolute() or PureWindowsPath(value).is_absolute():
            raise ValueError("artifact paths must be relative")
        if any(part in {"", ".", ".."} for part in path.parts):
            raise ValueError("artifact paths cannot contain traversal segments")
        return path.as_posix()


class Location(BaseModel):
    """Optional physical context supplied by the user or host application."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tunnel: NonEmptyString | None = Field(default=None, max_length=256)
    section: NonEmptyString | None = Field(default=None, max_length=256)
    component: NonEmptyString | None = Field(default=None, max_length=256)


class SourceReference(BaseModel):
    """Traceable source used by an analysis result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: NonEmptyString = Field(max_length=1024)
    page: int | None = Field(default=None, ge=1)
    chunk_id: NonEmptyString | None = Field(default=None, max_length=256)
    title: NonEmptyString | None = Field(default=None, max_length=512)


class ToolError(BaseModel):
    """Machine-readable error shared by every future business tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9_]*$")]
    message: NonEmptyString = Field(max_length=2048)
    retryable: bool = False
    details: dict[str, JsonValue] = Field(default_factory=dict)


class ToolErrorEnvelope(BaseModel):
    """Versioned failure envelope returned instead of a successful result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: SchemaVersion = SCHEMA_VERSION
    ok: Literal[False] = False
    error: ToolError
