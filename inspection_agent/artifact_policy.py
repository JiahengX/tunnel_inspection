"""Filesystem boundaries for agent-owned image and output artifacts."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ArtifactPolicy(BaseModel):
    """Minimal Phase 0 policy for local artifact access."""

    model_config = ConfigDict(frozen=True)

    artifact_root: Path
    allowed_image_roots: tuple[Path, ...]
    max_image_bytes: int = Field(default=25 * 1024 * 1024, gt=0)
    supported_image_suffixes: frozenset[str] = frozenset(
        {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    )

    @classmethod
    def repository_default(cls) -> "ArtifactPolicy":
        """Return the repository-local policy used by the first agent version."""

        return cls(
            artifact_root=PROJECT_ROOT / "outputs" / "agent",
            allowed_image_roots=(
                PROJECT_ROOT / "data",
                PROJECT_ROOT / "outputs" / "agent" / "uploads",
            ),
        )

    def validate_image_path(self, image_path: str | Path) -> Path:
        """Resolve and validate a local image without opening or modifying it."""

        resolved = Path(image_path).expanduser().resolve(strict=True)
        if not resolved.is_file():
            raise ValueError(f"Image path is not a file: {resolved}")

        allowed_roots = tuple(root.expanduser().resolve() for root in self.allowed_image_roots)
        if not any(resolved.is_relative_to(root) for root in allowed_roots):
            raise ValueError("Image path is outside the configured allowed roots.")

        if resolved.suffix.lower() not in self.supported_image_suffixes:
            raise ValueError(f"Unsupported image format: {resolved.suffix or '<none>'}")

        size = resolved.stat().st_size
        if size > self.max_image_bytes:
            raise ValueError(f"Image exceeds the {self.max_image_bytes}-byte limit: {size}")
        return resolved

    def resolve_artifact_reference(self, relative_reference: str | Path) -> Path:
        """Resolve an agent artifact reference while preventing path traversal."""

        reference = Path(relative_reference)
        if reference.is_absolute():
            raise ValueError("Artifact references must be relative paths.")

        root = self.artifact_root.expanduser().resolve()
        resolved = (root / reference).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("Artifact reference escapes the configured artifact root.")
        return resolved
