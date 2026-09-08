from pathlib import Path

import pytest

from inspection_agent.artifact_policy import ArtifactPolicy


def make_policy(tmp_path: Path, *, max_bytes: int = 16) -> ArtifactPolicy:
    return ArtifactPolicy(
        artifact_root=tmp_path / "artifacts",
        allowed_image_roots=(tmp_path / "images",),
        max_image_bytes=max_bytes,
    )


def test_accepts_supported_image_inside_allowed_root(tmp_path: Path) -> None:
    image = tmp_path / "images" / "sample.JPG"
    image.parent.mkdir()
    image.write_bytes(b"image")

    assert make_policy(tmp_path).validate_image_path(image) == image.resolve()


def test_rejects_image_outside_allowed_roots(tmp_path: Path) -> None:
    image = tmp_path / "outside.jpg"
    image.write_bytes(b"image")

    with pytest.raises(ValueError, match="outside"):
        make_policy(tmp_path).validate_image_path(image)


def test_rejects_symlink_that_resolves_outside_allowed_roots(tmp_path: Path) -> None:
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"image")
    images = tmp_path / "images"
    images.mkdir()
    linked = images / "linked.jpg"
    linked.symlink_to(outside)

    with pytest.raises(ValueError, match="outside"):
        make_policy(tmp_path).validate_image_path(linked)


def test_rejects_unsupported_format_and_oversized_file(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    text_file = images / "sample.txt"
    text_file.write_bytes(b"text")
    large_image = images / "large.png"
    large_image.write_bytes(b"x" * 17)

    with pytest.raises(ValueError, match="Unsupported"):
        make_policy(tmp_path).validate_image_path(text_file)
    with pytest.raises(ValueError, match="exceeds"):
        make_policy(tmp_path).validate_image_path(large_image)


def test_artifact_reference_stays_under_artifact_root(tmp_path: Path) -> None:
    policy = make_policy(tmp_path)

    assert policy.resolve_artifact_reference("reports/result.md") == (
        tmp_path / "artifacts" / "reports" / "result.md"
    ).resolve()
    with pytest.raises(ValueError, match="relative"):
        policy.resolve_artifact_reference(tmp_path / "absolute.md")
    with pytest.raises(ValueError, match="escapes"):
        policy.resolve_artifact_reference("../escape.md")
