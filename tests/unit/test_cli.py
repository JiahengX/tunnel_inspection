from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import pytest

from inspection_agent.agent import AgentResponse, ToolExecution
from inspection_agent.cli import (
    _absolute_path_preserving_symlinks,
    _mcp_environment,
    _write_response,
    parse_args,
    run_session,
)


class FakeAgent:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    async def run(
        self, user_prompt: str, *, image_path: str | None = None
    ) -> AgentResponse:
        self.calls.append((user_prompt, image_path))
        return AgentResponse(
            text=f"完成：{user_prompt}",
            finish_reason="completed",
        )


class FakeRuntime:
    def state_projection(self):
        return {"session_id": "cli-test", "vision": None}


def test_parse_args_supports_one_shot_and_external_mcp_python() -> None:
    args = parse_args(
        [
            "--prompt",
            "检测图片",
            "--image",
            "data/example.jpg",
            "--mcp-python",
            "/opt/vision/bin/python",
            "--json",
        ]
    )

    assert args.prompt == "检测图片"
    assert args.image == Path("data/example.jpg")
    assert args.mcp_python == Path("/opt/vision/bin/python")
    assert args.json is True


def test_mcp_python_absolute_path_preserves_virtualenv_symlink(tmp_path) -> None:
    base_python = tmp_path / "base-python"
    base_python.touch()
    venv_python = tmp_path / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(base_python)

    resolved = _absolute_path_preserving_symlinks(venv_python)

    assert resolved == venv_python.absolute()
    assert resolved != base_python
    assert resolved.is_symlink()


def test_one_shot_session_passes_image_and_can_emit_json(tmp_path) -> None:
    agent = FakeAgent()
    outputs: list[str] = []
    image = tmp_path / "input.jpg"

    exit_code = asyncio.run(
        run_session(
            agent,
            FakeRuntime(),
            initial_prompt="检测",
            initial_image=image,
            json_output=True,
            write_output=outputs.append,
        )
    )

    assert exit_code == 0
    assert agent.calls == [("检测", str(image))]
    assert json.loads(outputs[0])["text"] == "完成：检测"


def test_text_response_prints_tool_and_pipeline_timings() -> None:
    outputs: list[str] = []
    response = AgentResponse(
        text="检测完成",
        finish_reason="completed",
        tool_executions=(
            ToolExecution(
                call_id="vision-1",
                name="vision_tool",
                success=True,
                cached=False,
                duration_ms=25.5,
                pipeline_timing_ms={
                    "yolo_inference_ms": 10.25,
                    "sam_image_encoder_ms": 12.0,
                },
            ),
        ),
    )

    _write_response(response, json_output=False, write_output=outputs.append)

    assert outputs == [
        "Agent: 检测完成",
        "工具耗时：",
        "- vision_tool: 25.500 ms (success=true, cache=miss)",
        "  - yolo_inference_ms: 10.250 ms",
        "  - sam_image_encoder_ms: 12.000 ms",
    ]


def test_text_response_marks_cached_vision_without_old_pipeline_timings() -> None:
    outputs: list[str] = []
    response = AgentResponse(
        text="复用完成",
        finish_reason="completed",
        tool_executions=(
            ToolExecution(
                call_id="vision-2",
                name="vision_tool",
                success=True,
                cached=True,
                duration_ms=0.2,
            ),
        ),
    )

    _write_response(response, json_output=False, write_output=outputs.append)

    assert outputs[-1] == "- vision_tool: 0.200 ms (success=true, cache=hit)"


def test_interactive_session_keeps_one_agent_and_consumes_selected_image(tmp_path) -> None:
    agent = FakeAgent()
    outputs: list[str] = []
    image = tmp_path / "with spaces.jpg"
    inputs = iter(
        [
            f"/image {image}",
            "检测这张图",
            "继续分析",
            "/state",
            "/quit",
        ]
    )

    exit_code = asyncio.run(
        run_session(
            agent,
            FakeRuntime(),
            initial_prompt=None,
            initial_image=None,
            read_input=lambda _: next(inputs),
            write_output=outputs.append,
        )
    )

    assert exit_code == 0
    assert agent.calls == [
        ("检测这张图", str(image)),
        ("继续分析", None),
    ]
    assert any('"session_id": "cli-test"' in output for output in outputs)


def test_mcp_environment_inherits_current_environment(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "key-value")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-be-forwarded")
    args = _mcp_environment(
        cli_args := argparse.Namespace(forward_env=["CUDA_VISIBLE_DEVICES"]),
        {"api_key_env": "DEEPSEEK_API_KEY"},
        tmp_path / "llm.yaml",
        tmp_path / "vision.yaml",
    )

    assert cli_args.forward_env == ["CUDA_VISIBLE_DEVICES"]
    assert args["DEEPSEEK_API_KEY"] == "key-value"
    assert args["CUDA_VISIBLE_DEVICES"] == "0"
    assert args["UNRELATED_SECRET"] == "must-not-be-forwarded"
    assert args["INSPECTION_LLM_CONFIG"] == str(tmp_path / "llm.yaml")
    assert args["INSPECTION_VISION_CONFIG"] == str(tmp_path / "vision.yaml")


def test_mcp_environment_rejects_invalid_variable_name(tmp_path) -> None:
    with pytest.raises(ValueError, match="Invalid environment variable"):
        _mcp_environment(
            argparse.Namespace(forward_env=["BAD-NAME"]),
            {"api_key_env": "DEEPSEEK_API_KEY"},
            tmp_path / "llm.yaml",
            tmp_path / "vision.yaml",
        )
