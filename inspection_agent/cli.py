"""Interactive command-line entry point for the tunnel inspection agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from mcp import Client, StdioServerParameters

from inspection_agent.agent import (
    AgentResponse,
    AgentRuntime,
    InspectionAgent,
    InspectionState,
    OpenAICompatibleAgentModel,
)
from inspection_agent.artifact_policy import ArtifactPolicy, PROJECT_ROOT
from inspection_agent.mcp import MCPToolClient
from inspection_agent.mcp.server import load_vision_pipeline_fingerprint
from inspection_agent.phase0.check_llm_capabilities import load_llm_config
from inspection_agent.schemas.common import Location


DEFAULT_LLM_CONFIG = PROJECT_ROOT / "pipelines" / "report" / "configs" / "report.yaml"
DEFAULT_VISION_CONFIG = PROJECT_ROOT / "pipelines" / "vision" / "configs" / "pipeline.yaml"
ENV_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class RunnableAgent(Protocol):
    async def run(
        self, user_prompt: str, *, image_path: str | None = None
    ) -> AgentResponse: ...


class StateProjection(Protocol):
    def state_projection(self) -> dict[str, Any]: ...


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one in-memory tunnel inspection session. The CLI uses the configured "
            "DeepSeek/OpenAI-compatible endpoint and launches the MCP server over stdio."
        )
    )
    parser.add_argument("--prompt", help="Run one prompt and exit; omit for interactive mode.")
    parser.add_argument("--image", type=Path, help="Image attached to the first prompt.")
    parser.add_argument("--session-id", default=f"session-{uuid4().hex}")
    parser.add_argument("--tunnel", help="Optional tunnel name.")
    parser.add_argument("--section", help="Optional tunnel section.")
    parser.add_argument("--component", help="Optional inspected component.")
    parser.add_argument("--llm-config", type=Path, default=DEFAULT_LLM_CONFIG)
    parser.add_argument("--vision-config", type=Path, default=DEFAULT_VISION_CONFIG)
    parser.add_argument(
        "--mcp-python",
        type=Path,
        default=Path(sys.executable),
        help="Python interpreter containing the real Vision Pipeline dependencies.",
    )
    parser.add_argument(
        "--allow-image-root",
        type=Path,
        action="append",
        default=[],
        help="Additional directory allowed for /image attachments; repeat as needed.",
    )
    parser.add_argument(
        "--forward-env",
        action="append",
        default=[],
        metavar="NAME",
        help="Forward one named parent environment variable to the MCP subprocess.",
    )
    parser.add_argument("--max-tool-calls", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="WARNING",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the complete AgentResponse as JSON in one-shot mode.",
    )
    return parser.parse_args(argv)


async def run_cli(args: argparse.Namespace) -> int:
    """Build production dependencies, own the MCP lifecycle, and run one session."""

    llm_config_path = args.llm_config.expanduser().resolve(strict=True)
    vision_config_path = args.vision_config.expanduser().resolve(strict=True)
    mcp_python = _absolute_path_preserving_symlinks(args.mcp_python)
    if not mcp_python.is_file():
        raise ValueError(f"MCP Python is not a file: {mcp_python}")

    llm_config = load_llm_config(llm_config_path)
    model = OpenAICompatibleAgentModel.from_config(llm_config_path)
    policy = _build_artifact_policy(args)
    state = InspectionState(
        session_id=args.session_id,
        location=_location_from_args(args),
    )
    parameters = StdioServerParameters(
        command=str(mcp_python),
        args=["-m", "inspection_agent.mcp.server"],
        cwd=PROJECT_ROOT,
        env=_mcp_environment(args, llm_config, llm_config_path, vision_config_path),
    )

    async with Client(parameters) as client:
        gateway = MCPToolClient(client)
        tools = await gateway.discover_tools()
        logging.getLogger(__name__).info("Connected to MCP tools: %s", ", ".join(tools))
        runtime = AgentRuntime(
            state=state,
            tools=gateway,
            artifact_policy=policy,
            pipeline_fingerprint=load_vision_pipeline_fingerprint(vision_config_path),
        )
        agent = InspectionAgent(
            model=model,
            runtime=runtime,
            max_tool_calls=args.max_tool_calls,
            total_timeout_seconds=args.timeout,
        )
        return await run_session(
            agent,
            runtime,
            initial_prompt=args.prompt,
            initial_image=args.image,
            json_output=args.json,
        )


async def run_session(
    agent: RunnableAgent,
    runtime: StateProjection,
    *,
    initial_prompt: str | None,
    initial_image: Path | None,
    json_output: bool = False,
    read_input: Callable[[str], str] = input,
    write_output: Callable[[str], None] = print,
) -> int:
    """Run one-shot or interactive input while preserving the same Agent state."""

    pending_image = None if initial_image is None else str(initial_image.expanduser())
    if initial_prompt is not None:
        response = await agent.run(initial_prompt, image_path=pending_image)
        _write_response(response, json_output=json_output, write_output=write_output)
        return 0 if response.error is None else 1

    write_output("隧道巡检 Agent 已启动。输入 /help 查看命令，/quit 退出。")
    while True:
        try:
            raw = await asyncio.to_thread(read_input, "你: ")
        except (EOFError, KeyboardInterrupt):
            write_output("")
            return 0
        prompt = raw.strip()
        if not prompt:
            continue
        if prompt in {"/quit", "/exit"}:
            return 0
        if prompt == "/help":
            write_output(
                "命令：/image <路径> 选择下一条消息的图片；/state 查看当前结构化状态；"
                "/quit 退出。"
            )
            continue
        if prompt == "/state":
            write_output(json.dumps(runtime.state_projection(), ensure_ascii=False, indent=2))
            continue
        if prompt == "/image" or prompt.startswith("/image "):
            value = prompt[len("/image") :].strip()
            if not value:
                write_output("请提供图片路径，例如：/image data/example.jpg")
                continue
            pending_image = str(Path(value).expanduser())
            write_output(f"已选择图片：{pending_image}（将在下一条问题中提交）")
            continue

        response = await agent.run(prompt, image_path=pending_image)
        pending_image = None
        _write_response(response, json_output=False, write_output=write_output)


def _build_artifact_policy(args: argparse.Namespace) -> ArtifactPolicy:
    default = ArtifactPolicy.repository_default()
    roots = list(default.allowed_image_roots)
    roots.extend(path.expanduser().resolve(strict=True) for path in args.allow_image_root)
    if args.image is not None:
        roots.append(args.image.expanduser().resolve(strict=True).parent)
    unique_roots = tuple(dict.fromkeys(roots))
    return default.model_copy(update={"allowed_image_roots": unique_roots})


def _mcp_environment(
    args: argparse.Namespace,
    llm_config: dict[str, Any],
    llm_config_path: Path,
    vision_config_path: Path,
) -> dict[str, str]:
    environment = dict(os.environ)
    environment.update(
        {
            "INSPECTION_LLM_CONFIG": str(llm_config_path),
            "INSPECTION_VISION_CONFIG": str(vision_config_path),
        }
    )
    api_key_name = str(llm_config.get("api_key_env", "OPENAI_API_KEY"))
    forwarded_names = [api_key_name, *args.forward_env]
    for name in forwarded_names:
        if not ENV_NAME_PATTERN.fullmatch(name):
            raise ValueError(f"Invalid environment variable name: {name!r}")
        value = os.getenv(name)
        if value is not None:
            environment[name] = value
    return environment


def _absolute_path_preserving_symlinks(path: Path) -> Path:
    """Return an absolute path without dereferencing a virtualenv Python symlink."""

    return Path(os.path.abspath(path.expanduser()))


def _location_from_args(args: argparse.Namespace) -> Location | None:
    if not any((args.tunnel, args.section, args.component)):
        return None
    return Location(tunnel=args.tunnel, section=args.section, component=args.component)


def _write_response(
    response: AgentResponse,
    *,
    json_output: bool,
    write_output: Callable[[str], None],
) -> None:
    if json_output:
        write_output(response.model_dump_json(indent=2))
    else:
        write_output(f"Agent: {response.text}")
        if response.tool_executions:
            write_output("工具耗时：")
        for execution in response.tool_executions:
            cache_status = (
                "hit"
                if execution.cached
                else "miss"
                if execution.name == "vision_tool"
                else "n/a"
            )
            write_output(
                f"- {execution.name}: {execution.duration_ms:.3f} ms "
                f"(success={str(execution.success).lower()}, cache={cache_status})"
            )
            for name, duration_ms in execution.pipeline_timing_ms.items():
                write_output(f"  - {name}: {duration_ms:.3f} ms")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        return asyncio.run(run_cli(args))
    except (EnvironmentError, OSError, RuntimeError, ValueError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
