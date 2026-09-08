"""Discover and invoke the Phase 0 echo tool over a real stdio subprocess."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters


PROJECT_ROOT = Path(__file__).resolve().parents[2]


async def check_stdio_echo(message: str = "phase0-ok") -> dict[str, Any]:
    """Return MCP discovery and echo-call evidence from the stdio transport."""

    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "inspection_agent.phase0.mcp_echo_server"],
        cwd=PROJECT_ROOT,
    )
    async with Client(parameters) as client:
        listed = await client.list_tools()
        tool_names = [tool.name for tool in listed.tools]
        if tool_names != ["echo"]:
            raise RuntimeError(f"Expected only the echo tool, got: {tool_names}")

        result = await client.call_tool("echo", {"message": message})
        if result.is_error:
            raise RuntimeError("The MCP echo tool returned an error result.")
        if result.structured_content != {"message": message}:
            raise RuntimeError(f"Unexpected structured result: {result.structured_content!r}")

        return {
            "transport": "stdio",
            "protocol_version": client.protocol_version,
            "tools": tool_names,
            "echo": result.structured_content,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--message", default="phase0-ok")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(json.dumps(asyncio.run(check_stdio_echo(args.message)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
