"""Minimal non-business MCP server used to verify Phase 0 connectivity."""

from __future__ import annotations

from mcp.server import MCPServer
from pydantic import BaseModel, ConfigDict, Field


class EchoResult(BaseModel):
    """Structured response returned by the Phase 0 echo tool."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=1024)


server = MCPServer(
    "tunnel-inspection-phase0",
    instructions="Phase 0 connectivity probe only; no inspection tools are exposed.",
)


@server.tool()
def echo(message: str) -> EchoResult:
    """Return the supplied non-empty message unchanged."""

    return EchoResult(message=message)


def main() -> None:
    """Serve the probe over the local stdio transport."""

    server.run("stdio")


if __name__ == "__main__":
    main()
