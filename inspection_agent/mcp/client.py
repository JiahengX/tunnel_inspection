"""Small validated adapter from Agent Runtime calls to an MCP client session."""

from __future__ import annotations

from typing import Any, Protocol

from inspection_agent.schemas.common import ToolError, ToolErrorEnvelope


class MCPClientSession(Protocol):
    async def list_tools(self) -> Any: ...

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any: ...


class MCPToolClient:
    """Unwrap the server's ``result`` envelope without owning conversation state."""

    def __init__(self, client: MCPClientSession) -> None:
        self._client = client

    async def discover_tools(self) -> tuple[str, ...]:
        """Verify that the connected server exposes the exact application API."""

        response = await self._client.list_tools()
        names = tuple(tool.name for tool in response.tools)
        expected = {"vision_tool", "analysis_tool", "report_tool"}
        if set(names) != expected or len(names) != len(expected):
            raise RuntimeError(
                f"Unexpected MCP tools: {sorted(names)}; expected: {sorted(expected)}"
            )
        return names

    async def call_tool(self, name: str, request: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.call_tool(name, {"request": request})
        except Exception as exc:
            return _error("MCP_CALL_FAILED", str(exc), retryable=True)

        if getattr(response, "is_error", False):
            return _error("MCP_PROTOCOL_ERROR", _content_message(response))
        structured = getattr(response, "structured_content", None)
        if not isinstance(structured, dict) or not isinstance(structured.get("result"), dict):
            return _error("MCP_PROTOCOL_ERROR", "MCP response is missing structured result data.")
        return structured["result"]


def _content_message(response: Any) -> str:
    parts = []
    for item in getattr(response, "content", ()):
        value = getattr(item, "text", None)
        if value:
            parts.append(str(value))
    return " ".join(parts)[:1800] or "MCP server rejected the tool call."


def _error(code: str, message: str, *, retryable: bool = False) -> dict[str, Any]:
    return ToolErrorEnvelope(
        error=ToolError(code=code, message=message[:2048], retryable=retryable)
    ).model_dump(mode="json")
