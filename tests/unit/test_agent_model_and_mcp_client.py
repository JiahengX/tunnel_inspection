from __future__ import annotations

import asyncio
from types import SimpleNamespace

from inspection_agent.agent.model import OpenAICompatibleAgentModel
from inspection_agent.mcp.client import MCPToolClient


class FakeCompletions:
    def __init__(self) -> None:
        self.arguments = None

    def create(self, **arguments):  # type: ignore[no-untyped-def]
        self.arguments = arguments
        message = SimpleNamespace(
            content=None,
            tool_calls=(
                SimpleNamespace(
                    id="native-1",
                    function=SimpleNamespace(name="vision_tool", arguments="{}"),
                ),
            ),
        )
        return SimpleNamespace(choices=(SimpleNamespace(message=message),))


def test_openai_compatible_model_preserves_native_tool_call() -> None:
    completions = FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    model = OpenAICompatibleAgentModel(client, model="test-model")

    turn = asyncio.run(
        model.complete(
            [{"role": "user", "content": "检测"}],
            [{"type": "function", "function": {"name": "vision_tool"}}],
        )
    )

    assert turn.tool_calls[0].name == "vision_tool"
    assert turn.tool_calls[0].arguments_json == "{}"
    assert completions.arguments["tool_choice"] == "auto"


class FakeMCPResponseClient:
    def __init__(self, response) -> None:  # type: ignore[no-untyped-def]
        self.response = response
        self.arguments = None

    async def call_tool(self, name, arguments):  # type: ignore[no-untyped-def]
        self.arguments = (name, arguments)
        return self.response

    async def list_tools(self):
        return SimpleNamespace(
            tools=[
                SimpleNamespace(name="vision_tool"),
                SimpleNamespace(name="analysis_tool"),
                SimpleNamespace(name="report_tool"),
            ]
        )


def test_mcp_tool_client_wraps_request_and_unwraps_structured_result() -> None:
    client = FakeMCPResponseClient(
        SimpleNamespace(is_error=False, structured_content={"result": {"image_id": "one"}})
    )
    gateway = MCPToolClient(client)

    result = asyncio.run(gateway.call_tool("vision_tool", {"value": 1}))

    assert client.arguments == ("vision_tool", {"request": {"value": 1}})
    assert result == {"image_id": "one"}


def test_mcp_tool_client_rejects_unstructured_success() -> None:
    client = FakeMCPResponseClient(SimpleNamespace(is_error=False, structured_content=None))

    result = asyncio.run(MCPToolClient(client).call_tool("vision_tool", {}))

    assert result["ok"] is False
    assert result["error"]["code"] == "MCP_PROTOCOL_ERROR"


def test_mcp_tool_client_discovers_exact_application_tools() -> None:
    client = FakeMCPResponseClient(SimpleNamespace())

    names = asyncio.run(MCPToolClient(client).discover_tools())

    assert set(names) == {"vision_tool", "analysis_tool", "report_tool"}
