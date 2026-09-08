import asyncio

from mcp import Client

from inspection_agent.phase0.check_mcp_stdio import check_stdio_echo
from inspection_agent.phase0.mcp_echo_server import server


def test_echo_tool_is_discoverable_in_memory() -> None:
    async def scenario() -> None:
        async with Client(server) as client:
            tools = await client.list_tools()
            assert [tool.name for tool in tools.tools] == ["echo"]
            result = await client.call_tool("echo", {"message": "hello"})
            assert result.is_error is False
            assert result.structured_content == {"message": "hello"}

    asyncio.run(scenario())


def test_echo_tool_is_discoverable_and_callable_over_stdio() -> None:
    evidence = asyncio.run(check_stdio_echo("stdio-ok"))

    assert evidence["transport"] == "stdio"
    assert evidence["tools"] == ["echo"]
    assert evidence["echo"] == {"message": "stdio-ok"}
