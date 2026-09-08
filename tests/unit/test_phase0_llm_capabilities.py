import json
from types import SimpleNamespace
from typing import Any

import pytest

from inspection_agent.phase0.check_llm_capabilities import run_capability_checks


class FakeMessage:
    def __init__(self, *, content: str | None = None, tool_calls: list[Any] | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, *, exclude_none: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls is not None:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in self.tool_calls
            ]
        return {key: value for key, value in payload.items() if value is not None or not exclude_none}


def tool_response(name: str, arguments: dict[str, Any], call_id: str) -> Any:
    call = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=FakeMessage(tool_calls=[call]))])


def text_response(content: str) -> Any:
    return SimpleNamespace(choices=[SimpleNamespace(message=FakeMessage(content=content))])


class FakeCompletions:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = iter(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return next(self.responses)


def fake_client(responses: list[Any]) -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(responses)))


def test_capability_probe_accepts_all_required_features() -> None:
    client = fake_client(
        [
            tool_response("echo_probe", {"message": "phase0-ok"}, "echo-1"),
            text_response('{"status":"ok","value":2}'),
            tool_response("get_seed", {}, "seed-1"),
            tool_response("double_value", {"value": 2}, "double-1"),
            text_response("The doubled value is 4."),
        ]
    )

    report = run_capability_checks(client, {"model": "fake-model", "api_base": "https://example.test"})

    assert report.native_tool_calling is True
    assert report.json_object_output is True
    assert report.local_pydantic_validation is True
    assert report.server_strict_json_schema is False
    assert report.consecutive_tool_rounds is True
    assert len(client.chat.completions.calls) == 5
    assert client.chat.completions.calls[1]["response_format"] == {"type": "json_object"}


def test_capability_probe_rejects_wrong_tool_call() -> None:
    client = fake_client([tool_response("wrong_tool", {}, "wrong-1")])

    with pytest.raises(RuntimeError, match="echo_probe"):
        run_capability_checks(client, {"model": "fake-model"})
