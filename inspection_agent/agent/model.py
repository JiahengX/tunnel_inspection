"""Native tool-calling model boundary used by the inspection agent."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from inspection_agent.phase0.check_llm_capabilities import build_client, load_llm_config


class AgentToolCall(BaseModel):
    """One native function call exactly as returned by the model API."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str = Field(min_length=1, max_length=256)
    name: str = Field(min_length=1, max_length=64)
    arguments_json: str = Field(max_length=16_384)


class AgentTurn(BaseModel):
    """Normalized assistant response; text is never parsed as a tool call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str | None = None
    tool_calls: tuple[AgentToolCall, ...] = ()

    def message_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments_json},
                }
                for call in self.tool_calls
            ]
        return payload


class AgentModel(Protocol):
    supports_native_tool_calling: bool

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, object]],
    ) -> AgentTurn: ...


class OpenAICompatibleAgentModel:
    """Use Chat Completions native ``tool_calls`` with an OpenAI-compatible endpoint."""

    supports_native_tool_calling = True

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    @classmethod
    def from_config(cls, config_path: str | Path) -> "OpenAICompatibleAgentModel":
        config = load_llm_config(Path(config_path))
        return cls(
            build_client(config),
            model=str(config["model"]),
            temperature=float(config.get("temperature", 0.2)),
            max_tokens=int(config.get("max_tokens", 2048)),
        )

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, object]],
    ) -> AgentTurn:
        response = await asyncio.to_thread(
            self._client.chat.completions.create,
            model=self._model,
            messages=list(messages),
            tools=list(tools),
            tool_choice="auto",
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        message = response.choices[0].message
        calls = tuple(
            AgentToolCall(
                call_id=call.id,
                name=call.function.name,
                arguments_json=call.function.arguments,
            )
            for call in (message.tool_calls or ())
        )
        return AgentTurn(content=message.content, tool_calls=calls)
