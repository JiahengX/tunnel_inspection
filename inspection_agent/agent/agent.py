"""LLM-driven multi-round orchestration for tunnel inspection."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from pydantic import BaseModel, ConfigDict

from inspection_agent.agent.model import AgentModel
from inspection_agent.agent.prompts import SYSTEM_PROMPT, TUNNEL_INSPECTION_SKILL, agent_tool_specs
from inspection_agent.agent.runtime import AgentRuntime, ToolExecution
from inspection_agent.schemas.common import ToolError, ToolErrorEnvelope


LOGGER = logging.getLogger(__name__)


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    tool_executions: tuple[ToolExecution, ...] = ()
    finish_reason: str
    error: ToolError | None = None


class InspectionAgent:
    """Let the model plan while keeping all execution and state changes guarded."""

    def __init__(
        self,
        *,
        model: AgentModel,
        runtime: AgentRuntime,
        max_tool_calls: int = 6,
        total_timeout_seconds: float = 180.0,
    ) -> None:
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be positive.")
        if total_timeout_seconds <= 0:
            raise ValueError("total_timeout_seconds must be positive.")
        self.model = model
        self.runtime = runtime
        self.max_tool_calls = max_tool_calls
        self.total_timeout_seconds = total_timeout_seconds

    async def run(
        self,
        user_prompt: str,
        *,
        image_path: str | None = None,
    ) -> AgentResponse:
        prompt = user_prompt.strip()
        if not prompt or len(prompt) > 4096:
            raise ValueError("user_prompt must contain 1 to 4096 characters.")
        records: list[ToolExecution] = []
        try:
            return await asyncio.wait_for(
                self._run(prompt, image_path=image_path, records=records),
                timeout=self.total_timeout_seconds,
            )
        except TimeoutError:
            return self._terminal(
                prompt,
                records,
                code="AGENT_TIMEOUT",
                message="本轮处理超过总时间限制，已停止后续工具调用。",
                finish_reason="timeout",
                retryable=True,
            )

    async def _run(
        self,
        prompt: str,
        *,
        image_path: str | None,
        records: list[ToolExecution],
    ) -> AgentResponse:
        try:
            self.runtime.begin_turn(image_path)
        except (OSError, ValueError) as exc:
            return self._terminal(
                prompt,
                records,
                code="INVALID_IMAGE_ATTACHMENT",
                message=str(exc),
                finish_reason="invalid_attachment",
            )
        if not getattr(self.model, "supports_native_tool_calling", False):
            return self._terminal(
                prompt,
                records,
                code="NATIVE_TOOL_CALLING_REQUIRED",
                message="当前模型未声明支持原生 Tool Calling，Phase 7 Agent 已拒绝运行。",
                finish_reason="unsupported_model",
            )

        messages = self._initial_messages(prompt)
        tools = agent_tool_specs()
        seen_calls: set[str] = set()
        tool_call_count = 0

        while True:
            try:
                turn = await self.model.complete(messages, tools)
            except Exception as exc:
                return self._terminal(
                    prompt,
                    records,
                    code="LLM_CALL_FAILED",
                    message=f"模型调用失败：{exc}",
                    finish_reason="model_error",
                    retryable=True,
                )

            if not turn.tool_calls:
                answer = (turn.content or "").strip()
                if not answer:
                    return self._terminal(
                        prompt,
                        records,
                        code="EMPTY_MODEL_RESPONSE",
                        message="模型既未返回回答，也未发起原生工具调用。",
                        finish_reason="invalid_model_response",
                    )
                self.runtime.state.append_conversation(prompt, answer)
                return AgentResponse(
                    text=answer,
                    tool_executions=tuple(records),
                    finish_reason="completed",
                )

            messages.append(turn.message_payload())
            limit_reached = False
            for call in turn.tool_calls:
                LOGGER.info(
                    "inspection_tool_call_started session_id=%s call_id=%s tool=%s",
                    self.runtime.state.session_id,
                    call.call_id,
                    call.name,
                )
                tool_call_count += 1
                if tool_call_count > self.max_tool_calls:
                    error = ToolError(
                        code="AGENT_TOOL_LIMIT",
                        message="本轮工具调用次数已达到上限。",
                    )
                    record = ToolExecution(
                        call_id=call.call_id,
                        name=call.name,
                        success=False,
                        error=error,
                    )
                    records.append(record)
                    self._log_tool_completion(record)
                    messages.append(_tool_message(call.call_id, error, self.runtime.state_projection()))
                    limit_reached = True
                    continue

                intent = self.runtime.parse_intent(call.name, call.arguments_json)
                if isinstance(intent, ToolErrorEnvelope):
                    error = intent.error
                    record = ToolExecution(
                        call_id=call.call_id,
                        name=call.name,
                        success=False,
                        error=error,
                    )
                    records.append(record)
                    self._log_tool_completion(record)
                    messages.append(_tool_message(call.call_id, error, self.runtime.state_projection()))
                    continue

                signature = f"{call.name}:{json.dumps(intent.model_dump(mode='json'), sort_keys=True, separators=(',', ':'))}"
                if signature in seen_calls:
                    error = ToolError(
                        code="DUPLICATE_TOOL_CALL",
                        message="相同工具和参数已在本轮调用，Runtime 拒绝重复执行。",
                    )
                    record = ToolExecution(
                        call_id=call.call_id,
                        name=call.name,
                        success=False,
                        error=error,
                    )
                    records.append(record)
                    self._log_tool_completion(record)
                    messages.append(_tool_message(call.call_id, error, self.runtime.state_projection()))
                    continue
                seen_calls.add(signature)

                execution, observation = await self.runtime.execute(
                    call_id=call.call_id,
                    name=call.name,
                    intent=intent,
                    user_prompt=prompt,
                )
                records.append(execution)
                self._log_tool_completion(execution)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.call_id,
                        "content": json.dumps(observation, ensure_ascii=False, separators=(",", ":")),
                    }
                )

            if limit_reached:
                return self._terminal(
                    prompt,
                    records,
                    code="AGENT_TOOL_LIMIT",
                    message="本轮工具调用次数已达到上限，已停止执行。",
                    finish_reason="tool_limit",
                )

    def _initial_messages(self, prompt: str) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n{TUNNEL_INSPECTION_SKILL}"}
        ]
        messages.extend(
            message.model_dump(mode="json")
            for message in self.runtime.state.conversation_context.recent_messages
        )
        messages.extend(
            [
                {
                    "role": "system",
                    "content": "STATE_FACTS="
                    + json.dumps(
                        self.runtime.state_projection(),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                },
                {"role": "user", "content": prompt},
            ]
        )
        return messages

    def _log_tool_completion(self, execution: ToolExecution) -> None:
        LOGGER.info(
            "inspection_tool_call_completed session_id=%s call_id=%s tool=%s success=%s cached=%s duration_ms=%.3f pipeline_timing_ms=%s error_code=%s",
            self.runtime.state.session_id,
            execution.call_id,
            execution.name,
            execution.success,
            execution.cached,
            execution.duration_ms,
            execution.pipeline_timing_ms,
            None if execution.error is None else execution.error.code,
        )

    def _terminal(
        self,
        prompt: str,
        records: list[ToolExecution],
        *,
        code: str,
        message: str,
        finish_reason: str,
        retryable: bool = False,
    ) -> AgentResponse:
        bounded_message = message[:2048]
        error = ToolError(code=code, message=bounded_message, retryable=retryable)
        self.runtime.state.append_conversation(prompt, bounded_message)
        return AgentResponse(
            text=bounded_message,
            tool_executions=tuple(records),
            finish_reason=finish_reason,
            error=error,
        )


def _tool_message(call_id: str, error: ToolError, state_facts: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(
            {"ok": False, "error": error.model_dump(mode="json"), "state_facts": state_facts},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    }
