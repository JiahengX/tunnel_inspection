"""Probe an OpenAI-compatible endpoint for the capabilities required by Phase 7."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI
from pydantic import BaseModel, ConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "pipelines" / "report" / "configs" / "report.yaml"


class StructuredProbe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    value: int


class CapabilityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint: str
    model: str
    native_tool_calling: bool
    json_object_output: bool
    local_pydantic_validation: bool
    server_strict_json_schema: bool
    consecutive_tool_rounds: bool


ECHO_TOOL = {
    "type": "function",
    "function": {
        "name": "echo_probe",
        "description": "Return a probe message through the local test harness.",
        "parameters": {
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
            "additionalProperties": False,
        },
    },
}

SEED_TOOL = {
    "type": "function",
    "function": {
        "name": "get_seed",
        "description": "Return the integer seed used by the capability probe.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}

DOUBLE_TOOL = {
    "type": "function",
    "function": {
        "name": "double_value",
        "description": "Double an integer supplied by the capability probe.",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        },
    },
}


def load_llm_config(path: Path) -> dict[str, Any]:
    """Load and minimally validate the existing report LLM configuration."""

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    llm = config.get("llm")
    if not isinstance(llm, dict):
        raise ValueError(f"Missing 'llm' mapping in {path}")
    if str(llm.get("provider", "openai")).lower() != "openai":
        raise ValueError("The Phase 0 probe supports OpenAI-compatible endpoints only.")
    if not str(llm.get("model", "")).strip():
        raise ValueError("LLM model is not configured.")
    return llm


def build_client(config: dict[str, Any]) -> OpenAI:
    """Build a client without logging or persisting credentials."""

    key_name = str(config.get("api_key_env", "OPENAI_API_KEY"))
    api_key = os.getenv(key_name)
    if not api_key:
        raise EnvironmentError(f"Missing LLM API key environment variable: {key_name}")
    api_base = str(config.get("api_base", "")).strip() or None
    return OpenAI(
        api_key=api_key,
        base_url=api_base,
        timeout=float(config.get("timeout", 60.0)),
    )


def _required_tool_choice(name: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name}}


def _extract_tool_call(response: Any, expected_name: str) -> tuple[Any, dict[str, Any]]:
    message = response.choices[0].message
    calls = message.tool_calls or []
    if len(calls) != 1 or calls[0].function.name != expected_name:
        names = [call.function.name for call in calls]
        raise RuntimeError(f"Expected one {expected_name!r} tool call, got {names}")
    arguments = json.loads(calls[0].function.arguments)
    if not isinstance(arguments, dict):
        raise RuntimeError("Tool call arguments must decode to an object.")
    return message, arguments


def _message_payload(message: Any) -> dict[str, Any]:
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    return {
        "role": "assistant",
        "content": getattr(message, "content", None),
        "tool_calls": getattr(message, "tool_calls", None),
    }


def run_capability_checks(client: Any, config: dict[str, Any]) -> CapabilityReport:
    """Run all required online checks, raising on the first unsupported capability."""

    model = str(config["model"])
    create = client.chat.completions.create

    tool_response = create(
        model=model,
        messages=[{"role": "user", "content": "Call echo_probe with message phase0-ok."}],
        tools=[ECHO_TOOL],
        tool_choice=_required_tool_choice("echo_probe"),
        temperature=0,
    )
    _, echo_args = _extract_tool_call(tool_response, "echo_probe")
    if echo_args != {"message": "phase0-ok"}:
        raise RuntimeError(f"Unexpected echo_probe arguments: {echo_args}")

    structured_response = create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Return JSON only. Use exactly this JSON shape: "
                    '{"status":"ok","value":2}. Do not add keys or Markdown.'
                ),
            },
            {"role": "user", "content": "Return the requested JSON object."},
        ],
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=100,
    )
    structured_content = structured_response.choices[0].message.content
    parsed = StructuredProbe.model_validate_json(structured_content or "")
    if parsed != StructuredProbe(status="ok", value=2):
        raise RuntimeError(f"Unexpected structured response: {parsed}")

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "Complete the requested tools in order and do not invent tool results.",
        },
        {"role": "user", "content": "Get a seed, then double it."},
    ]
    seed_response = create(
        model=model,
        messages=messages,
        tools=[SEED_TOOL],
        tool_choice=_required_tool_choice("get_seed"),
        temperature=0,
    )
    seed_message, seed_args = _extract_tool_call(seed_response, "get_seed")
    if seed_args:
        raise RuntimeError(f"get_seed unexpectedly received arguments: {seed_args}")
    seed_call = seed_message.tool_calls[0]
    messages.extend(
        [
            _message_payload(seed_message),
            {"role": "tool", "tool_call_id": seed_call.id, "content": "2"},
        ]
    )

    double_response = create(
        model=model,
        messages=messages,
        tools=[DOUBLE_TOOL],
        tool_choice=_required_tool_choice("double_value"),
        temperature=0,
    )
    double_message, double_args = _extract_tool_call(double_response, "double_value")
    if double_args != {"value": 2}:
        raise RuntimeError(f"Unexpected double_value arguments: {double_args}")
    messages.extend(
        [
            _message_payload(double_message),
            {"role": "tool", "tool_call_id": double_message.tool_calls[0].id, "content": "4"},
        ]
    )
    final_response = create(model=model, messages=messages, temperature=0)
    if not (final_response.choices[0].message.content or "").strip():
        raise RuntimeError("Model did not produce a final answer after consecutive tool rounds.")

    return CapabilityReport(
        endpoint=str(config.get("api_base", "")) or "OpenAI default",
        model=model,
        native_tool_calling=True,
        json_object_output=True,
        local_pydantic_validation=True,
        server_strict_json_schema=False,
        consecutive_tool_rounds=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_llm_config(args.config.resolve())
    report = run_capability_checks(build_client(config), config)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
