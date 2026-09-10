"""Opt-in compatibility check that sends requests to the configured LLM endpoint."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


pytestmark = [
    pytest.mark.online_llm,
    pytest.mark.skipif(
        os.getenv("RUN_ONLINE_LLM_SMOKE") != "1",
        reason="set RUN_ONLINE_LLM_SMOKE=1 to call the configured endpoint",
    ),
]


def test_configured_endpoint_supports_phase7_capabilities() -> None:
    from inspection_agent.phase0.check_llm_capabilities import (
        build_client,
        load_llm_config,
        run_capability_checks,
    )

    root = Path(__file__).resolve().parents[2]
    config = load_llm_config(root / "pipelines" / "report" / "configs" / "report.yaml")

    report = run_capability_checks(build_client(config), config)

    assert report.native_tool_calling is True
    assert report.consecutive_tool_rounds is True
