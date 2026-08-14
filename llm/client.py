"""OpenAI-compatible chat completion client."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

class OpenAICompatibleClient:
    def __init__(self, config: Mapping[str, Any]) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the 'openai' package to generate reports.") from exc

        provider = str(config.get("provider", "openai")).lower()
        if provider != "openai":
            raise ValueError(f"Unsupported LLM provider: {provider}")

        self.model = str(config.get("model", "")).strip()
        if not self.model:
            raise ValueError("LLM model is not configured.")

        api_base = str(config.get("api_base", "")).strip() or None
        api_key_env = str(config.get("api_key_env", "OPENAI_API_KEY"))
        api_key = os.getenv(api_key_env)
        if not api_key:
            if api_base:
                api_key = "not-required"
            else:
                raise EnvironmentError(f"Missing LLM API key environment variable: {api_key_env}")

        self.temperature = float(config.get("temperature", 0.2))
        self.max_tokens = int(config.get("max_tokens", 2048))
        self.client = OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=float(config.get("timeout", 60.0)),
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=(
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        content = response.choices[0].message.content
        if not content or not content.strip():
            raise RuntimeError("LLM returned an empty report.")
        return content.strip()
