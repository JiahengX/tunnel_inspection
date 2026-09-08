"""Stable filenames shared by vision output writers and adapters."""

from __future__ import annotations

import re


def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
