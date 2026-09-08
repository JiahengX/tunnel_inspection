import sys
from importlib import metadata


def test_supported_python_and_pinned_phase0_dependencies() -> None:
    assert sys.version_info[:2] >= (3, 11)
    assert metadata.version("pydantic") == "2.13.5"
    assert metadata.version("mcp") == "2.2.0"
    assert metadata.version("openai") == "3.8.0"
    assert metadata.version("PyYAML") == "6.0.3"
