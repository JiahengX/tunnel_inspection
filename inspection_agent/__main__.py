"""Allow ``python -m inspection_agent`` to launch the interactive CLI."""

from inspection_agent.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
