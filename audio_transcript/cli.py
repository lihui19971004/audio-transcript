"""Top-level command dispatch: serve / doctor / models."""

from __future__ import annotations

import sys


def main(argv=None) -> int:
    # Never crash on non-UTF-8 consoles (e.g. legacy Windows cp936/cp1252):
    # write UTF-8 and replace anything the console cannot render.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "doctor":
        from .doctor import run

        return run(args[1:])
    if args and args[0] == "models":
        from .models import cli as models_cli

        return models_cli(args[1:])
    from .workbench import main as serve

    serve()
    return 0
