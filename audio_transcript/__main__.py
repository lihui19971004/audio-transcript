"""Entry point: ``python -m audio_transcript`` (serve) and subcommands."""

import sys

from .cli import main


if __name__ == "__main__":
    sys.exit(main())
