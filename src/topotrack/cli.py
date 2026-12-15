"""Command line interface for Topotrack."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from topotrack import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="topotrack",
        description="Metric football tracking from a single fixed camera.",
    )
    parser.add_argument("--version", action="version", version=f"topotrack {__version__}")
    parser.add_subparsers(dest="command", metavar="<command>")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
