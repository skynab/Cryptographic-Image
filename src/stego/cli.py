"""Command-line interface: ``stego capacity | embed | extract``.

The commands are wired up here so the interface is fixed early; each one is
filled in as the matching build step lands (see PLAN.md).
"""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stego",
        description="Encrypt a message and hide it inside an image.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capacity", help="Show how much text an image can safely hide.")
    cap.add_argument("image", help="Image to check.")

    emb = sub.add_parser("embed", help="Encrypt a message and hide it in an image.")
    emb.add_argument("cover", help="Image to hide the message in.")
    emb.add_argument("-o", "--output", required=True, help="Where to write the new image.")
    source = emb.add_mutually_exclusive_group(required=True)
    source.add_argument("-m", "--message", help="Message text.")
    source.add_argument("-f", "--message-file", help="Read the message from this file.")

    ext = sub.add_parser("extract", help="Recover and decrypt a hidden message.")
    ext.add_argument("image", help="Image that holds the message.")
    ext.add_argument("-o", "--output", help="Write the message to this file instead of printing it.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"stego: '{args.command}' is not implemented yet.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
