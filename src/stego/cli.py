"""Command-line interface: ``stego capacity | embed | extract``."""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

from stego import core
from stego.carriers import open_carrier
from stego.errors import StegoError

_AFTER_EMBEDDING = (
    "Share this file exactly as it is, for example as an email attachment or a cloud link. "
    "Apps that re-save images (most social media and messaging apps) will erase the message.\n"
    "Delete the original image, so the two can never be compared."
)
_SHORT_PASSPHRASE = 12
_SHORT_PASSPHRASE_NOTE = (
    "Note: This passphrase is short. Anyone who gets the image can try to guess it, as often as "
    "they like; several random words make it far stronger."
)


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
    source = emb.add_mutually_exclusive_group()
    source.add_argument(
        "-m",
        "--message",
        help="Message text. Your shell saves the commands you type, so for anything private leave "
        "out -m and -f, and type the message at the prompt instead.",
    )
    source.add_argument("-f", "--message-file", help="Read the message from this file.")
    emb.add_argument("--force", action="store_true", help="Replace the output file if it exists.")

    ext = sub.add_parser("extract", help="Recover and decrypt a hidden message.")
    ext.add_argument("image", help="Image that holds the message.")
    ext.add_argument("-o", "--output", help="Write the message to this file instead of printing it.")
    ext.add_argument("--force", action="store_true", help="Replace the output file if it exists.")

    return parser


def _ask_passphrase(*, confirm: bool) -> str:
    passphrase = getpass.getpass("Passphrase: ")
    if not passphrase:
        raise StegoError("The passphrase must not be empty.")
    if confirm and getpass.getpass("Repeat passphrase: ") != passphrase:
        raise StegoError("The two passphrases don't match.")
    if confirm and len(passphrase) < _SHORT_PASSPHRASE:
        print(_SHORT_PASSPHRASE_NOTE)
    return passphrase


def _read_message(args: argparse.Namespace) -> bytes:
    if args.message is not None:
        return args.message.encode("utf-8")
    if args.message_file is not None:
        return Path(args.message_file).read_bytes()
    if not sys.stdin.isatty():  # piped in
        return sys.stdin.buffer.read()
    end = "Ctrl+Z, then Enter" if os.name == "nt" else "Ctrl+D"
    print(f"Type the message. When you're done, press Enter, then {end}:")
    return sys.stdin.read().removesuffix("\n").encode("utf-8")


def _check_output(path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise StegoError(f"{path} already exists. Choose another name, or add --force to replace it.")


def _print_warnings(carrier) -> None:
    for warning in carrier.warnings:
        print(f"Note: {warning}")


def _capacity(args: argparse.Namespace) -> int:
    carrier = open_carrier(args.image)
    print(f"{args.image}: {carrier.kind} image with {carrier.usable_count:,} usable values.")
    print(f"It can safely hide a message of up to {core.safe_capacity(carrier):,} bytes.")
    print("Text usually compresses, so somewhat longer text often fits too.")
    _print_warnings(carrier)
    return 0


def _embed(args: argparse.Namespace) -> int:
    output = Path(args.output)
    carrier = open_carrier(args.cover)
    if output.suffix.lower() not in carrier.extensions:
        raise StegoError(
            f"Save the result as a {carrier.extensions[0]} file. "
            "Any other format would destroy the hidden message."
        )
    _check_output(output, args.force)
    message = _read_message(args)
    if not message:
        raise StegoError("The message is empty.")
    core.check_fits(carrier, message)  # before asking for the passphrase
    _print_warnings(carrier)  # also before, so there's a chance to pick another image

    result = core.hide(carrier, message, _ask_passphrase(confirm=True))
    carrier.save(output)
    share = result.values_changed / carrier.spot_count
    print(
        f"Hid {len(message):,} bytes in {output} by changing {result.values_changed:,} "
        f"of its {carrier.spot_count:,} values by one ({share:.4%})."
    )
    print(_AFTER_EMBEDDING)
    return 0


def _extract(args: argparse.Namespace) -> int:
    output = Path(args.output) if args.output else None
    if output:
        _check_output(output, args.force)
    carrier = open_carrier(args.image)
    message = core.reveal(carrier, _ask_passphrase(confirm=False))

    if output:
        output.write_bytes(message)
        print(f"Saved the {len(message):,}-byte message to {output}.")
        return 0
    try:
        text = message.decode("utf-8")
    except UnicodeDecodeError:
        raise StegoError("The message isn't plain text. Use -o to save it to a file.") from None
    print(text)
    return 0


_COMMANDS = {"capacity": _capacity, "embed": _embed, "extract": _extract}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except StegoError as error:
        print(f"stego: {error}", file=sys.stderr)
    except OSError as error:  # missing file, no permission, ...
        detail = f"{error.filename}: {error.strerror}" if error.filename and error.strerror else error
        print(f"stego: {detail}", file=sys.stderr)
    except EOFError:  # input closed at a prompt
        print("\nstego: Nothing was entered.", file=sys.stderr)
    except KeyboardInterrupt:  # Ctrl+C
        print("\nstego: Cancelled.", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    sys.exit(main())
