"""Command-line interface: ``stego capacity | embed | extract | keygen | pubkey | check``."""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

from stego import core, detect, keys, notes, shrinking
from stego.carriers import open_carrier
from stego.errors import StegoError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stego",
        description="Encrypt a message and hide it inside an image.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capacity", help="Show how much text an image can safely hide.")
    cap.add_argument("image", help="Image to check.")
    cap.add_argument("--fit", metavar="PIXELS", type=_fit, help="Check it as shrunk by --fit (see embed).")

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
    emb.add_argument(
        "--to",
        metavar="PUBLIC_KEY",
        help="Hide the message for this public key (pub1..., or a file that contains it) "
        "instead of with a passphrase. Only the key's owner can read it.",
    )
    emb.add_argument(
        "--sturdy",
        action="store_true",
        help="Hide it so that it survives the image being re-saved at JPEG quality 70 or more, as "
        "many apps do (but not resizing or cropping). Holds less, changes the image more, and is "
        "easier for detection software to notice. Reading needs no option.",
    )
    emb.add_argument(
        "--survives-shrinking",
        metavar="PIXELS",
        type=int,
        choices=shrinking.SIZES,
        help="Sturdy mode that also survives the image being shrunk to as small as this many pixels "
        f"on its longer side ({', '.join(map(str, shrinking.SIZES))}), as most apps shrink large "
        "photos, as well as re-saved. Implies --sturdy. Holds less again; photos with fine texture "
        "need a stronger change and hold less still. Not cropping. Reading needs no option.",
    )
    emb.add_argument(
        "--fit",
        metavar="PIXELS",
        type=_fit,
        help="With --sturdy: first shrink the image so its longer side is at most this many pixels, "
        "for apps that shrink larger photos (which erases the message). The result is then that "
        "size, and keeps the color profile but none of the camera's other details, such as the "
        "date and place it was taken.",
    )
    emb.add_argument(
        "--no-check",
        action="store_true",
        help="Don't run the detection tests (see check) on the original and the result before "
        "saving. The check adds a second or two, a few seconds for a large PNG.",
    )
    emb.add_argument("--force", action="store_true", help="Replace the output file if it exists.")

    ext = sub.add_parser("extract", help="Recover and decrypt a hidden message.")
    ext.add_argument("image", help="Image that holds the message.")
    ext.add_argument("-o", "--output", help="Write the message to this file instead of printing it.")
    ext.add_argument(
        "--key",
        metavar="KEY_FILE",
        help="Read a message hidden for your public key, with this private key file.",
    )
    ext.add_argument("--force", action="store_true", help="Replace the output file if it exists.")

    gen = sub.add_parser(
        "keygen", help="Make a key pair, so others can hide messages for you without a shared passphrase."
    )
    gen.add_argument("-o", "--output", required=True, help="Where to save the private key.")
    gen.add_argument("--force", action="store_true", help="Replace the file if it exists.")

    pub = sub.add_parser("pubkey", help="Show the public key of a private key file.")
    pub.add_argument("key", help="Private key file.")

    chk = sub.add_parser(
        "check",
        help="Run well-known tests for hidden data on images. They can't prove that nothing is "
        "hidden, and need no passphrase.",
    )
    chk.add_argument("images", nargs="+", metavar="image", help="Images to check.")

    return parser


def _fit(text: str) -> int:
    try:
        return notes.parse_fit(text)
    except StegoError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _ask_passphrase(*, confirm: bool, prompt: str = "Passphrase: ") -> str:
    passphrase = getpass.getpass(prompt)
    notes.check_passphrase(passphrase)
    if confirm:
        notes.check_passphrase(passphrase, getpass.getpass("Repeat passphrase: "))
        if len(passphrase) < notes.SHORT_PASSPHRASE:
            print(f"Note: {notes.SHORT_PASSPHRASE_NOTE}")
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


class _ProgressLine:
    """How far along slow work is, as "Hiding the message… 45%" on one line that keeps being
    rewritten. Only on a terminal: piped or saved output gets none of it."""

    def __init__(self, label: str = "Hiding the message…"):
        self._stream = sys.stderr
        self._label = label
        self._shown: int | None = None
        self._active = self._stream.isatty()

    def __call__(self, share: float) -> None:
        percent = int(100 * share)
        if not self._active or (self._shown is not None and percent <= self._shown):
            return  # a step that starts over (rare) doesn't move the line back
        self._shown = percent
        self._stream.write(f"\r{self._label} {percent}%")
        self._stream.flush()

    def clear(self) -> None:
        if self._shown is not None:
            self._stream.write("\r" + " " * (len(self._label) + 5) + "\r")
            self._stream.flush()


def _print_warnings(carrier) -> None:
    for warning in carrier.warnings:
        print(f"Note: {warning}")


def _capacity(args: argparse.Namespace) -> int:
    carrier = open_carrier(args.image, fit=args.fit)
    if summary := notes.shrink_summary(carrier):
        print(f"{summary} As shrunk:")
    print(f"{args.image}: {carrier.kind} image with {carrier.usable_count:,} usable values.")
    print(
        f"It can safely hide a message of up to {core.safe_capacity(carrier):,} bytes "
        f"({core.safe_capacity(carrier, for_key=True):,} when hiding it for a public key)."
    )
    problem = core.sturdy_problem(carrier)
    if problem:
        print(f"Sturdy mode (--sturdy) can't be used: {problem}")
    else:
        print(
            f"In sturdy mode (--sturdy), which survives re-saving, up to "
            f"{core.safe_capacity(carrier, sturdy=True):,} bytes "
            f"({core.safe_capacity(carrier, for_key=True, sturdy=True):,} for a public key)."
        )
    for size in reversed(shrinking.SIZES):
        if problem := core.sturdy_problem(carrier, size):
            option = f"--survives-shrinking {size}"
            print(f"Surviving shrinking to {size:,} pixels ({option}) can't be used: {problem}")
        else:
            print(
                f"Surviving shrinking to {size:,} pixels too (--survives-shrinking {size}), up to "
                f"{core.safe_capacity(carrier, survives=size):,} bytes "
                f"({core.safe_capacity(carrier, for_key=True, survives=size):,} for a public key)."
            )
    print(notes.SHRINKING_LIMIT_NOTE)
    print(notes.COMPRESSION_NOTE)
    _print_warnings(carrier)
    return 0


def _embed(args: argparse.Namespace) -> int:
    output = Path(args.output)
    survives = args.survives_shrinking
    sturdy = args.sturdy or survives is not None
    if args.fit is not None and not sturdy:
        raise StegoError(
            "--fit is for sturdy mode (add --sturdy): a message hidden the normal way doesn't survive "
            "an app re-saving the image anyway, whatever its size."
        )
    carrier = open_carrier(args.cover, fit=args.fit)
    notes.check_result_type(carrier, output)
    _check_output(output, args.force)
    recipient = keys.read_public(args.to) if args.to else None
    message = _read_message(args)
    if not message:
        raise StegoError("The message is empty.")
    # Before asking for the passphrase, and the warnings too, so there's a chance to pick another image.
    core.check_fits(carrier, message, for_key=recipient is not None, sturdy=sturdy, survives=survives)
    if summary := notes.shrink_summary(carrier):
        print(summary)
    _print_warnings(carrier)

    passphrase = _ask_passphrase(confirm=True) if recipient is None else None

    def hide(report):
        if recipient is not None:
            return core.hide_for(
                carrier, message, recipient, sturdy=sturdy, survives=survives, progress=report
            )
        return core.hide(carrier, message, passphrase, sturdy=sturdy, survives=survives, progress=report)

    progress = _ProgressLine()
    try:
        if args.no_check:
            result, changes = hide(progress), None
        else:
            result, changes = detect.checked(carrier, hide, progress)
        carrier.save(output)
    finally:
        progress.clear()
    print(notes.hiding_summary(len(message), output, result, carrier))
    if changes is not None:
        print(notes.result_check(changes))
    print(notes.after_hiding(result))
    return 0


def _extract(args: argparse.Namespace) -> int:
    output = Path(args.output) if args.output else None
    if output:
        _check_output(output, args.force)
    carrier = open_carrier(args.image)
    if args.key:
        keys.public_of(args.key)  # a damaged or wrong file is reported before the prompt
        private_key = keys.load(args.key, _ask_passphrase(confirm=False, prompt="Key file passphrase: "))
        message = core.reveal_with(carrier, private_key)
    else:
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


def _keygen(args: argparse.Namespace) -> int:
    output = Path(args.output)
    _check_output(output, args.force)
    passphrase = _ask_passphrase(confirm=True, prompt="Passphrase for the new key file: ")
    public = keys.create(output, passphrase)
    print(
        f"Saved your private key to {output}. Keep it, and its passphrase, secret: without both, "
        "messages hidden for you can't be read."
    )
    print("Your public key. Give it to anyone who should be able to hide messages for you:")
    print(public)
    return 0


def _pubkey(args: argparse.Namespace) -> int:
    print(keys.public_of(args.key))
    return 0


def _check(args: argparse.Namespace) -> int:
    failed = reported = False
    for image in args.images:
        progress = _ProgressLine(f"Checking {image}…")
        try:
            carrier = open_carrier(image)
            findings = detect.check(carrier, progress)
            file_notes = detect.file_notes(carrier)
        except (StegoError, OSError) as error:  # report it, and go on with the other images
            progress.clear()
            print(f"stego: {notes.describe(error)}", file=sys.stderr)
            failed = True
            continue
        progress.clear()
        if reported:
            print()
        reported = True
        print(f"{image}: {carrier.kind} image")
        for finding in findings:
            print(f"  {notes.finding_line(finding)}")
        print(f"  {notes.check_summary(findings)}")
        if file_notes:
            print(f"  {notes.FILE_NOTES}")
            for note in file_notes:
                print(f"    {note}")
    if reported:
        print()
        print(notes.CHECK_NOTE)
    return 1 if failed else 0


_COMMANDS = {
    "capacity": _capacity,
    "embed": _embed,
    "extract": _extract,
    "keygen": _keygen,
    "pubkey": _pubkey,
    "check": _check,
}


def _utf8_when_redirected() -> None:
    """Write UTF-8 to a file or pipe. A terminal shows every character as it is, but Windows
    otherwise writes its old code page, which can't hold most of them (arrows, emoji, most
    scripts): printing such a message, or a file name with them, would fail."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except (AttributeError, ValueError, OSError):  # replaced by something else, or closed
            pass


def main(argv: list[str] | None = None) -> int:
    _utf8_when_redirected()
    args = build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except (StegoError, OSError) as error:  # OSError: missing file, no permission, ...
        print(f"stego: {notes.describe(error)}", file=sys.stderr)
    except EOFError:  # input closed at a prompt
        print("\nstego: Nothing was entered.", file=sys.stderr)
    except KeyboardInterrupt:  # Ctrl+C
        print("\nstego: Cancelled.", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    sys.exit(main())
