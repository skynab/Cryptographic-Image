"""Texts and checks shared by the command line and the window, so both say the same thing."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

from stego.carriers import MIN_FIT
from stego.errors import StegoError

AFTER_HIDING = (
    "Share this file exactly as it is, for example as an email attachment or a cloud link. "
    "Apps that re-save images (most social media and messaging apps) will erase the message.\n"
    "Delete the original image, so the two can never be compared."
)
AFTER_HIDING_STURDY = (
    "The message should survive the image being re-saved as a JPEG at quality 70 or more, but not "
    "being resized, cropped or edited. Many apps shrink large photos, which erases it, unless the "
    "image was shrunk first to a size the app keeps. Before relying on an app, send the image to "
    "yourself through it and check that it can still be read.\n"
    "Delete the original image, so the two can never be compared."
)
SHRINKING = (
    "Many apps shrink large photos, which erases a sturdy message. Shrinking the image first, to "
    "a size the app keeps, avoids that. The result is then that size, and keeps the color profile "
    "but none of the camera's other details (such as the date and place it was taken)."
)
FIT_PROBLEM = f"Give the size to shrink to as a whole number of pixels, at least {MIN_FIT}."
STURDY = (
    "Sturdy mode survives the image being re-saved at JPEG quality 70 or more (as many apps do), "
    "but not resizing or cropping. It holds less, changes the image more, and is easier for "
    "detection software to notice."
)
SHORT_PASSPHRASE = 12
SHORT_PASSPHRASE_NOTE = (
    "This passphrase is short. Anyone who gets the image can try to guess it, as often as "
    "they like; several random words make it far stronger."
)
COMPRESSION_NOTE = "Text usually compresses, so somewhat longer text often fits too."


def check_passphrase(passphrase: str, repeated: str | None = None) -> None:
    """Refuse an empty passphrase, and one that doesn't match its repetition."""
    if not passphrase:
        raise StegoError("The passphrase must not be empty.")
    if repeated is not None and repeated != passphrase:
        raise StegoError("The two passphrases don't match.")


def parse_fit(text: str) -> int:
    """The size to shrink to, from what was typed."""
    try:
        fit = int(text.strip().replace(",", ""))
    except ValueError:
        raise StegoError(FIT_PROBLEM) from None
    if fit < MIN_FIT:
        raise StegoError(FIT_PROBLEM)
    return fit


def shrink_summary(carrier, *, ahead: bool = False) -> str | None:
    """What shrinking did to the image (or, ``ahead`` of hiding, will do), if it was shrunk."""
    if carrier.shrunk_from is None:
        return None
    (width, height), (now_height, now_width) = carrier.shrunk_from, carrier.size
    sizes = f"from {width:,} × {height:,} to {now_width:,} × {now_height:,} pixels"
    return f"It will be shrunk {sizes}." if ahead else f"Shrank the image {sizes}."


def check_result_type(carrier, path: str | PathLike) -> None:
    if Path(path).suffix.lower() not in carrier.extensions:
        raise StegoError(
            f"Save the result as a {carrier.extensions[0]} file. "
            "Any other format would destroy the hidden message."
        )


def hiding_summary(message_size: int, output: str | PathLike, result, carrier) -> str:
    if result.sturdy:
        return (
            f"Hid {message_size:,} bytes in {output} in sturdy mode, by changing "
            f"{result.values_changed:,} of its brightness values."
        )
    share = result.values_changed / carrier.spot_count
    return (
        f"Hid {message_size:,} bytes in {output} by changing {result.values_changed:,} "
        f"of its {carrier.spot_count:,} values by one ({share:.4%})."
    )


def describe(error: Exception) -> str:
    """An error's message for the user. File errors name the file and what went wrong."""
    if isinstance(error, OSError) and error.filename and error.strerror:
        return f"{error.filename}: {error.strerror}"
    return str(error)
