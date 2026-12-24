"""Image formats a message can be hidden in.

A carrier numbers the spots in an image that can each hold one hidden bit (0..slot_count-1).
It reads the lowest bit of chosen spots, changes chosen spots so their lowest bits match given
bits, and saves the result. Which spots get used, and in what order, is decided elsewhere
(``stego.core``), so every carrier works the same way from the outside.
"""

from __future__ import annotations

from os import PathLike
from typing import Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError

from stego.carriers.jpeg import JpegCarrier
from stego.carriers.png import PngCarrier
from stego.errors import UnsupportedImageError


class Carrier(Protocol):
    kind: str  # shown to the user, e.g. "PNG"
    extensions: tuple[str, ...]  # file extensions a result may be saved with, preferred first
    safe_rate: float  # recommended largest share of spots to use
    warnings: list[str]  # things the user should know about this image before using it

    @property
    def slot_count(self) -> int: ...

    def read_bits(self, spots: np.ndarray) -> np.ndarray: ...

    def write_bits(self, spots: np.ndarray, bits: np.ndarray, rng: np.random.Generator) -> int:
        """Make the lowest bit at each spot equal the matching bit; return how many values changed."""
        ...

    def save(self, path: str | PathLike) -> None: ...


def open_carrier(path: str | PathLike) -> Carrier:
    try:
        image = Image.open(path)
    except UnidentifiedImageError:
        raise UnsupportedImageError(f"{path} isn't an image this tool can read.") from None
    with image:
        if image.format == "PNG":
            return PngCarrier(image)
        if image.format == "JPEG":
            return JpegCarrier(path, image)
        raise UnsupportedImageError(f"{image.format} images aren't supported. Use a JPEG or PNG.")
