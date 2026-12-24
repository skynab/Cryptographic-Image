"""Image formats a message can be hidden in.

A carrier numbers the spots in an image that carry hidden bits (0..slot_count-1). It reads the
lowest bit of chosen spots, changes chosen spots so their lowest bits match given bits, and saves
the result. Which spots get used, in what order and how the bits are coded is decided elsewhere
(``stego.core``), so every carrier works the same way from the outside.

The spots are only the values in busy, textured parts of the image, where changes are hardest to
notice. Each carrier picks them by a rule that embedding can't affect, so the receiver finds
exactly the same spots after the changes. ``usable_count`` is the number of values that could in
principle carry data, busy or not; the safe size limit is based on it.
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
    safe_rate: float  # hidden bits per usable value, at most
    warnings: list[str]  # things the user should know about this image before using it

    @property
    def usable_count(self) -> int: ...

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
    except Image.DecompressionBombError:
        raise UnsupportedImageError(f"{path} is too large to open safely.") from None
    with image:
        if image.format == "PNG":
            return PngCarrier(path, image)
        if image.format == "JPEG":
            return JpegCarrier(path, image)
        raise UnsupportedImageError(f"{image.format} images aren't supported. Use a JPEG or PNG.")
