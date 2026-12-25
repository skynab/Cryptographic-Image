"""Image formats a message can be hidden in.

A carrier numbers the spots in an image that can carry hidden bits (0..spot_count-1): every
value that may change by one. It reports each spot's lowest bit and what changing it would cost,
changes chosen spots by one, and saves the result. Which spots change, and how the bits are coded,
is decided elsewhere (``stego.core``), so every carrier works the same way from the outside.

``usable_count`` is the measure the safe size limit is based on. ``legacy_spots`` gives the spots
hiding layout 1 used, so images made with it can still be read (``stego.legacy``).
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
    def spot_count(self) -> int: ...

    def lsbs(self) -> np.ndarray:
        """Every spot's lowest bit, as uint8 (0 or 1)."""
        ...

    def costs(self) -> np.ndarray:
        """What changing each spot by one would cost (float32, higher is more noticeable)."""
        ...

    def change(self, spots: np.ndarray, rng: np.random.Generator) -> int:
        """Change each of the given (different) spots by one, which flips its lowest bit."""
        ...

    def legacy_spots(self) -> np.ndarray:
        """The spots hiding layout 1 used, in its order, as spot numbers."""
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
        # MPO is what Pillow calls a JPEG with more images after the main one (MPF), such as the
        # preview image many cameras add. The main image is an ordinary JPEG.
        if image.format in ("JPEG", "MPO"):
            return JpegCarrier(path, image)
        raise UnsupportedImageError(f"{image.format} images aren't supported. Use a JPEG or PNG.")
