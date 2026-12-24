"""Hiding bits in the color values of a PNG ("LSB matching").

Every color value of every visible pixel is a spot. Alpha values and fully transparent pixels
are never touched. To store a bit, a value whose lowest bit is already right stays as it is;
otherwise it moves up or down by one, chosen at random (always up from 0, down from 255).

Moving by one in a random direction, rather than overwriting the lowest bit, matters: overwriting
makes the counts of each value pair (2k, 2k+1) even out, a fingerprint that simple statistical
tests pick up.
"""

from __future__ import annotations

from os import PathLike

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from stego.errors import UnsupportedImageError

_COLOR_CHANNELS = {"L": 1, "LA": 1, "RGB": 3, "RGBA": 3}
_KEPT_INFO = ("icc_profile", "exif", "dpi")


class PngCarrier:
    kind = "PNG"
    extensions = (".png",)
    safe_rate = 0.02  # use at most 1 in 50 color values (to be revisited in step 7)

    def __init__(self, image: Image.Image):
        if image.mode not in _COLOR_CHANNELS:
            raise UnsupportedImageError(_unsupported_mode_message(image.mode))
        if "transparency" in image.info:
            # One color value is "see-through"; nudging a neighboring value onto it would punch
            # a visible hole in the image.
            raise UnsupportedImageError(
                "PNGs that mark one color as transparent aren't supported. "
                "Re-save it with an alpha channel, or without transparency."
            )
        self.mode = image.mode
        self.warnings: list[str] = []
        self._array = np.array(image)  # (height, width) or (height, width, channels), uint8
        self._pixels = self._array.reshape(image.width * image.height, -1)  # view, one row per pixel
        self._colors = _COLOR_CHANNELS[image.mode]
        has_alpha = self._pixels.shape[1] > self._colors
        self._visible = np.flatnonzero(self._pixels[:, -1]) if has_alpha else None
        self._save_options = _metadata_to_keep(image)

    @property
    def slot_count(self) -> int:
        pixels = len(self._pixels) if self._visible is None else len(self._visible)
        return pixels * self._colors

    def read_bits(self, spots: np.ndarray) -> np.ndarray:
        pixel, channel = self._locate(spots)
        return self._pixels[pixel, channel] & 1

    def write_bits(self, spots: np.ndarray, bits: np.ndarray, rng: np.random.Generator) -> int:
        pixel, channel = self._locate(spots)
        values = self._pixels[pixel, channel].astype(np.int16)
        wrong = (values & 1) != bits
        step = rng.choice(np.array([-1, 1], dtype=np.int16), size=values.size)
        step[values == 0] = 1
        step[values == 255] = -1
        values[wrong] += step[wrong]
        self._pixels[pixel, channel] = values.astype(np.uint8)
        return int(wrong.sum())

    def save(self, path: str | PathLike) -> None:
        image = Image.fromarray(self._array)
        assert image.mode == self.mode, (image.mode, self.mode)
        image.save(path, format="PNG", **self._save_options)

    def _locate(self, spots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pixel, channel = np.divmod(spots, self._colors)
        if self._visible is not None:
            pixel = self._visible[pixel]
        return pixel, channel


def _metadata_to_keep(image: Image.Image) -> dict:
    options = {key: image.info[key] for key in _KEPT_INFO if key in image.info}
    text = getattr(image, "text", None)  # PNG text chunks, e.g. "Software" or "Description"
    if text:
        info = PngInfo()
        for key, value in text.items():
            info.add_text(key, value)
        options["pnginfo"] = info
    return options


def _unsupported_mode_message(mode: str) -> str:
    if mode == "P":
        return "This PNG uses a color palette. Convert it to full color (RGB) first."
    if mode == "1":
        return "Black-and-white (1-bit) PNGs can't hide a message."
    if mode.startswith("I"):
        return "16-bit PNGs aren't supported. Convert it to 8-bit color first."
    return f"PNGs in {mode} mode aren't supported. Convert it to 8-bit RGB first."
