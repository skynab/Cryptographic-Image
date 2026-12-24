"""Hiding bits in the color values of a PNG ("LSB matching").

Which values are spots: think of the image as a checkerboard. Only pixels on the "white" squares
can carry data, and of those only the busier half: the ones whose four neighbors (all on "black"
squares) differ most from each other. Black squares never change, so the receiver measures exactly
the same busyness after embedding and finds the same spots. Every color value of a chosen pixel is
a spot. Alpha values and fully transparent pixels are never touched.

To store a bit, a value whose lowest bit is already right stays as it is; otherwise it moves up or
down by one, chosen at random (always up from 0, down from 255). Moving by one in a random
direction, rather than overwriting the lowest bit, matters: overwriting makes the counts of each
value pair (2k, 2k+1) even out, a fingerprint that simple statistical tests pick up.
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
    safe_rate = 0.02  # at most 1 hidden bit per 50 visible color values (revisit in step 7)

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
        grid = self._array.reshape(image.height, image.width, -1)
        has_alpha = grid.shape[2] > self._colors
        visible = grid[..., -1] > 0 if has_alpha else np.ones(grid.shape[:2], dtype=bool)
        self._usable_count = int(visible.sum()) * self._colors
        self._used = _busy_pixels(grid[..., : self._colors], visible)  # flat pixel indices
        self._save_options = _metadata_to_keep(image)

    @property
    def usable_count(self) -> int:
        return self._usable_count

    @property
    def slot_count(self) -> int:
        return len(self._used) * self._colors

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
        return self._used[pixel], channel


def _busy_pixels(color: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Flat indices of the pixels that carry data: the busier half of the visible "white squares".

    ``color`` is (height, width, colors). A white square's busyness is the spread (largest minus
    smallest) of its four neighbors, summed over the colors. All four neighbors are black squares,
    which are never changed, so the result is the same before and after embedding.
    """
    height, width = visible.shape
    white = (np.arange(height)[:, None] % 2) == (np.arange(width)[None, :] % 2)
    candidates = visible & white
    if height < 2 or width < 2 or not candidates.any():
        return np.flatnonzero(candidates)
    # "reflect" mirrors without repeating the edge, so an edge pixel's missing neighbor is the
    # black square on its other side, never itself.
    padded = np.pad(color, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    up, down = padded[:-2, 1:-1], padded[2:, 1:-1]
    left, right = padded[1:-1, :-2], padded[1:-1, 2:]
    highest = np.maximum(np.maximum(up, down), np.maximum(left, right))
    lowest = np.minimum(np.minimum(up, down), np.minimum(left, right))
    busyness = (highest - lowest).sum(axis=2, dtype=np.int32)
    threshold = np.median(busyness[candidates])
    return np.flatnonzero(candidates & (busyness >= threshold))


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
