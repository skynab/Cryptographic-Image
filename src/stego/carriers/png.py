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

The result is the original file with only its image data replaced: every other chunk (color
profile, gamma, text, timestamps, ...) is copied byte for byte, in the original order.
"""

from __future__ import annotations

import io
import zlib
from os import PathLike
from pathlib import Path

import numpy as np
from PIL import Image

from stego.errors import UnsupportedImageError
from stego.fileio import write_atomically

_COLOR_CHANNELS = {"L": 1, "LA": 1, "RGB": 3, "RGBA": 3}
_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_INTERLACED_NOTE = (
    "This PNG is interlaced. The result won't be: the picture is the same, but the file's internal "
    "layout will differ from the original's, which a careful examiner could notice."
)


class PngCarrier:
    kind = "PNG"
    extensions = (".png",)
    safe_rate = 0.02  # at most 1 hidden bit per 50 visible color values (see JpegCarrier)

    def __init__(self, path: str | PathLike, image: Image.Image):
        if image.mode not in _COLOR_CHANNELS:
            raise UnsupportedImageError(_unsupported_mode_message(image.mode))
        if "transparency" in image.info:
            # One color value is "see-through"; nudging a neighboring value onto it would punch
            # a visible hole in the image.
            raise UnsupportedImageError(
                "PNGs that mark one color as transparent aren't supported. "
                "Re-save it with an alpha channel, or without transparency."
            )
        if getattr(image, "is_animated", False):
            raise UnsupportedImageError("Animated PNGs aren't supported.")
        self.mode = image.mode
        self._original = Path(path).read_bytes()
        chunks = _chunks(self._original)
        self.warnings: list[str] = []
        if chunks[0][1][8 + 12] == 1:  # IHDR's interlace byte
            self.warnings.append(_INTERLACED_NOTE)
        self._array = np.array(image)  # (height, width) or (height, width, channels), uint8
        self._pixels = self._array.reshape(image.width * image.height, -1)  # view, one row per pixel
        self._colors = _COLOR_CHANNELS[image.mode]
        grid = self._array.reshape(image.height, image.width, -1)
        has_alpha = grid.shape[2] > self._colors
        visible = grid[..., -1] > 0 if has_alpha else np.ones(grid.shape[:2], dtype=bool)
        self._usable_count = int(visible.sum()) * self._colors
        self._used = _busy_pixels(grid[..., : self._colors], visible)  # flat pixel indices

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
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        write_atomically(path, _with_original_chunks(self._original, encoded.getvalue()))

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


def _chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    """Every chunk up to IEND, as (type, whole chunk including its length and checksum)."""
    if data[:8] != _SIGNATURE:
        raise UnsupportedImageError("This file doesn't start like a PNG.")
    chunks, i = [], 8
    while True:
        if i + 12 > len(data):
            raise UnsupportedImageError("This PNG is cut off or damaged.")
        length = int.from_bytes(data[i : i + 4], "big")
        kind = data[i + 4 : i + 8]
        chunks.append((kind, data[i : i + 12 + length]))
        i += 12 + length
        if kind == b"IEND":
            return chunks


def _chunk(kind: bytes, body: bytes) -> bytes:
    return len(body).to_bytes(4, "big") + kind + body + zlib.crc32(kind + body).to_bytes(4, "big")


def _with_original_chunks(original: bytes, encoded: bytes) -> bytes:
    """The original file's chunks in their original order, with only the image data replaced.

    Pillow drops chunks it doesn't write itself (gamma, color space, timestamps, ...). Copying the
    original's instead keeps them all, byte for byte. The new image data is cut into pieces the size
    of the original's, since different programs use different sizes.
    """
    new = _chunks(encoded)
    header = next(chunk for kind, chunk in new if kind == b"IHDR")
    stream = b"".join(chunk[8:-4] for kind, chunk in new if kind == b"IDAT")
    old = _chunks(original)
    piece = max(len(chunk) - 12 for kind, chunk in old if kind == b"IDAT")
    data = b"".join(_chunk(b"IDAT", stream[i : i + piece]) for i in range(0, len(stream), piece))

    parts, data_written = [_SIGNATURE], False
    for kind, chunk in old:
        if kind == b"IHDR":
            parts.append(header)  # the same as the original's, unless that was interlaced
        elif kind == b"IDAT":
            if not data_written:
                parts.append(data)
                data_written = True
        else:
            parts.append(chunk)
    return b"".join(parts)


def _unsupported_mode_message(mode: str) -> str:
    if mode == "P":
        return "This PNG uses a color palette. Convert it to full color (RGB) first."
    if mode == "1":
        return "Black-and-white (1-bit) PNGs can't hide a message."
    if mode.startswith("I"):
        return "16-bit PNGs aren't supported. Convert it to 8-bit color first."
    return f"PNGs in {mode} mode aren't supported. Convert it to 8-bit RGB first."
