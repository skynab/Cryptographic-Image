"""Hiding bits in the color values of a PNG.

Every color value of every visible pixel is a spot. Alpha values and fully transparent pixels are
never touched. Each value's cost comes from HILL (``stego.costs``): low in busy, noisy texture
and high in smooth areas, so the trellis code puts the changes where they blend in.

A value that has to change moves up or down by one, chosen at random (always up from 0, down from
255). Moving by one in a random direction, rather than overwriting the lowest bit, matters:
overwriting makes the counts of each value pair (2k, 2k+1) even out, a fingerprint that simple
statistical tests pick up.

The result is the original file with only its image data replaced: every other chunk (color
profile, gamma, text, timestamps, ...) is copied byte for byte, in the original order.
"""

from __future__ import annotations

import io
import zlib
from os import PathLike

import numpy as np
from PIL import Image

from stego import dct
from stego.costs import hill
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
    shrunk_from: tuple[int, int] | None = None  # set by ``open_carrier``

    def __init__(self, data: bytes, image: Image.Image):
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
        self._original = data
        chunks = _chunks(self._original)
        self.warnings: list[str] = []
        if chunks[0][1][8 + 12] == 1:  # IHDR's interlace byte
            self.warnings.append(_INTERLACED_NOTE)
        self._array = np.array(image)  # (height, width) or (height, width, channels), uint8
        self._pixels = self._array.reshape(image.width * image.height, -1)  # view, one row per pixel
        self._colors = _COLOR_CHANNELS[image.mode]
        self._grid = self._array.reshape(image.height, image.width, -1)
        has_alpha = self._grid.shape[2] > self._colors
        self._visible = self._grid[..., -1] > 0 if has_alpha else np.ones(self._grid.shape[:2], dtype=bool)
        self._visible_pixels = np.flatnonzero(self._visible)  # spot k is a color of pixel k // colors
        self.sturdy_note = None
        if has_alpha and (self._grid[..., -1] < 255).any():
            self.sturdy_note = (
                "This image has see-through areas, which apps fill in when they re-save it. "
                "Sturdy mode needs an image without them."
            )

    @property
    def size(self) -> tuple[int, int]:
        """(height, width) in pixels."""
        return self._grid.shape[0], self._grid.shape[1]

    @property
    def data(self) -> bytes:
        """The file as it was opened (as shrunk, if ``open_carrier`` shrank it)."""
        return self._original

    @property
    def usable_count(self) -> int:
        return len(self._visible_pixels) * self._colors

    @property
    def spot_count(self) -> int:
        return len(self._visible_pixels) * self._colors

    def lsbs(self) -> np.ndarray:
        return (self._pixels[self._visible_pixels, : self._colors] & 1).reshape(-1)

    def costs(self) -> np.ndarray:
        per_channel = [hill(self._grid[..., c]).reshape(-1) for c in range(self._colors)]
        return np.stack(per_channel, axis=1)[self._visible_pixels].reshape(-1)

    def change(self, spots: np.ndarray, rng: np.random.Generator) -> int:
        pixel, channel = self._locate(spots)
        values = self._pixels[pixel, channel].astype(np.int16)
        step = rng.choice(np.array([-1, 1], dtype=np.int16), size=values.size)
        step[values == 0] = 1
        step[values == 255] = -1
        self._pixels[pixel, channel] = (values + step).astype(np.uint8)
        return len(spots)

    def legacy_spots(self) -> np.ndarray:
        """The spots hiding layout 1 used, in its numbering (see ``_busy_pixels``)."""
        used = _busy_pixels(self._grid[..., : self._colors], self._visible)
        rank = np.searchsorted(self._visible_pixels, used)
        return (rank[:, None] * self._colors + np.arange(self._colors)).reshape(-1)

    def save(self, path: str | PathLike) -> None:
        image = Image.fromarray(self._array)
        assert image.mode == self.mode, (image.mode, self.mode)
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        write_atomically(path, _with_original_chunks(self._original, encoded.getvalue()))

    def _locate(self, spots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pixel, channel = np.divmod(spots, self._colors)
        return self._visible_pixels[pixel], channel

    # --- Sturdy mode (``stego.sturdy``): the brightness's DCT values, made from the pixels ------

    def luma_steps(self) -> None:
        """Pixels can make any change to a DCT value, up to rounding: no smallest change."""
        return None

    def luma_blocks(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """The brightness of the given 8x8 blocks, (n, 8, 8) float32: 0.299 R + 0.587 G + 0.114 B,
        as JPEG has it."""
        y = (rows[:, None] * 8 + np.arange(8))[:, :, None]
        x = (columns[:, None] * 8 + np.arange(8))[:, None, :]
        if self._colors == 1:
            return dct.luma_of(self._grid[y, x, 0], color=False)
        return dct.luma_of(self._grid[y, x, :3], color=True)

    def change_luma(
        self,
        rows: np.ndarray,
        columns: np.ndarray,
        us: np.ndarray,
        vs: np.ndarray,
        deltas: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Change brightness DCT value (us, vs) of block (rows, columns) by about ``deltas``.

        Each change adds the value's 8x8 pattern to the block's red, green and blue alike, which
        changes the brightness by exactly that and leaves the colors as they were. The pixels are
        then rounded (and kept within 0..255), so the change is close to, not exactly, ``deltas``.
        Rounding to the nearest whole number would lose part of every change: a pattern's
        fractions are the same in every pixel it touches, so they round away together. Instead each
        value rounds up with the chance its fraction gives (2.3 goes up 30% of the time), so that
        on average nothing is lost. Returns which of them changed: all of them.
        """
        blocks, where = np.unique(rows * (self._grid.shape[1] // 8) + columns, return_inverse=True)
        patterns = np.zeros((len(blocks), 8, 8))
        np.add.at(patterns, where, deltas[:, None, None] * dct.basis(us, vs))
        block_rows, block_columns = np.divmod(blocks, self._grid.shape[1] // 8)
        y = (block_rows[:, None] * 8 + np.arange(8))[:, :, None]
        x = (block_columns[:, None] * 8 + np.arange(8))[:, None, :]
        colors = self._grid[y, x, : self._colors].astype(np.float64)
        changed = colors + patterns[..., None]
        rounded = np.floor(changed + rng.random(changed.shape))
        self._grid[y, x, : self._colors] = np.clip(rounded, 0, 255).astype(np.uint8)
        return np.ones(len(deltas), dtype=bool)

    def rgb(self) -> np.ndarray:
        """The picture's colors, (height, width, 3) uint8, or (height, width) for grayscale."""
        colors = self._grid[..., : self._colors]
        return colors[..., 0].copy() if self._colors == 1 else colors.copy()

    def add_luma(self, change: np.ndarray, rng: np.random.Generator) -> None:
        """Add ``change`` (height, width) to red, green and blue alike, which changes the
        brightness by that and leaves the colors as they were, rounding at random as
        ``change_luma`` does."""
        colors = self._grid[..., : self._colors].astype(np.float32) + change[..., None]
        rounded = np.floor(colors + rng.random(colors.shape, dtype=np.float32))
        self._grid[..., : self._colors] = np.clip(rounded, 0, 255).astype(np.uint8)

    def checkpoint(self) -> object:
        return self._array.copy()

    def restore(self, checkpoint: object) -> None:
        np.copyto(self._array, checkpoint)

    def changed_since(self, checkpoint: object) -> int:
        return int(np.count_nonzero(self._array != checkpoint))


def _busy_pixels(color: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Flat indices of the pixels hiding layout 1 used: the busier half of the visible "white squares".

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
