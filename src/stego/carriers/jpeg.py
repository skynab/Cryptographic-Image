"""Hiding bits in a JPEG's compression data (its quantized DCT coefficients).

A JPEG stores each 8x8 block of each color channel as 64 rounded-off frequency values. Value 0
of each block (DC) is the block's average brightness; the other 63 (AC) are finer detail, and
most of them are rounded to zero.

Every AC value is a spot, zero or not. Each one's cost comes from UERD (``stego.costs``): its
quantization step divided by how busy its block and the blocks around it are. So changes go to
busy blocks, and mostly to their lower frequencies, where a change of one is smallest in the
picture. A value that has to change moves up or down by one, chosen at random.

What is never touched:
- DC values, because changing them makes whole blocks lighter or darker;
- the quantization tables (the file's compression level).

The image is never decoded and re-compressed: the coefficients are written back exactly, so the
only differences from the original are the ones made here. The original's metadata segments
(JFIF, EXIF, color profile, comments) are copied over as they were, in their original order.
"""

from __future__ import annotations

from os import PathLike
from pathlib import Path

import jpeglib
import numpy as np
from PIL import Image

from stego.costs import uerd
from stego.errors import UnsupportedImageError
from stego.fileio import scratch_file, write_atomically

_SOI, _SOS, _DHT, _DRI = 0xD8, 0xDA, 0xC4, 0xDD
_STANDALONE = {0x01, *range(0xD0, 0xD8)}  # markers without a length field
_METADATA = {*range(0xE0, 0xF0), 0xFE}  # APP0-APP15 and COM
_LARGEST_AC = 1023  # the most an 8-bit baseline JPEG's AC values can hold

_PROGRESSIVE_NOTE = (
    "This JPEG is progressive. The result will be a standard (baseline) JPEG: the picture is "
    "the same, but the file's internal layout will differ from the original's, which a careful "
    "examiner could notice. Photos straight from a camera or phone are almost always baseline."
)
_RESTART_NOTE = (
    "This JPEG uses restart markers (some cameras add them). The result won't have them: the "
    "picture is the same, but a careful examiner comparing it with other photos from the same "
    "camera could notice."
)


class JpegCarrier:
    kind = "JPEG"
    extensions = (".jpg", ".jpeg")
    # At most 1 hidden bit per 50 non-zero AC values. Kept deliberately low: at this level classic
    # detectors barely move (see tools/evaluate.py), but modern machine-learning ones are stronger.
    safe_rate = 0.02

    def __init__(self, path: str | PathLike, image: Image.Image):
        if image.mode == "CMYK":
            raise UnsupportedImageError("CMYK JPEGs (made for printing) aren't supported.")
        self.warnings: list[str] = []
        if image.info.get("progressive") or image.info.get("progression"):
            self.warnings.append(_PROGRESSIVE_NOTE)

        self._original = Path(path).read_bytes()
        segments, scan_start = _header(self._original)  # also fails early on a damaged file
        # Inside the compressed data a 0xFF byte is always followed by 0x00 or a restart marker,
        # so 0xFF 0xD9 can only be the end-of-image marker. Without it, the file was cut off.
        if b"\xff\xd9" not in self._original[scan_start:]:
            raise UnsupportedImageError("This JPEG is cut off or damaged.")
        if any(marker == _DRI for marker, _ in segments):
            self.warnings.append(_RESTART_NOTE)
        self._jpeg = jpeglib.read_dct(str(path))
        self._channels = [c for c in (self._jpeg.Y, self._jpeg.Cb, self._jpeg.Cr) if c is not None]
        # All channels' coefficients in one array, 64 per block, DC first in each block.
        # Spot k is AC value k % 63 + 1 of block k // 63.
        self._coefficients = np.concatenate([c.reshape(-1) for c in self._channels]).astype(np.int16)
        self._usable_count = int(np.count_nonzero(self._blocks()[:, 1:]))

    @property
    def usable_count(self) -> int:
        """The number of non-zero AC values, the usual measure of how much a JPEG can hide."""
        return self._usable_count

    @property
    def spot_count(self) -> int:
        return len(self._blocks()) * 63

    def lsbs(self) -> np.ndarray:
        return (self._blocks()[:, 1:] & 1).astype(np.uint8).reshape(-1)

    def costs(self) -> np.ndarray:
        tables = [self._jpeg.qt[number] for number in self._jpeg.quant_tbl_no]
        return np.concatenate([uerd(c, table) for c, table in zip(self._channels, tables)]).reshape(-1)

    def change(self, spots: np.ndarray, rng: np.random.Generator) -> int:
        where = _coefficient_index(spots)
        values = self._coefficients[where]
        step = rng.choice(np.array([-1, 1], dtype=np.int16), size=values.size)
        step[values >= _LARGEST_AC] = -1
        step[values <= -_LARGEST_AC] = 1
        self._coefficients[where] = values + step
        return len(spots)

    def legacy_spots(self) -> np.ndarray:
        """The spots hiding layout 1 used: the non-zero AC values of the busiest blocks."""
        nonzero_ac = self._blocks()[:, 1:] != 0
        busyness = nonzero_ac.sum(axis=1)
        chosen = busyness >= _busy_threshold(busyness)
        block, k = np.nonzero(nonzero_ac & chosen[:, None])
        return block * 63 + k

    def _blocks(self) -> np.ndarray:
        return self._coefficients.reshape(-1, 64)

    def save(self, path: str | PathLike) -> None:
        offset = 0
        for channel in self._channels:
            channel[...] = self._coefficients[offset : offset + channel.size].reshape(channel.shape)
            offset += channel.size

        with scratch_file(path) as scratch:
            self._jpeg.write_dct(str(scratch))
            written = scratch.read_bytes()
            if _huffman_tables(written) != _huffman_tables(self._original):
                # The original wasn't written with the standard tables, so it most likely used
                # tables optimized for the image. Do the same, or the file would come out bigger.
                self._jpeg.write_dct(str(scratch), flags=["+OPTIMIZE_CODING"])
                written = scratch.read_bytes()
        write_atomically(path, _with_metadata_from(self._original, written))


def _coefficient_index(spots: np.ndarray) -> np.ndarray:
    block, k = np.divmod(spots, 63)
    return block * 64 + 1 + k


def _busy_threshold(busyness: np.ndarray) -> int:
    """The largest t such that blocks with at least t non-zero AC values hold half of all of them."""
    held_at_level = np.bincount(busyness, minlength=64) * np.arange(64)
    held_from_level_up = np.cumsum(held_at_level[::-1])[::-1]
    return int(np.flatnonzero(2 * held_from_level_up >= held_from_level_up[0]).max())


def _header(data: bytes) -> tuple[list[tuple[int, bytes]], int]:
    """The segments before the first scan, as (marker, whole segment), and where the scan starts."""
    try:
        if data[0] != 0xFF or data[1] != _SOI:
            raise UnsupportedImageError("This file doesn't start like a JPEG.")
        segments, i = [], 2
        while True:
            if data[i] != 0xFF:
                raise UnsupportedImageError("This JPEG's header is damaged.")
            while data[i + 1] == 0xFF:  # optional fill bytes
                i += 1
            marker = data[i + 1]
            if marker == _SOS:
                return segments, i
            if marker in _STANDALONE:
                segments.append((marker, data[i : i + 2]))
                i += 2
                continue
            length = int.from_bytes(data[i + 2 : i + 4], "big")
            segments.append((marker, data[i : i + 2 + length]))
            i += 2 + length
    except IndexError:
        raise UnsupportedImageError("This JPEG is cut off or damaged.") from None


def _huffman_tables(data: bytes) -> dict[int, bytes]:
    """The Huffman tables defined before the first scan, keyed by table class and number."""
    tables = {}
    for marker, segment in _header(data)[0]:
        if marker != _DHT:
            continue
        body, j = segment[4:], 0
        while j < len(body):
            count = sum(body[j + 1 : j + 17])
            tables[body[j]] = body[j + 1 : j + 17 + count]
            j += 17 + count
    return tables


def _with_metadata_from(original: bytes, written: bytes) -> bytes:
    """``written`` with its metadata segments replaced by the original file's, in their order.

    The encoder adds a JFIF header of its own and copies the original's segments after it, which
    would give the file two JFIF headers, or one it never had.
    """
    original_segments, _ = _header(original)
    written_segments, scan_start = _header(written)
    metadata = [segment for marker, segment in original_segments if marker in _METADATA]
    coding = [segment for marker, segment in written_segments if marker not in _METADATA]
    return b"\xff\xd8" + b"".join(metadata) + b"".join(coding) + written[scan_start:]
