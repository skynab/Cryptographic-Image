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
Anything stored after the main image, such as the preview image many cameras add, is kept too,
and the index that points to it (MPF) is updated for the main image's new size.

Sturdy mode (``stego.sturdy``) changes only the brightness channel's 9 coarsest values after DC,
by more than one, and needs the picture decoded: libjpeg's decoding (through Pillow) as long as
nothing has changed, this module's own after that. Sturdy layout 2 (``stego.shrinking``) adds a
smooth change to the brightness channel, DC included (``add_luma``).
"""

from __future__ import annotations

from os import PathLike

import io
import os
import struct
import tempfile

import jpeglib
import numpy as np
from PIL import Image

from stego import dct
from stego.costs import uerd
from stego.errors import UnsupportedImageError
from stego.fileio import scratch_file, write_atomically

_SOI, _SOS, _DHT, _DQT, _DRI = 0xD8, 0xDA, 0xC4, 0xDB, 0xDD
_SEQUENTIAL = {0xC0, 0xC1}  # frame headers of baseline and extended sequential Huffman JPEGs
_FRAMES = {*range(0xC0, 0xD0)} - {_DHT, 0xC8, 0xCC}  # every kind of frame header
_STANDALONE = {0x01, *range(0xD0, 0xD8)}  # markers without a length field
_METADATA = {*range(0xE0, 0xF0), 0xFE}  # APP0-APP15 and COM
_COLOR_INFO = {0xE0, 0xEE}  # JFIF and Adobe segments, which say how to read the colors
_LARGEST_AC = 1023  # the most an 8-bit baseline JPEG's AC values can hold
_NEGLIGIBLE = 0.05  # a share of a step too small to round to a change (``add_luma``)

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
    shrunk_from: tuple[int, int] | None = None  # set by ``open_carrier``

    def __init__(self, data: bytes, image: Image.Image):
        if image.mode == "CMYK":
            raise UnsupportedImageError("CMYK JPEGs (made for printing) aren't supported.")
        self.warnings: list[str] = []
        if image.info.get("progressive") or image.info.get("progression"):
            self.warnings.append(_PROGRESSIVE_NOTE)

        self._original = data
        segments, scan_start = _header(self._original)  # also fails early on a damaged file
        # Inside the compressed data a 0xFF byte is always followed by 0x00 or a restart marker,
        # so 0xFF 0xD9 can only be the end-of-image marker. Without it, the file was cut off.
        if b"\xff\xd9" not in self._original[scan_start:]:
            raise UnsupportedImageError("This JPEG is cut off or damaged.")
        if any(marker == _DRI for marker, _ in segments):
            self.warnings.append(_RESTART_NOTE)
        self._jpeg = _read_coefficients(self._original)
        self._channels = [c for c in (self._jpeg.Y, self._jpeg.Cb, self._jpeg.Cr) if c is not None]
        # All channels' coefficients in one array, 64 per block, DC first in each block.
        # Spot k is AC value k % 63 + 1 of block k // 63.
        self._coefficients = np.concatenate([c.reshape(-1) for c in self._channels]).astype(np.int16)
        self._usable_count = int(np.count_nonzero(self._blocks()[:, 1:]))
        self._luma_changed = False
        self.sturdy_note = None
        if self._jpeg.jpeg_color_space.name not in ("JCS_YCbCr", "JCS_GRAYSCALE"):
            self.sturdy_note = "This JPEG stores its colors in an unusual way, which sturdy mode can't use."

    @property
    def size(self) -> tuple[int, int]:
        """(height, width) in pixels."""
        return self._jpeg.height, self._jpeg.width

    @property
    def data(self) -> bytes:
        """The file as it was opened (as shrunk, if ``open_carrier`` shrank it)."""
        return self._original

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

    # --- Sturdy mode (``stego.sturdy``): the picture as decoded -------------------------------

    def _tables(self) -> list[np.ndarray]:
        return [self._jpeg.qt[number].astype(np.float32) for number in self._jpeg.quant_tbl_no]

    def _planes(self) -> list[np.ndarray]:
        """Each channel's current coefficients, (rows, columns, 8, 8) views."""
        planes, offset = [], 0
        for channel in self._channels:
            planes.append(self._coefficients[offset : offset + channel.size].reshape(channel.shape))
            offset += channel.size
        return planes

    def luma_steps(self) -> np.ndarray:
        """The brightness channel's quantization table: the smallest change of each DCT value."""
        return self._tables()[0].astype(np.float64)

    def luma_coefficients(self) -> np.ndarray:
        """The brightness channel's stored DCT values as they are now, (rows, columns, 8, 8) int16.
        A view: for reading only (``stego.detect``)."""
        return self._planes()[0]

    def coefficient_planes(self) -> list[np.ndarray]:
        """Every channel's stored DCT values as they are now, brightness first: (rows, columns, 8,
        8) int16 views, for reading only (``stego.detect``)."""
        return self._planes()

    def rgb(self) -> np.ndarray:
        """The picture as a decoder shows it now: (height, width, 3) uint8, or (height, width) for
        grayscale. As long as nothing has changed, that is libjpeg's own decoding (through Pillow);
        after a change, this module's, which differs from it by a little rounding (``_decode``)."""
        if not self._luma_changed:
            with Image.open(io.BytesIO(self._original)) as image:
                return np.array(image.convert("RGB" if len(self._channels) > 1 else "L"))
        return self._decode()

    def luma_blocks(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """The decoded brightness of the given 8x8 blocks, (n, 8, 8) float32: computed from the
        colors as ``rgb`` would give them now, rounded and kept within 0..255."""
        planes, tables = self._planes(), self._tables()
        y = _idct(planes[0][rows, columns] * tables[0])
        if len(planes) == 1:
            return _to_bytes(y).astype(np.float32)
        factors, chroma = self._jpeg.samp_factor, []
        n = np.arange(len(rows))[:, None, None]
        for channel in (1, 2):
            down, across = factors[0][0] // factors[channel][0], factors[0][1] // factors[channel][1]
            pixels = _idct(planes[channel][rows // down, columns // across] * tables[channel])
            # The part of the color block under this brightness block, each value repeated.
            ys = ((rows % down)[:, None] * 8 + np.arange(8)) // down
            xs = ((columns % across)[:, None] * 8 + np.arange(8)) // across
            chroma.append(pixels[n, ys[:, :, None], xs[:, None, :]] - 128)
        return dct.luma_of(_to_rgb(y, *chroma), color=True)

    def _decode(self) -> np.ndarray:
        """The whole picture decoded from the current coefficients, as libjpeg does it except for
        the details: a floating-point inverse DCT, and colors upsampled by repeating each value
        (libjpeg smooths them)."""
        height, width = self.size
        planes, tables = self._planes(), self._tables()
        y = (dct.to_pixels(planes[0] * tables[0]) + 128)[:height, :width]
        if len(planes) == 1:
            return _to_bytes(y)
        factors, chroma = self._jpeg.samp_factor, []
        for channel in (1, 2):
            down, across = factors[0][0] // factors[channel][0], factors[0][1] // factors[channel][1]
            plane = dct.to_pixels(planes[channel] * tables[channel]) + 128
            plane = np.repeat(np.repeat(plane, down, axis=0), across, axis=1)
            short = max(0, height - plane.shape[0]), max(0, width - plane.shape[1])
            chroma.append(np.pad(plane, ((0, short[0]), (0, short[1])), mode="edge")[:height, :width] - 128)
        return _to_rgb(y, *chroma)

    def change_luma(
        self,
        rows: np.ndarray,
        columns: np.ndarray,
        us: np.ndarray,
        vs: np.ndarray,
        deltas: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Change brightness DCT value (us, vs) of block (rows, columns) by about ``deltas``, to the
        nearest multiple of its step. Returns which of them changed (a change smaller than half a
        step rounds to none)."""
        luma = self._planes()[0]
        steps = np.rint(deltas / self.luma_steps()[us, vs]).astype(np.int16)
        before = luma[rows, columns, us, vs]
        after = np.clip(before + steps, -_LARGEST_AC, _LARGEST_AC).astype(np.int16)
        luma[rows, columns, us, vs] = after
        self._luma_changed = True
        return after != before

    def add_luma(self, change: np.ndarray, rng: np.random.Generator) -> None:
        """Add ``change`` (height, width) to the brightness: its DCT values, in steps of the
        brightness channel's table, are added to the stored ones. A change is rounded to whole
        steps at random, up with the chance its fraction gives (as ``PngCarrier.change_luma``
        does), so that nothing is lost on average; values that would change by less than
        ``_NEGLIGIBLE`` of a step are left as they are, so the fine detail stays untouched."""
        luma = self._planes()[0]
        rows, columns = luma.shape[:2]
        padded = np.zeros((rows * 8, columns * 8), dtype=np.float32)
        height, width = self.size
        padded[:height, :width] = change
        steps = dct.to_blocks(padded) / self._tables()[0]
        moved = np.abs(steps) >= _NEGLIGIBLE
        rounded = np.floor(steps[moved] + rng.random(int(moved.sum()), dtype=np.float32))
        luma[moved] = np.clip(luma[moved] + rounded, -_LARGEST_AC, _LARGEST_AC).astype(np.int16)
        self._luma_changed = True

    def checkpoint(self) -> object:
        return self._coefficients.copy(), self._luma_changed

    def restore(self, checkpoint: object) -> None:
        coefficients, luma_changed = checkpoint
        np.copyto(self._coefficients, coefficients)
        self._luma_changed = luma_changed

    def changed_since(self, checkpoint: object) -> int:
        return int(np.count_nonzero(self._coefficients != checkpoint[0]))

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
        result = _with_metadata_from(self._original, written)
        write_atomically(path, _with_extra_images(self._original, result))


def _idct(blocks: np.ndarray) -> np.ndarray:
    """(n, 8, 8) DCT values -> (n, 8, 8) pixels, plus 128."""
    matrix = dct.MATRIX.astype(np.float32)
    return matrix.T @ blocks @ matrix + 128


def _to_bytes(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """JFIF's conversion from brightness and color differences (minus 128) to rounded colors."""
    rgb = np.empty((*y.shape, 3), dtype=np.uint8)
    rgb[..., 0] = _to_bytes(y + 1.402 * cr)
    rgb[..., 1] = _to_bytes(y - 0.344136 * cb - 0.714136 * cr)
    rgb[..., 2] = _to_bytes(y + 1.772 * cb)
    return rgb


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


def _read_coefficients(data: bytes) -> jpeglib.DCTJPEG:
    """The coefficients, read by jpeglib from a copy of the file without its metadata.

    jpeglib doesn't need the metadata (it is copied over separately when saving), and too much of
    it trips it up: it fails on files with more than 50 segments, as phone photos with depth data
    have. It only reads from a file, and the copy is deleted straight away.
    """
    segments, scan_start = _header(data)
    kept = [s for marker, s in segments if marker not in _METADATA or marker in _COLOR_INFO]
    handle, name = tempfile.mkstemp(suffix=".jpg")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(b"\xff\xd8" + b"".join(kept) + data[scan_start:])
        jpeg = jpeglib.read_dct(name)
        jpeg.Y  # read everything now  # noqa: B018
    finally:
        os.unlink(name)
    return jpeg


def _main_image_end(data: bytes) -> int:
    """Where the main image ends (just after its end-of-image marker)."""
    return data.index(b"\xff\xd9", _header(data)[1]) + 2


def _with_extra_images(original: bytes, result: bytes) -> bytes:
    """``result`` followed by whatever the original stored after its main image, with the MPF
    index (CIPA DC-007, used for cameras' preview images) updated to match.

    MPF gives each image's offset from the start of the index's own header, and the first image's
    size. Both change when the main image's size does.
    """
    extra = original[_main_image_end(original) :]
    if not extra:
        return result
    old, new = _mpf_header(original), _mpf_header(result)
    if old is not None and new is not None:
        shift = (_main_image_end(result) - _main_image_end(original)) - (new - old)
        result = _shift_mpf_entries(result, new, shift, _main_image_end(result))
    return result + extra


def _mpf_header(data: bytes) -> int | None:
    """Where the MPF index's header (its byte-order mark) starts, if the file has one."""
    position = 2
    for marker, segment in _header(data)[0]:
        if marker == 0xE2 and segment[4:8] == b"MPF\0":
            return position + 8
        position += len(segment)
    return None


def _shift_mpf_entries(data: bytes, header: int, shift: int, first_size: int) -> bytes:
    order = "<" if data[header : header + 2] == b"II" else ">"
    first_ifd = struct.unpack_from(order + "I", data, header + 4)[0]
    count = struct.unpack_from(order + "H", data, header + first_ifd)[0]
    for i in range(count):
        tag, _, length, value = struct.unpack_from(order + "HHII", data, header + first_ifd + 2 + 12 * i)
        if tag != 0xB002:  # MP Entry: 16 bytes per image
            continue
        updated = bytearray(data)
        for n in range(length // 16):
            entry = header + value + 16 * n
            size, offset = struct.unpack_from(order + "II", updated, entry + 4)
            if offset == 0:  # the main image
                struct.pack_into(order + "I", updated, entry + 4, first_size)
            else:
                struct.pack_into(order + "I", updated, entry + 8, offset + shift)
        return bytes(updated)
    return data


def _with_metadata_from(original: bytes, written: bytes) -> bytes:
    """``written``'s image data with the original's header: its metadata and, where possible, its
    layout.

    The encoder adds a JFIF header of its own and copies the original's segments after it, which
    would give the file two JFIF headers, or one it never had. It also writes each table in a
    segment of its own, while many cameras put all their tables in one, so the header would
    differ from every other photo from that camera. So the header is rebuilt in the original's
    order: its metadata and quantization segments as they were (embedding never changes the
    quantization), the frame header where the original's was, and the written Huffman tables
    grouped into segments the way the original grouped its own. A restart interval is left out,
    since the written data has no restart markers.

    If the original's header holds anything else, or it is progressive, the written header is
    kept as it is, with the original's metadata in front.
    """
    original_segments, _ = _header(original)
    written_segments, scan_start = _header(written)
    scan = written[scan_start:]
    written_segments, scan = _with_original_component_ids(original_segments, written_segments, scan)
    rebuilt = _rebuilt_header(original_segments, written_segments)
    if rebuilt is None:
        metadata = [segment for marker, segment in original_segments if marker in _METADATA]
        coding = [segment for marker, segment in written_segments if marker not in _METADATA]
        rebuilt = metadata + coding
    return b"\xff\xd8" + b"".join(rebuilt) + scan


def _with_original_component_ids(
    original: list[tuple[int, bytes]], written: list[tuple[int, bytes]], scan: bytes
) -> tuple[list[tuple[int, bytes]], bytes]:
    """The written frame header and scan with the original's color channel numbers.

    The encoder numbers the channels 0, 1, 2, while almost every JPEG (and so the original) uses
    1, 2, 3: another difference anyone could see.
    """
    old_frame = next((s for m, s in original if m in _FRAMES), None)
    index, new_frame = next(((i, s) for i, (m, s) in enumerate(written) if m in _FRAMES), (None, None))
    if old_frame is None or new_frame is None or old_frame[9] != new_frame[9]:
        return written, scan
    count = new_frame[9]
    renumber = {new_frame[10 + 3 * i]: old_frame[10 + 3 * i] for i in range(count)}
    frame = bytearray(new_frame)
    for i in range(count):
        frame[10 + 3 * i] = renumber[frame[10 + 3 * i]]
    header = bytearray(scan)  # starts with the scan header: marker, length, count, then 2 bytes each
    for j in range(header[4]):
        header[5 + 2 * j] = renumber.get(header[5 + 2 * j], header[5 + 2 * j])
    written = list(written)
    written[index] = (written[index][0], bytes(frame))
    return written, bytes(header)


def _rebuilt_header(
    original: list[tuple[int, bytes]], written: list[tuple[int, bytes]]
) -> list[bytes] | None:
    frames = [segment for marker, segment in written if marker in _FRAMES]
    tables = {}
    for marker, segment in written:
        if marker == _DHT:
            tables.update(_table_segments(segment))
    if len(frames) != 1 or _quantization(original) != _quantization(written):
        return None
    result, placed = [], set()
    for marker, segment in original:
        if marker in _METADATA or marker == _DQT:
            result.append(segment)
        elif marker in _SEQUENTIAL:
            result.append(frames[0])
        elif marker == _DHT:
            keys = [key for key in _table_segments(segment) if key in tables and key not in placed]
            if keys:
                result.append(_dht_segment([tables[key] for key in keys]))
                placed.update(keys)
        elif marker != _DRI:
            return None  # something this rebuild doesn't know, or a progressive frame
    if frames[0] not in result:
        return None
    missing = [tables[key] for key in tables if key not in placed]
    if missing:  # tables the original didn't have: one more segment just before the scan
        result.append(_dht_segment(missing))
    return result


def _table_segments(segment: bytes) -> dict[int, bytes]:
    """The Huffman tables in a DHT segment, keyed by class and number, each with that byte."""
    found, body, j = {}, segment[4:], 0
    while j < len(body):
        end = j + 17 + sum(body[j + 1 : j + 17])
        found[body[j]] = body[j:end]
        j = end
    return found


def _dht_segment(tables: list[bytes]) -> bytes:
    body = b"".join(tables)
    return b"\xff\xc4" + struct.pack(">H", len(body) + 2) + body


def _quantization(segments: list[tuple[int, bytes]]) -> dict[int, bytes]:
    """All quantization tables, keyed by number, each with its precision byte."""
    found = {}
    for marker, segment in segments:
        body, j = segment[4:], 0
        while marker == _DQT and j < len(body):
            end = j + 1 + (128 if body[j] >> 4 else 64)
            found[body[j] & 0x0F] = body[j:end]
            j = end
    return found
