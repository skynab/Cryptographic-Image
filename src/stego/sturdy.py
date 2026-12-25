"""Sturdy mode: hiding a message so that it survives the image being re-saved.

Normal mode changes values by one, as subtle as a change can be, but re-saving an image (as most
apps and websites do with uploads) rounds every value afresh and wipes such changes out. Sturdy
mode hides the bits more coarsely, in a way rounding at moderate quality leaves alone. The price:
bigger changes, a smaller capacity, and being easier for detection software to spot.

Where. Only in the brightness of the picture as decoded: 0.299 R + 0.587 G + 0.114 B of its
colors, rounded and kept within 0..255 as a decoder gives them. That is what an app re-saving the
image starts from, so it is also what the receiver measures, whatever the file format. Re-saving
often halves the color resolution, but JPEG always keeps the brightness at full resolution, cut
into the same grid of 8x8 blocks. In each whole 8x8 block, the 9 coarsest DCT values after the
block's average (row + column = 1 to 3, in the units of JPEG's transform, ``stego.dct``) are spots.

How a spot carries a bit. Its value is moved to the middle of a band. Bands are ``BANDS`` wide,
centered on the multiples of ``BANDS``, and the bit says whether the band's number is odd.
``BANDS`` is twice the standard JPEG table at quality 70, so re-saving at quality 70 or more moves a
value by at most a quarter of its band, and it stays inside. (Quality 60 mostly works too.) A value
already near the middle of a band is left alone, so in smooth areas, where values are 0, nothing
changes at all.

Which spots. All spots are put in a passphrase-dependent order (``KeyedShuffle``), which is used
from its start: first two spots for each bit of the salt and header, then two for each bit of the
payload. So a short message touches only a few values, scattered over the whole image.

The bits. Before hiding, the bytes get Reed-Solomon check bytes (``stego.ecc``), so wrong bytes can
be fixed: as many check bytes as there are data bytes for the salt and header, half as many for the
payload. The bits are then hidden with the same syndrome-trellis code as normal mode
(``stego.stc``), with blocks of two spots and each spot's column value picked by the passphrase. So
the bigger changes, which move a value to a band of the other parity, go to busy areas, and away
from blocks with clipped colors (pure white, black or fully saturated), where re-saving is least
predictable.

Changing. A JPEG's stored brightness values change (a PNG's pixels), and the picture is decoded
again to see where each value ended up: where colors clip, or pixels round, a change moves the
decoded value by less than intended. What is left over is applied again, twice.

Reading. The receiver decodes the image and measures each spot, so it may come back in another
format, as long as its size and its 8x8 grid are unchanged: no resizing or cropping. If an app
turned it (as when it applies the rotation stored in a photo's metadata), the reader tries all
eight ways of turning and mirroring it.

Before the result is saved, the sender re-saves it in memory at quality 70 and 85 and reads it back
(``hide`` does this); if too many bytes come back wrong, the image is refused.

Sturdy layout 1: how spots are measured, the bands, the order, the codes and the column values are
part of the file format.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Iterator
from fractions import Fraction

import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from PIL import Image

from stego import ecc, stc
from stego.dct import MATRIX, luma_of
from stego.errors import CapacityError, NotFoundError, StegoError
from stego.positions import KeyedShuffle, bits_to_bytes, bytes_to_bits
from stego.progress import Report, nothing, part

FREQUENCIES = ((0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1), (3, 0))  # (row, column)
_ROWS = np.array([u for u, _ in FREQUENCIES])
_COLUMNS = np.array([v for _, v in FREQUENCIES])
# Twice the standard luminance table (ITU T.81, Annex K) scaled to quality 70, at FREQUENCIES.
BANDS = np.array([14, 14, 16, 14, 12, 20, 16, 16, 16], dtype=np.float64)
SPOTS_PER_BIT = 2
PREFIX_REDUNDANCY = Fraction(1)  # check bytes per data byte, salt and header
PAYLOAD_REDUNDANCY = Fraction(1, 2)  # the same, payload
CHECK_QUALITIES = (70, 85)

# Not part of the format: only the sender uses these.
SHARE = 8  # use at most 1/8 of the spots
_TOLERANCE = 1 / 16  # values within this share of a band of its middle are close enough
_COARSEST_STEP = 1 / 3  # a JPEG's own steps may be at most this share of a band
_CHECK_MARGIN = 2  # in the test re-saves, use at most 1/2 of each codeword's power to fix bytes
_KB = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32) / 4  # high-pass filter
_FLAT = 0.25  # how busy a block counts as at least
_CLIPPED_PENALTY = 4.0  # blocks with clipped colors count as this many times less busy
_PASSES = 2  # rounds of correcting what decoding left over (``_apply``)
_CHUNK = 1 << 16  # blocks transformed at once
_ROW_MATRIX = MATRIX[_ROWS]  # (9, 8): each spot's frequency down the block
_COLUMN_MATRIX = MATRIX[_COLUMNS]  # and across

_TOO_COMPRESSED = (
    "This JPEG is already compressed too strongly (about quality 80 or lower) for a sturdy message to "
    "be hidden reliably. Use a photo straight from a camera or phone, or a PNG."
)
_TOO_SMALL = "This image is too small for a sturdy message."
_FAILED_CHECK = (
    "A sturdy message can't be hidden reliably in this image: in a test re-save, too much of it "
    "came back damaged. Images with large pure white or black areas are the most likely to fail; "
    "try another photo, or a shorter message."
)


def problem(carrier) -> str | None:
    """Why sturdy mode can't be used with this carrier, if it can't."""
    if carrier.sturdy_note:
        return carrier.sturdy_note
    steps = carrier.luma_steps()
    if steps is not None and np.any(steps[_ROWS, _COLUMNS] > _COARSEST_STEP * BANDS):
        return _TOO_COMPRESSED
    if capacity(carrier, check=False) <= 0:
        return _TOO_SMALL
    return None


def capacity(carrier, *, prefix_size: int = 38, tag_size: int = 16, check: bool = True) -> int:
    """The largest message (after compression) a sturdy message can hold, 0 if none."""
    if check and problem(carrier):
        return 0
    height, width = carrier.size
    spots = (height // 8) * (width // 8) * len(FREQUENCIES)
    room = spots // SHARE // SPOTS_PER_BIT // 8 - ecc.encoded_size(prefix_size, PREFIX_REDUNDANCY)
    return max(0, ecc.largest_fitting(room, PAYLOAD_REDUNDANCY) - tag_size) if room > 0 else 0


def hide(
    carrier,
    packed: bytes,
    position_key: bytes,
    prefix_size: int,
    rng: np.random.Generator,
    progress: Report = nothing,
) -> int:
    """Hide ``packed`` (a packed message whose first ``prefix_size`` bytes are the salt or one-time
    key and the header), checking that it survives re-saving. Returns the number of values changed.
    ``progress`` hears how far along it is; the shares of each step come from timing large photos.
    """
    if (reason := problem(carrier)) is not None:
        raise StegoError(reason)
    picture = carrier.rgb()
    luma = _luma(picture)
    grid = _Grid.of(luma)
    layout = _Layout(position_key, grid)
    parts = [packed[:prefix_size], packed[prefix_size:]]
    streams = [bytes_to_bits(ecc.protect(part, r)) for part, r in zip(parts, _REDUNDANCIES)]
    used = SPOTS_PER_BIT * sum(len(bits) for bits in streams)
    if used > grid.spots // SHARE:
        raise CapacityError("This message is too big for a sturdy message in this image.")

    spots = layout.spots(0, used)
    values = grid.values(luma, spots)
    band = BANDS[spots % len(FREQUENCIES)]
    targets = _targets(values, band, rng)  # (2, n): the nearest value carrying a 0, and a 1
    # Where colors are clipped (pure white, black, or fully saturated), apps that re-save the image
    # see different brightness than what is stored, so changes there are risky: make them dearer.
    busy = grid.busyness(luma) / np.where(grid.clipped(picture), _CLIPPED_PENALTY, 1.0)
    weights = 1 / (busy[spots // len(FREQUENCIES)] * band)
    costs = ((targets - values) * weights) ** 2
    bits = (costs[1] < costs[0]).astype(np.int64)  # the cheaper one is kept unless flipped
    flip_costs = np.abs(costs[1] - costs[0])
    progress(0.15)

    columns = layout.columns(0, used)
    flipped = np.zeros(used, dtype=bool)
    problems, winners, start = [], [], 0
    for wanted in streams:
        stop = start + SPOTS_PER_BIT * len(wanted)
        cells = np.arange(stop - start) // SPOTS_PER_BIT * stc.TYPES + columns[start:stop]
        size = len(wanted) * stc.TYPES
        parity = np.zeros(size, dtype=np.int64)
        np.bitwise_xor.at(parity, cells, bits[start:stop])
        cheapest = np.full(size, np.inf)
        np.minimum.at(cheapest, cells, flip_costs[start:stop])
        winner = np.full(size, -1, dtype=np.int64)
        wins = flip_costs[start:stop] == cheapest[cells]
        winner[cells[wins]] = start + np.flatnonzero(wins)
        hidden = stc.syndrome(stc.block_values(parity.reshape(len(wanted), stc.TYPES)))
        problems.append((cheapest.reshape(len(wanted), stc.TYPES), wanted ^ hidden))
        winners.append(winner)
        start = stop
    for winner, flips in zip(winners, stc.solve_together(problems, part(progress, 0.15, 0.57))):
        flipped[winner[flips.reshape(-1)]] = True

    final = targets[bits ^ flipped, np.arange(used)]
    changed = _apply(carrier, grid, spots, values, final, rng, part(progress, 0.57, 0.83))
    _check(carrier, layout, prefix_size, len(parts[1]), part(progress, 0.83, 1))
    return changed


def _apply(
    carrier,
    grid: _Grid,
    spots: np.ndarray,
    values: np.ndarray,
    final: np.ndarray,
    rng,
    progress: Report = nothing,
) -> int:
    """Move each spot's value to ``final``; returns how many values changed.

    The values that count are those of the picture as decoded, with its colors rounded and kept
    within 0..255. Where that clips them, or where pixels round a change, a change in the stored
    values moves the decoded value by less than intended. So what is left over is measured and
    applied again, ``_PASSES`` times, by at most half a band each time.
    """
    changed = np.zeros(len(spots), dtype=bool)
    moved = np.flatnonzero(final != values)
    changed[moved] = _change(carrier, grid, spots[moved], final[moved] - values[moved], rng)
    progress(1 / (_PASSES + 1))
    band = BANDS[spots % len(FREQUENCIES)]
    for done in range(1, _PASSES + 1):
        left = final - grid.values_of(carrier, spots)
        again = np.flatnonzero(np.abs(left) > _TOLERANCE / 2 * band)
        if not again.size:
            break
        deltas = np.clip(left[again], -band[again] / 2, band[again] / 2)
        changed[again] |= _change(carrier, grid, spots[again], deltas, rng)
        progress((done + 1) / (_PASSES + 1))
    progress(1.0)
    return int(changed.sum())


def _change(carrier, grid: _Grid, spots: np.ndarray, deltas: np.ndarray, rng) -> np.ndarray:
    block, frequency = np.divmod(spots, len(FREQUENCIES))
    rows, columns = np.divmod(block, grid.columns)
    return carrier.change_luma(rows, columns, _ROWS[frequency], _COLUMNS[frequency], deltas, rng)


def reveal(carrier, position_key: bytes, prefix_size: int, open_message: Callable) -> bytes:
    """The message ``open_message(read)`` decrypts (``crypto.unpack_from`` or ``unpack_with``),
    trying every way the image may have been turned. Raises NotFoundError if there is none."""
    luma = _luma(carrier.rgb())
    found = None
    for turned in _orientations(luma):
        grid = _Grid.of(turned)
        try:
            return open_message(_Reader(turned, grid, _Layout(position_key, grid), prefix_size).read)
        except NotFoundError as error:
            found = error
    raise found


_REDUNDANCIES = (PREFIX_REDUNDANCY, PAYLOAD_REDUNDANCY)


class _Grid:
    """The whole 8x8 blocks of an image, and the spots in them."""

    def __init__(self, rows: int, columns: int):
        self.rows, self.columns = rows, columns
        self.spots = rows * columns * len(FREQUENCIES)

    @classmethod
    def of(cls, luma: np.ndarray) -> _Grid:
        return cls(luma.shape[0] // 8, luma.shape[1] // 8)

    def values(self, luma: np.ndarray, spots: np.ndarray) -> np.ndarray:
        """Each spot's DCT value (float64), from a brightness image."""

        def pixels(rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
            y = (rows[:, None] * 8 + np.arange(8))[:, :, None]
            x = (columns[:, None] * 8 + np.arange(8))[:, None, :]
            return luma[y, x]

        return self._values(pixels, spots)

    def values_of(self, carrier, spots: np.ndarray) -> np.ndarray:
        """Each spot's DCT value (float64) in the carrier as it is now."""
        return self._values(carrier.luma_blocks, spots)

    def _values(self, pixels: Callable, spots: np.ndarray) -> np.ndarray:
        block, frequency = np.divmod(spots, len(FREQUENCIES))
        blocks, where = np.unique(block, return_inverse=True)
        values = np.empty((len(blocks), len(FREQUENCIES)))
        for start in range(0, len(blocks), _CHUNK):  # in parts, so a large photo needs little memory
            part = blocks[start : start + _CHUNK]
            # Brightness minus 128 is what JPEG transforms; the 128 only affects the average.
            block_pixels = pixels(*np.divmod(part, self.columns))
            values[start : start + _CHUNK] = np.einsum(
                "fi,nij,fj->nf", _ROW_MATRIX, block_pixels, _COLUMN_MATRIX, optimize=True
            )
        return values[where, frequency]

    def clipped(self, picture: np.ndarray) -> np.ndarray:
        """Whether each block, row by row, has a color value of 0 or 255."""
        height, width = self.rows * 8, self.columns * 8
        extreme = (picture[:height, :width] == 0) | (picture[:height, :width] == 255)
        if extreme.ndim == 3:
            extreme = extreme.any(axis=2)
        return extreme.reshape(self.rows, 8, self.columns, 8).any(axis=(1, 3)).reshape(-1)

    def busyness(self, luma: np.ndarray) -> np.ndarray:
        """How busy each block is, by its high-pass residual and a quarter of its neighbors'
        (as UERD weighs blocks, ``stego.costs``): one value per block, row by row."""
        height, width = self.rows * 8, self.columns * 8
        padded = np.pad(luma[:height, :width].astype(np.float32), 1, mode="symmetric")
        residual = sum(_KB[i, j] * padded[i : i + height, j : j + width] for i in range(3) for j in range(3))
        own = np.abs(residual).reshape(self.rows, 8, self.columns, 8).mean(axis=(1, 3))
        around = np.pad(own, 1)
        neighbors = sum(
            around[i : i + self.rows, j : j + self.columns]
            for i in range(3)
            for j in range(3)
            if (i, j) != (1, 1)
        )
        return np.maximum(own + 0.25 * neighbors, _FLAT).reshape(-1).astype(np.float64)


class _Layout:
    """Which spots, in which order, and their column values, for one passphrase and image size."""

    def __init__(self, position_key: bytes, grid: _Grid):
        order = hashlib.blake2b(b"sturdy layout 1", key=position_key, digest_size=32).digest()
        self._shuffle = KeyedShuffle(order, grid.spots)
        self._column_key = hashlib.blake2b(b"sturdy columns 1", key=position_key, digest_size=32).digest()

    def spots(self, start: int, stop: int) -> np.ndarray:
        return self._shuffle.take(start, stop)

    def columns(self, start: int, stop: int) -> np.ndarray:
        """Each spot's column value in the trellis code (0..31), in spot order."""
        encryptor = Cipher(algorithms.ChaCha20(self._column_key, bytes(16)), mode=None).encryptor()
        stream = encryptor.update(bytes(stop))[start:]
        return np.frombuffer(stream, dtype=np.uint8).astype(np.int64) & (stc.TYPES - 1)


def _targets(values: np.ndarray, band: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each value, the nearest value near the middle of a band carrying a 0, and a 1."""
    nearest = np.rint(values / band)
    side = np.sign(values - nearest * band)
    ties = side == 0
    side[ties] = rng.choice([-1.0, 1.0], size=int(ties.sum()))
    odd = nearest.astype(np.int64) & 1
    middles = np.where(np.arange(2)[:, None] == odd, nearest, nearest + side) * band
    tolerance = _TOLERANCE * band
    return np.clip(values, middles - tolerance, middles + tolerance)


def _orientations(luma: np.ndarray) -> Iterator[np.ndarray]:
    """The image as it is, then turned by 90, 180 and 270 degrees, then all four mirrored."""
    for mirrored in (luma, luma[:, ::-1]):
        for quarter_turns in range(4):
            yield np.rot90(mirrored, quarter_turns)


class _Reader:
    """Reads the hidden bytes region by region: the prefix first, then the payload."""

    def __init__(self, luma: np.ndarray, grid: _Grid, layout: _Layout, prefix_size: int):
        self._luma, self._grid, self._layout = luma, grid, layout
        self._prefix_size = prefix_size
        self._next = 0  # the first spot of the next region
        self.report: list[ecc.Report] = []

    def read(self, size: int) -> bytes:
        first = self._next == 0
        assert not first or size == self._prefix_size
        redundancy = PREFIX_REDUNDANCY if first else PAYLOAD_REDUNDANCY
        bits = 8 * ecc.encoded_size(size, redundancy)
        start, stop = self._next, self._next + SPOTS_PER_BIT * bits
        self._next = stop
        if stop > self._grid.spots:
            return b""
        spots = self._layout.spots(start, stop)
        band = BANDS[spots % len(FREQUENCIES)]
        carried = np.rint(self._grid.values(self._luma, spots) / band).astype(np.int64) & 1
        columns = self._layout.columns(start, stop)
        cells = np.arange(stop - start) // SPOTS_PER_BIT * stc.TYPES + columns
        parity = np.zeros(bits * stc.TYPES, dtype=np.int64)
        np.bitwise_xor.at(parity, cells, carried)
        stream = bits_to_bytes(stc.syndrome(stc.block_values(parity.reshape(bits, stc.TYPES))))
        try:
            data, report = ecc.recover(stream, size, redundancy)
        except ecc.Uncorrectable:
            # Nothing to be found in the prefix; in the payload, let decryption say it is damaged.
            return b"" if first else bytes(size)
        self.report.append(report)
        return data


def _check(
    carrier, layout: _Layout, prefix_size: int, payload_size: int, progress: Report = nothing
) -> None:
    """Re-save the result in memory at each of CHECK_QUALITIES, and read the message back."""
    rgb = carrier.rgb()
    for number, quality in enumerate(CHECK_QUALITIES, 1):
        encoded = io.BytesIO()
        Image.fromarray(rgb).save(encoded, format="JPEG", quality=quality)
        with Image.open(encoded) as resaved:
            luma = _luma(np.asarray(resaved))
        reader = _Reader(luma, _Grid.of(luma), layout, prefix_size)
        if len(reader.read(prefix_size)) != prefix_size or not reader.report:
            raise StegoError(_FAILED_CHECK)
        reader.read(payload_size)
        if len(reader.report) != 2:
            raise StegoError(_FAILED_CHECK)
        for report in reader.report:
            if any(_CHECK_MARGIN * e > c for e, c in zip(report.errors, report.correctable)):
                raise StegoError(_FAILED_CHECK)
        progress(number / len(CHECK_QUALITIES))


def _luma(picture: np.ndarray) -> np.ndarray:
    """The brightness of a whole decoded picture, (height, width, 3) colors or (height, width) gray."""
    return luma_of(picture, color=picture.ndim == 3)
