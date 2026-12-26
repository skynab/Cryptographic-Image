"""Sturdy layout 2: a sturdy message that survives the image being shrunk, as well as re-saved.

Most apps shrink large photos before they pass them on. Sturdy layout 1 (``stego.sturdy``)
measures its values in the photo's own 8x8 grid, so any resizing erases it. This layout measures
them on a small copy, which looks the same however the photo was shrunk on the way, as long as it
was no smaller than the size the sender picked (``SIZES``: 640, 960 or 1280 pixels on the longer
side). PLAN.md step 10a says how the settings below were chosen.

The small copy. The brightness of the picture as decoded (0.299 R + 0.587 G + 0.114 B, as float),
shrunk with Pillow's Lanczos filter so that its longer side is a quarter of the size picked (160,
240 or 320 pixels), and its shorter side in proportion, rounded to the nearest whole pixel
(``copy_size``). Its pixels are the *values*. They are local averages over many of the photo's
pixels, which every shrinking filter keeps, and re-saving the photo barely touches.

A unit carries one bit: ``VALUES_PER_UNIT`` (8) values, taken in a passphrase-dependent order
(``KeyedShuffle``) from its start, each counted plus or minus. The unit's *sum* (the values times
their signs, divided by the square root of 8) carries the bit by where it lies on a lattice of
spacing ``step``: at the unit's offset plus a whole number of steps it carries a 0, half a step
further a 1. Each unit's offset is its own share of a step, and the signs and offsets come from
the passphrase too (ChaCha20), so without it the lattice can't be found.

The bits. The same bytes as layout 1, with the same Reed-Solomon check bytes (``stego.ecc``): the
salt and header with as many check bytes as data bytes, the payload with half as many. Their bits
go into units in order, one bit each, the salt and header first. A short message uses only the
units it needs.

The step is chosen per photo: the smallest of ``STEPS`` (16 to 32 brightness levels) with which the
result passes the check before saving. Photos with fine texture (granite, gravel, film grain)
need a larger one, since some shrinking filters fold their texture into the small copy. The reader
tries each step.

Hiding. Each unit's sum is moved to the nearest lattice point that carries its bit. The reader sees
only the sums, so the change can be shared among a unit's values in any way: by how busy the
picture is around each of them (at the size picked; at most ``_BUSIEST`` times the photo's median),
and less where colors are clipped. The change to the small copy is enlarged to full size (Lanczos)
and added to the brightness; what enlarging, rounding and clipping leave over is measured through
the reader's own shrinking and corrected (``_PASSES`` times on the pixels, then once more on the
carrier itself). The safe limit keeps the total change in proportion to the bits times the step
squared: at most an eighth of the units at step 16, fewer at larger steps (``_room``).

Reading. For each size, the received picture is shrunk to the copy's size its own shape gives,
and the size a pixel the other way when an app's rounding could have made that one (only the
shorter side can differ). The copy is then tried turned and mirrored all eight ways (shrinking
commutes with turning, so the picture is shrunk only once per size), and with each step.

Sturdy layout 2: the sizes, the copy and how it is measured, the order, signs and offsets, the
steps, the lattice and the codes are part of the file format.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Iterator

import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from PIL import Image

from stego import ecc
from stego.crypto import TAG_SIZE
from stego.dct import luma_of
from stego.errors import CapacityError, DecryptionError, NotFoundError, StegoError
from stego.positions import KeyedShuffle, bits_to_bytes, bytes_to_bits
from stego.progress import Report, nothing, part
from stego.sturdy import PAYLOAD_REDUNDANCY, PREFIX_REDUNDANCY

SIZES = (640, 960, 1280)  # the smallest longer side a message survives, as the sender picks
COPY = 4  # the small copy's longer side is the size picked divided by this
VALUES_PER_UNIT = 8
STEPS = (16, 20, 24, 28, 32)  # in brightness levels, tried smallest first

# Not part of the format: only the sender uses these.
SHARE = 8  # at step 16, use at most 1/8 of the units
_BASE_STEP = 16
_PASSES = 3  # rounds of correcting what enlarging, rounding and clipping leave over, on the pixels
_BUSIEST = 4.0  # busyness counts as at most this many times the photo's median
_FLAT = 0.25  # how busy a value counts as at least
_CLIPPED_PENALTY = 4.0  # values over clipped colors get this many times less of the change
_CHECK_MARGIN = 2  # in the check, use at most 1/2 of each codeword's power to fix bytes
_ROUNDING = 0.15  # how far an app's rounding can move the copy's shorter side, in its pixels
_SIZE_SLACK = 8  # a received picture this much smaller than a size may still have been made for it
_KB = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32) / 4  # high-pass filter

_SMALLER_THAN = (
    "This image is smaller than {size:,} pixels on its longer side, so it can't be shrunk to that. "
    "Pick a smaller size."
)
_FAILED_CHECK = (
    "A message can't be hidden in this image so that it survives shrinking: in a test of what "
    "apps do, too much of it came back damaged, even with the strongest change this image allows. "
    "Try another photo, or a larger size."
)
_TOO_BIG_FOR_STEP = (
    "This message is too big to survive shrinking in this image. The image needs a stronger change "
    "than usual, and with it the safe limit is {limit:,} bytes. Use a shorter message, or a larger "
    "size."
)


def copy_size(width: int, height: int, size: int) -> tuple[int, int]:
    """(width, height) of the small copy for a picture of this size and a size picked."""
    longest = size // COPY
    if width >= height:
        return longest, max(1, int(height * longest / width + 0.5))
    return max(1, int(width * longest / height + 0.5)), longest


def problem(carrier, size: int) -> str | None:
    """Why a message that survives shrinking to ``size`` can't be hidden in this carrier."""
    if size not in SIZES:
        raise ValueError(f"The size must be one of {', '.join(map(str, SIZES))}.")
    if carrier.sturdy_note:
        return carrier.sturdy_note
    height, width = carrier.size
    if max(width, height) < size:
        return _SMALLER_THAN.format(size=size)
    return None


def capacity(carrier, size: int, *, prefix_size: int = 38, tag_size: int = 16, check: bool = True) -> int:
    """The largest message (after compression) that fits within the safe limit at step 16, 0 if
    none. A photo that needs a larger step holds less (``hide`` says so)."""
    if check and problem(carrier, size):
        return 0
    height, width = carrier.size
    return _limit(_count(width, height, size), _BASE_STEP, prefix_size, tag_size)


def _count(width: int, height: int, size: int) -> int:
    copy_width, copy_height = copy_size(width, height, size)
    return copy_width * copy_height


def _room(count: int, step: int) -> int:
    """The most units a message may use at ``step``."""
    return int(count / SHARE * (_BASE_STEP / step) ** 2) if step >= _BASE_STEP else count // SHARE


def _limit(count: int, step: int, prefix_size: int, tag_size: int) -> int:
    room = _room(count, step) // 8 - ecc.encoded_size(prefix_size, PREFIX_REDUNDANCY)
    return max(0, ecc.largest_fitting(room, PAYLOAD_REDUNDANCY) - tag_size) if room > 0 else 0


# --- Hiding -------------------------------------------------------------------------------------


def hide(
    carrier,
    packed: bytes,
    position_key: bytes,
    prefix_size: int,
    size: int,
    rng: np.random.Generator,
    progress: Report = nothing,
) -> tuple[int, int]:
    """Hide ``packed`` (a packed message whose first ``prefix_size`` bytes are the salt or one-time
    key and the header) so it survives shrinking to ``size``. Returns the number of values changed
    and the step used. ``progress`` hears how far along it is."""
    if (reason := problem(carrier, size)) is not None:
        raise StegoError(reason)
    rgb = carrier.rgb()
    luma = _luma(rgb)
    height, width = luma.shape
    dims = copy_size(width, height, size)
    count = dims[0] * dims[1]
    parts = [packed[:prefix_size], packed[prefix_size:]]
    bits = np.concatenate([bytes_to_bits(ecc.protect(p, r)) for p, r in zip(parts, _REDUNDANCIES)])
    if len(bits) > _room(count, _BASE_STEP):
        raise CapacityError("This message is too big to survive shrinking in this image.")
    layout = _Layout(position_key, count)
    units = layout.units(0, len(bits))
    sums = units.sums(_shrink(luma, dims))
    shares = _shares(rgb, luma, dims, size, units)
    progress(0.1)

    for number, step in enumerate(STEPS):
        report = part(progress, 0.1 + 0.9 * number / len(STEPS), 0.1 + 0.9 * (number + 1) / len(STEPS))
        payload, trial = parts[1], bits
        if len(bits) > _room(count, step):
            # The message is too big for this step. Try it with as much as would fit, to find out
            # whether this step works for the image and so what its limit is.
            limit = _limit(count, step, prefix_size, TAG_SIZE)
            if limit <= 0:
                continue
            payload = payload[: limit + TAG_SIZE]
            trial = np.concatenate([bits[: 8 * ecc.encoded_size(prefix_size, PREFIX_REDUNDANCY)],
                                    bytes_to_bits(ecc.protect(payload, PAYLOAD_REDUNDANCY))])
        n = len(trial)
        before = carrier.checkpoint()
        _move(carrier, rgb, dims, units.first(n), shares[:n], sums[:n], trial, step, rng, report)
        checking = part(report, 0.6, 1)
        if _passes_check(carrier.rgb(), layout, step, prefix_size, len(payload), size, dims, checking):
            if trial is bits:
                progress(1.0)
                return carrier.changed_since(before), step
            carrier.restore(before)
            raise CapacityError(_TOO_BIG_FOR_STEP.format(limit=limit))
        carrier.restore(before)
    raise StegoError(_FAILED_CHECK)


def _move(carrier, rgb, dims, units, shares, sums, bits, step, rng, report: Report = nothing) -> None:
    """Move each unit's sum to the lattice point nearest it that carries its bit, on the carrier."""
    height, width = rgb.shape[:2]
    carried = units.offsets * step + bits * (step / 2)
    targets = np.rint((sums - carried) / step) * step + carried
    carrier.add_luma(_simulated_change(rgb, dims, units, shares, targets, sums), rng)
    report(0.45)
    left = targets - units.sums(_shrink(_luma(carrier.rgb()), dims))
    carrier.add_luma(_enlarged(units.picture(left, shares, dims), (width, height)), rng)
    report(0.6)


def _simulated_change(rgb, dims, units, shares, targets, sums) -> np.ndarray:
    """The change to the full-size brightness that moves every unit's sum to its target, worked out
    on the pixels: the change to the small copy, enlarged, added, rounded and clipped, measured
    again through the reader's shrinking, and what is left over corrected ``_PASSES`` times."""
    height, width = rgb.shape[:2]
    small = np.zeros((dims[1], dims[0]), dtype=np.float32)
    wanted = targets - sums
    for _ in range(_PASSES + 1):
        small += units.picture(wanted, shares, dims)
        change = _enlarged(small, (width, height))
        marked = np.clip(np.rint(rgb + (change[..., None] if rgb.ndim == 3 else change)), 0, 255)
        wanted = targets - units.sums(_shrink(_luma(marked), dims))
    return change


def _shares(rgb, luma, dims, size, units) -> np.ndarray:
    """How much of its unit's change each value takes: (units, 8), each row summing to 1."""
    height, width = luma.shape
    at_size = _shrink(luma, _scaled(width, height, size))
    residual = np.abs(_high_pass(at_size))
    busy = np.asarray(Image.fromarray(residual, "F").resize(dims, Image.Resampling.BOX), dtype=np.float64)
    busy = np.maximum(busy, _FLAT)
    busy = np.minimum(busy, _BUSIEST * np.median(busy))
    extreme = (rgb == 0) | (rgb == 255)
    if extreme.ndim == 3:
        extreme = extreme.any(axis=2)
    mask = Image.fromarray(extreme.astype(np.uint8) * 255).resize(dims, Image.Resampling.BOX)
    busy = busy / np.where(np.asarray(mask) > 0, _CLIPPED_PENALTY, 1.0)
    weights = busy.reshape(-1)[units.values]
    return weights / weights.sum(axis=1, keepdims=True)


def _scaled(width: int, height: int, longest: int) -> tuple[int, int]:
    if width >= height:
        return longest, max(1, int(height * longest / width + 0.5))
    return max(1, int(width * longest / height + 0.5)), longest


def _high_pass(luma: np.ndarray) -> np.ndarray:
    height, width = luma.shape
    padded = np.pad(luma, 1, mode="symmetric")
    return sum(_KB[i, j] * padded[i : i + height, j : j + width] for i in range(3) for j in range(3))


# --- The check before saving: what apps do --------------------------------------------------------


def _pipelines(size: int, longest: int) -> list[tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    """The app pipelines step 10a found hardest, each from the result's decoded picture to what an
    app would deliver."""
    middle = min(round(size * 1.37), longest)
    second = min(round(size * 1.6), longest)
    return [
        ("re-saved", lambda picture: _jpeg(Image.fromarray(picture), 70)),
        ("box", lambda picture: _jpeg(_shrunk(picture, size, Image.Resampling.BOX), 70)),
        ("box, larger", lambda picture: _jpeg(_shrunk(picture, middle, Image.Resampling.BOX), 70)),
        ("bilinear", lambda picture: _jpeg(_shrunk(picture, size, Image.Resampling.BILINEAR), 70)),
        ("decoded at a reduced size", lambda picture: _jpeg(_drafted(picture, size), 70)),
        (
            "forwarded",
            lambda picture: _jpeg(
                _shrunk(_jpeg(_shrunk(picture, second, Image.Resampling.BICUBIC), 80), size,
                        Image.Resampling.BILINEAR),
                70,
            ),
        ),
    ]


def _shrunk(picture: np.ndarray, longest: int, how) -> Image.Image:
    image = Image.fromarray(picture)
    target = _scaled(*image.size, longest)
    return image if target == image.size or max(image.size) <= longest else image.resize(target, how)


def _jpeg(image: Image.Image, quality: int) -> np.ndarray:
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG", quality=quality)
    with Image.open(encoded) as again:
        return np.asarray(again.convert(image.mode))


def _drafted(picture: np.ndarray, longest: int) -> Image.Image:
    """Decoded from a JPEG at a reduced size (libjpeg's scaling, as many apps decode large photos),
    then shrunk the rest of the way with bicubic."""
    image = Image.fromarray(picture)
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG", quality=95)
    target = _scaled(*image.size, longest)
    with Image.open(encoded) as decoded:
        decoded.draft(image.mode, target)
        smaller = decoded.convert(image.mode)
    return smaller if smaller.size == target else smaller.resize(target, Image.Resampling.BICUBIC)


def _passes_check(
    picture, layout, step, prefix_size, payload_size, size, dims, progress: Report = nothing
) -> bool:
    """Whether the message reads back after each of ``_pipelines``, with at most half of each
    codeword's power to fix bytes used, in one of the ways the reader tries (``_copies``)."""
    height, width = picture.shape[:2]
    pipelines = _pipelines(size, max(width, height))
    for number, (_, pipeline) in enumerate(pipelines, 1):
        luma = _luma(pipeline(picture))
        if dims not in _candidates(luma.shape[1], luma.shape[0], size):
            return False
        copies = _copies(luma, dims)
        if not any(_reads_well(copy, layout, step, prefix_size, payload_size) for copy in copies):
            return False
        progress(number / len(pipelines))
    return True


def _reads_well(copy, layout, step, prefix_size, payload_size) -> bool:
    reader = _Reader(copy.reshape(-1), layout, step, prefix_size)
    if len(reader.read(prefix_size)) != prefix_size or not reader.report:
        return False
    reader.read(payload_size)
    if len(reader.report) != 2:
        return False
    return all(
        _CHECK_MARGIN * e <= c for report in reader.report for e, c in zip(report.errors, report.correctable)
    )


# --- Reading ------------------------------------------------------------------------------------


def reveal(carrier, position_key: bytes, prefix_size: int, open_message: Callable) -> bytes:
    """The message ``open_message(read)`` decrypts (``crypto.unpack_from`` or ``unpack_with``),
    trying every size, way of turning and step, first on the picture as it is, then as if its
    content ended a little short of an edge (``_TRIMS``). Raises NotFoundError if there is none,
    DecryptionError if it was found but too damaged in every way tried."""
    luma = _luma(carrier.rgb())
    height, width = luma.shape
    layouts: dict[int, _Layout] = {}
    found: NotFoundError | None = None
    damaged: DecryptionError | None = None
    for trimmed in (False, True):
        for size in SIZES:
            if max(width, height) < size - _SIZE_SLACK:
                continue
            for dims in _candidates(width, height, size):
                for turned in _turned_copies(luma, dims, size, trimmed):
                    layout = layouts.setdefault(turned.size, _Layout(position_key, turned.size))
                    values = np.ascontiguousarray(turned).reshape(-1)
                    for step in STEPS:
                        try:
                            return open_message(_Reader(values, layout, step, prefix_size).read)
                        except NotFoundError as error:
                            found = error
                        except DecryptionError as error:  # found, but damaged: another way may read it
                            damaged = error
    if damaged is not None:
        raise damaged
    if found is None:  # too small for any size: let decryption say there is nothing
        return open_message(lambda size: b"")
    raise found


# How far short of the right and bottom edges a picture's content may end, in pixels of the picture
# received. Decoding a JPEG at a reduced size (as many apps decode large photos) gives a whole
# number of pixels: a 2,138-pixel-wide photo decoded at a quarter is 535 pixels wide, but its
# content fills only 534.5, so once the app shrinks it on, the picture is stretched by part of a
# pixel. Trying the content ending a third and two thirds of a pixel short brings that within a
# sixth of a pixel, which the copy's values hardly notice.
_TRIMS = (1 / 3, 2 / 3)


def _copies(luma: np.ndarray, dims: tuple[int, int]) -> Iterator[np.ndarray]:
    """The small copy of ``luma`` at ``dims``: as it is, then as if the content ended short of the
    right and bottom edges by each of ``_TRIMS`` (in the sender's orientation)."""
    yield _shrink(luma, dims)
    height, width = luma.shape
    for right in (0, *_TRIMS):
        for bottom in (0, *_TRIMS):
            if right or bottom:
                yield _shrink(luma, dims, (0, 0, width - right, height - bottom))


def _turned_copies(luma, dims, size, trimmed: bool) -> Iterator[np.ndarray]:
    """The small copy in each of the eight ways the picture may have been turned. With
    ``trimmed``, each way as if the content ended short of what was the sender's right and bottom
    edges (``_TRIMS``), worked out on the picture shrunk to the size picked first, to save time."""
    if not trimmed:
        yield from _orientations(_shrink(luma, dims))
        return
    height, width = luma.shape
    base = luma
    if max(width, height) > size:  # trims are in received pixels; scale them with the picture
        base = _shrink(luma, _scaled(width, height, size))
    scale = base.shape[1] / width
    cache: dict[tuple[float, float, float, float], np.ndarray] = {}
    for number, turn in enumerate(_TURNS):
        for right in (0, *_TRIMS):
            for bottom in (0, *_TRIMS):
                if not (right or bottom):
                    continue
                box = _box(base.shape, number, right * scale, bottom * scale)
                if box not in cache:
                    cache[box] = _shrink(base, dims, box)
                yield turn(cache[box])


# The eight ways of turning, as functions of the received copy giving the sender's, in the order
# ``_orientations`` uses: as it is, turned by 90, 180, 270 degrees, then the same mirrored.
def _turn(quarter_turns: int, mirrored: bool) -> Callable[[np.ndarray], np.ndarray]:
    return lambda copy: np.rot90(copy[:, ::-1] if mirrored else copy, quarter_turns)


_TURNS = [_turn(q, m) for m in (False, True) for q in range(4)]


def _box(shape, number: int, right: float, bottom: float) -> tuple[float, float, float, float]:
    """The part of the received picture (left, top, right, bottom) that held the sender's picture
    if its content ended ``right`` and ``bottom`` short of the sender's right and bottom edges,
    for way of turning ``number`` (``_TURNS``)."""
    height, width = shape
    # Which edges of the received picture became the sender's right and bottom edges: found by
    # turning pictures of the received coordinates (0 or 1, the first or last row and column).
    rows, columns = np.mgrid[0:2, 0:2]
    turned_rows, turned_columns = _TURNS[number](rows), _TURNS[number](columns)
    trims = {"left": 0.0, "top": 0.0, "right": 0.0, "bottom": 0.0}
    for amount, edge in ((right, (slice(None), -1)), (bottom, (-1, slice(None)))):
        edge_rows, edge_columns = turned_rows[edge], turned_columns[edge]
        if np.all(edge_columns == 1):
            trims["right"] += amount
        elif np.all(edge_columns == 0):
            trims["left"] += amount
        elif np.all(edge_rows == 1):
            trims["bottom"] += amount
        else:
            trims["top"] += amount
    return (trims["left"], trims["top"], width - trims["right"], height - trims["bottom"])


def _candidates(width: int, height: int, size: int) -> list[tuple[int, int]]:
    """The copy sizes the sender may have used for a picture received at this size: the one its
    shape gives, and the shorter side a pixel either way when an app's rounding could have made
    the difference."""
    longest = size // COPY
    short, long = (height, width) if width >= height else (width, height)
    exact = short * longest / long
    sides = sorted({max(1, int(exact + d + 0.5)) for d in (-_ROUNDING, 0, _ROUNDING)})
    return [(longest, side) if width >= height else (side, longest) for side in sides]


def _orientations(copy: np.ndarray) -> Iterator[np.ndarray]:
    """The copy as it is, then turned by 90, 180 and 270 degrees, then all four mirrored."""
    for turn in _TURNS:
        yield turn(copy)


class _Reader:
    """Reads the hidden bytes region by region: the prefix first, then the payload."""

    def __init__(self, values: np.ndarray, layout: _Layout, step: int, prefix_size: int):
        self._values, self._layout, self._step = values, layout, step
        self._prefix_size = prefix_size
        self._next = 0  # the first unit of the next region
        self.report: list[ecc.Report] = []

    def read(self, size: int) -> bytes:
        first = self._next == 0
        assert not first or size == self._prefix_size
        redundancy = PREFIX_REDUNDANCY if first else PAYLOAD_REDUNDANCY
        bits = 8 * ecc.encoded_size(size, redundancy)
        start, stop = self._next, self._next + bits
        self._next = stop
        if stop > self._layout.count // VALUES_PER_UNIT:
            return b""
        units = self._layout.units(start, stop)
        sums = units.sums(self._values)
        carried = np.rint((sums - units.offsets * self._step) / (self._step / 2)).astype(np.int64) & 1
        try:
            data, report = ecc.recover(bits_to_bytes(carried.astype(np.uint8)), size, redundancy)
        except ecc.Uncorrectable:
            # Nothing to be found in the prefix; in the payload, let decryption say it is damaged.
            return b"" if first else bytes(size)
        self.report.append(report)
        return data


# --- The layout: which values, signs and offsets -------------------------------------------------


class _Units:
    """Some consecutive units: their values (n, 8), signs (n, 8) and offsets (n,), a share of a step."""

    def __init__(self, values: np.ndarray, signs: np.ndarray, offsets: np.ndarray):
        self.values, self.signs, self.offsets = values, signs, offsets

    def first(self, n: int) -> _Units:
        return _Units(self.values[:n], self.signs[:n], self.offsets[:n])

    def sums(self, copy: np.ndarray) -> np.ndarray:
        flat = copy.reshape(-1).astype(np.float64)
        return (flat[self.values] * self.signs).sum(axis=1) / np.sqrt(VALUES_PER_UNIT)

    def picture(self, wanted: np.ndarray, shares: np.ndarray, dims: tuple[int, int]) -> np.ndarray:
        """The change to the copy that moves each unit's sum by ``wanted``: value i of a unit moves
        by its sign times its share times ``wanted`` times the square root of 8."""
        delta = np.zeros(dims[0] * dims[1])
        np.add.at(delta, self.values, self.signs * shares * (wanted[:, None] * np.sqrt(VALUES_PER_UNIT)))
        return delta.reshape(dims[1], dims[0]).astype(np.float32)


class _Layout:
    """Which values each unit takes, in which order, with which signs and offsets, for one
    passphrase and copy size."""

    def __init__(self, position_key: bytes, count: int):
        self.count = count
        order = hashlib.blake2b(b"sturdy layout 2 order", key=position_key, digest_size=32).digest()
        self._shuffle = KeyedShuffle(order, count)
        self._key = hashlib.blake2b(b"sturdy layout 2 lattice", key=position_key, digest_size=32).digest()
        self._made: dict[tuple[int, int], _Units] = {}  # the reader asks for the same ones often

    def units(self, start: int, stop: int) -> _Units:
        if (start, stop) not in self._made:
            self._made[start, stop] = self._units(start, stop)
        return self._made[start, stop]

    def _units(self, start: int, stop: int) -> _Units:
        taken = self._shuffle.take(start * VALUES_PER_UNIT, stop * VALUES_PER_UNIT)
        values = taken.reshape(-1, VALUES_PER_UNIT)
        # Three bytes per unit: one for its 8 signs (a set bit is minus), two for its offset.
        encryptor = Cipher(algorithms.ChaCha20(self._key, bytes(16)), mode=None).encryptor()
        stream = np.frombuffer(encryptor.update(bytes(3 * stop))[3 * start :], dtype=np.uint8).reshape(-1, 3)
        signs = 1.0 - 2.0 * np.unpackbits(stream[:, :1], axis=1)
        offsets = (stream[:, 1].astype(np.float64) * 256 + stream[:, 2]) / 65536
        return _Units(values, signs, offsets)


_REDUNDANCIES = (PREFIX_REDUNDANCY, PAYLOAD_REDUNDANCY)


def _luma(picture: np.ndarray) -> np.ndarray:
    """The brightness of a whole decoded picture, float32."""
    return luma_of(picture, color=picture.ndim == 3)


def _shrink(luma: np.ndarray, dims: tuple[int, int], box=None) -> np.ndarray:
    """Brightness (float32) shrunk to ``dims`` (width, height) with Lanczos: the small copy. With
    ``box`` (left, top, right, bottom), of that part of it."""
    image = Image.fromarray(np.ascontiguousarray(luma, dtype=np.float32), "F")
    return np.asarray(image.resize(dims, Image.Resampling.LANCZOS, box=box))


def _enlarged(small: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A change to the small copy, enlarged to the full picture (width, height) with Lanczos."""
    return np.asarray(Image.fromarray(small, "F").resize(size, Image.Resampling.LANCZOS))
