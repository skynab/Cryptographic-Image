"""Hiding a message in a carrier image and getting it back.

Hiding: encrypt the message (``crypto.pack``), then hide the bytes with a syndrome-trellis code
(``stego.stc``). Of all the ways to hide them, it picks the changes with the lowest total cost, and
the carrier says what each change would cost: little in busy texture, a lot in smooth areas
(``stego.costs``). The receiver needs only the image and the passphrase, never the costs.

Hiding layout 2. Every value that could carry data is a spot. The passphrase's position key gives
each spot a position, scattered pseudo-randomly over a range of up to four times the number of
spots (``KeyedShuffle.scatter``). The range is split into two regions:

1. the salt and header, a fixed 38 bytes, in the first eighth of the range. The receiver can find
   and decode it knowing only the image and the passphrase;
2. the payload, in the rest of the range. How it is cut up depends on its size, which the receiver
   learns from the header.

Each region is cut into equal blocks of consecutive positions, one block per hidden bit, so every
bit has spots from all over the image to choose from. Each spot's column value (``stego.stc``) is
the 32 column values in turn, by its place in its block. Positions left over at the end of a
region, and empty positions, carry nothing.

Public-key mode (``hide_for``, ``reveal_with``) is the same, except that the position key comes
from the recipient's public key and the first region holds the one-time key and header (54 bytes).

Images made with layout 1 (before syndrome-trellis codes) are still read: ``stego.legacy``.

Sturdy mode (``sturdy=True``) hides the same packed bytes in a coarser way that survives the image
being re-saved: ``stego.sturdy``. With ``survives=`` one of ``shrinking.SIZES``, it also survives
being shrunk to as small as that: sturdy layout 2, ``stego.shrinking``. Reading tries normal mode
first, then sturdy layout 1, then sturdy layout 2.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from stego import legacy, shrinking, stc
from stego import sturdy as sturdy_mode
from stego.carriers import Carrier
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from stego.crypto import (
    DEFAULT_KDF,
    HEADER_SIZE,
    KEY_OVERHEAD,
    KEY_SIZE,
    OVERHEAD,
    SALT_SIZE,
    TAG_SIZE,
    KdfParams,
    derive_position_key,
    key_position_key,
    pack,
    pack_for,
    packed_size,
    unpack_from,
    unpack_with,
)
from stego.errors import CapacityError, NotFoundError, UnsupportedImageError
from stego.progress import Report, nothing, part
from stego.positions import KeyedShuffle, bits_to_bytes, bytes_to_bits

PREFIX_SIZE = SALT_SIZE + HEADER_SIZE  # the part read before the payload's size is known
PREFIX_BITS = 8 * PREFIX_SIZE
KEY_PREFIX_SIZE = KEY_SIZE + HEADER_SIZE  # the same in public-key mode
HEADER_SHARE = 8  # the prefix gets the first 1/8 of the range
SPOTS_PER_BIT = 4  # at least this many spots for each hidden bit, on average

# The sender only looks at the cheapest spots, enough for about this many in each (block, column
# value) pair, plus every spot whose lowest bit is 1 (they decide what the image hides already).
# This is not part of the format: the receiver reads the same bits whatever the sender looks at.
_CANDIDATES_PER_CELL = 12


@dataclass(frozen=True)
class HideResult:
    hidden_bytes: int  # bytes written into the image, after compression and encryption
    values_changed: int  # spots whose value actually had to change
    sturdy: bool = False  # hidden in sturdy mode, where values change by more than one
    survives: int | None = None  # the size it survives being shrunk to (sturdy layout 2)
    step: int | None = None  # how strong sturdy layout 2's change had to be (``shrinking.STEPS``)


def safe_capacity(
    carrier: Carrier, *, for_key: bool = False, sturdy: bool = False, survives: int | None = None
) -> int:
    """The largest message (after compression) that fits within the carrier's safe limit,
    hidden with a passphrase, or for a public key if ``for_key`` (16 bytes less). With ``sturdy``,
    the limit for sturdy mode (0 if it can't be used, ``sturdy_problem`` says why); with
    ``survives`` too, for a sturdy message that survives shrinking to that size (a photo that
    needs a stronger change holds less, which hiding then says)."""
    prefix = KEY_PREFIX_SIZE if for_key else PREFIX_SIZE
    if survives is not None:
        return shrinking.capacity(carrier, survives, prefix_size=prefix, tag_size=TAG_SIZE)
    if sturdy:
        return sturdy_mode.capacity(carrier, prefix_size=prefix, tag_size=TAG_SIZE)
    prefix, overhead = (KEY_PREFIX_SIZE, KEY_OVERHEAD) if for_key else (PREFIX_SIZE, OVERHEAD)
    by_safety = int(carrier.usable_count * carrier.safe_rate) // 8
    spots = carrier.spot_count
    prefix_spots = spots // HEADER_SHARE
    if prefix_spots < SPOTS_PER_BIT * 8 * prefix:
        return 0
    by_room = prefix + (spots - prefix_spots) // SPOTS_PER_BIT // 8
    return max(0, min(by_safety, by_room) - overhead)


def sturdy_problem(carrier: Carrier, survives: int | None = None) -> str | None:
    """Why sturdy mode (that survives shrinking to ``survives``, if given) can't be used with this
    image, if it can't."""
    if survives is not None:
        return shrinking.problem(carrier, survives)
    return sturdy_mode.problem(carrier)


def check_fits(
    carrier: Carrier,
    message: bytes,
    *,
    for_key: bool = False,
    sturdy: bool = False,
    survives: int | None = None,
) -> None:
    sturdy = sturdy or survives is not None
    if sturdy and (reason := sturdy_problem(carrier, survives)):
        raise UnsupportedImageError(reason)
    needed = packed_size(message, for_key=for_key) - (KEY_OVERHEAD if for_key else OVERHEAD)
    limit = safe_capacity(carrier, for_key=for_key, sturdy=sturdy, survives=survives)
    if sturdy and needed > limit:
        raise CapacityError(
            f"This message is too big for sturdy mode in this image. After compression it needs "
            f"{needed:,} bytes, but the image can hold {limit:,} in sturdy mode. "
            "Use a larger image, a shorter message, or normal mode."
        )
    if needed > limit:
        raise CapacityError(
            f"This message is too big for this image. After compression it needs {needed:,} bytes, "
            f"but the image can safely hide {limit:,}. "
            "Use a larger image or a shorter message."
        )


def hide(
    carrier: Carrier,
    message: bytes,
    passphrase: str,
    *,
    params: KdfParams = DEFAULT_KDF,
    rng: np.random.Generator | None = None,
    sturdy: bool = False,
    survives: int | None = None,
    progress: Report = nothing,
) -> HideResult:
    """Hide ``message`` with ``passphrase``. ``progress`` hears how far along it is (0 to 1).
    With ``survives``, in sturdy mode so that it survives shrinking to that size too."""
    check_fits(carrier, message, sturdy=sturdy, survives=survives)
    packed = pack(message, passphrase, params=params)
    position_key = derive_position_key(passphrase, params)
    return _hide(carrier, packed, position_key, PREFIX_SIZE, rng, sturdy, progress, survives)


def hide_for(
    carrier: Carrier,
    message: bytes,
    recipient: bytes,
    *,
    rng: np.random.Generator | None = None,
    sturdy: bool = False,
    survives: int | None = None,
    progress: Report = nothing,
) -> HideResult:
    """Hide ``message`` for whoever holds the private key of the public key ``recipient``."""
    check_fits(carrier, message, for_key=True, sturdy=sturdy, survives=survives)
    packed = pack_for(message, recipient)
    key = key_position_key(recipient)
    return _hide(carrier, packed, key, KEY_PREFIX_SIZE, rng, sturdy, progress, survives)


def _hide(
    carrier: Carrier,
    packed: bytes,
    position_key: bytes,
    prefix_size: int,
    rng,
    sturdy: bool = False,
    progress: Report = nothing,
    survives: int | None = None,
) -> HideResult:
    progress(0.02)  # encrypted; the shares below come from timing large photos
    rng = rng or np.random.default_rng()
    if survives is not None:
        changed, step = shrinking.hide(
            carrier, packed, position_key, prefix_size, survives, rng, part(progress, 0.02, 1)
        )
        return HideResult(len(packed), changed, sturdy=True, survives=survives, step=step)
    if sturdy:
        changed = sturdy_mode.hide(carrier, packed, position_key, prefix_size, rng, part(progress, 0.02, 1))
        return HideResult(hidden_bytes=len(packed), values_changed=changed, sturdy=True)
    shuffle = _shuffle(position_key, carrier.spot_count)
    size = shuffle.range_size
    payload_bits = 8 * (len(packed) - prefix_size)
    regions = [prefix_region(size, 8 * prefix_size), payload_region(size, payload_bits)]
    bits = bytes_to_bits(packed)
    parts = [bits[: 8 * prefix_size], bits[8 * prefix_size :]]

    lsbs, costs = carrier.lsbs(), carrier.costs()
    progress(0.07)
    planning = part(progress, 0.07, 0.99)
    try:
        spots = _plan(lsbs, costs, shuffle, regions, parts, _candidate_share(regions, shuffle), planning)
    except stc.Unsolvable:  # some block had no candidates at all; look at every spot instead
        try:
            spots = _plan(lsbs, costs, shuffle, regions, parts, 1.0, planning)
        except stc.Unsolvable:
            raise CapacityError("The message can't be hidden in this image. Try another image.") from None
    changed = carrier.change(spots, rng)
    progress(1.0)
    return HideResult(hidden_bytes=len(packed), values_changed=changed)


def reveal(carrier: Carrier, passphrase: str, *, params: KdfParams = DEFAULT_KDF) -> bytes:
    position_key = derive_position_key(passphrase, params)
    lsbs = carrier.lsbs()
    reader = _Reader(lsbs, _shuffle(position_key, len(lsbs)), PREFIX_SIZE)
    try:
        return unpack_from(reader.read, passphrase, params=params)
    except NotFoundError:
        pass
    try:
        return legacy.reveal(lsbs, carrier.legacy_spots(), position_key, passphrase, params)
    except NotFoundError:
        pass
    # Sturdy mode, made for another passphrase, or not hiding anything at all.
    return _reveal_sturdy(
        carrier, position_key, PREFIX_SIZE, lambda read: unpack_from(read, passphrase, params=params)
    )


def reveal_with(carrier: Carrier, private_key: X25519PrivateKey) -> bytes:
    """The message hidden for this private key's public key."""
    public = private_key.public_key().public_bytes_raw()
    lsbs = carrier.lsbs()
    reader = _Reader(lsbs, _shuffle(key_position_key(public), len(lsbs)), KEY_PREFIX_SIZE)
    try:
        return unpack_with(reader.read, private_key)
    except NotFoundError:
        pass
    return _reveal_sturdy(
        carrier, key_position_key(public), KEY_PREFIX_SIZE, lambda read: unpack_with(read, private_key)
    )


def _reveal_sturdy(carrier: Carrier, position_key: bytes, prefix_size: int, open_message) -> bytes:
    """Sturdy layout 1, then sturdy layout 2."""
    try:
        return sturdy_mode.reveal(carrier, position_key, prefix_size, open_message)
    except NotFoundError:
        pass
    return shrinking.reveal(carrier, position_key, prefix_size, open_message)


@dataclass(frozen=True)
class Region:
    start: int  # first position
    blocks: int  # one per hidden bit
    width: int  # positions per block

    @property
    def usable(self) -> bool:
        return self.blocks > 0 and self.width > 0

    def cells(self, positions: np.ndarray) -> np.ndarray:
        """Each position's (block, column value) pair as block * 32 + type, or -1 if outside."""
        cells = np.full(len(positions), -1, dtype=np.int64)
        stop = self.start + self.blocks * self.width
        inside = np.flatnonzero((positions >= self.start) & (positions < stop))
        block, place = np.divmod(positions[inside] - self.start, max(self.width, 1))
        cells[inside] = block * stc.TYPES + place % stc.TYPES
        return cells


def prefix_region(range_size: int, bits: int = PREFIX_BITS) -> Region:
    return Region(0, bits, (range_size // HEADER_SHARE) // bits)


def payload_region(range_size: int, bits: int) -> Region:
    start = range_size // HEADER_SHARE
    return Region(start, bits, (range_size - start) // bits if bits else 0)


def _shuffle(position_key: bytes, spot_count: int) -> KeyedShuffle:
    # Its own key, so layout 2 never shares a shuffle with layout 1.
    key = hashlib.blake2b(b"hiding layout 2", key=position_key, digest_size=32).digest()
    return KeyedShuffle(key, spot_count)


def _candidate_share(regions: list[Region], shuffle: KeyedShuffle) -> float:
    """The share of spots, cheapest first, the sender needs to look at."""
    filled = len(shuffle) / shuffle.range_size  # share of positions that hold a spot
    per_cell = [region.width / stc.TYPES * filled for region in regions]  # spots per cell
    return min(1.0, max(_CANDIDATES_PER_CELL / spots for spots in per_cell))


def _plan(
    lsbs: np.ndarray,
    costs: np.ndarray,
    shuffle: KeyedShuffle,
    regions: list[Region],
    parts: list[np.ndarray],
    share: float,
    progress: Report = nothing,
) -> np.ndarray:
    """The spots to change so that each region hides its part of the bits."""
    count = int(np.ceil(share * len(costs)))
    if count >= len(costs):
        candidate = np.ones(len(costs), dtype=bool)
    else:
        candidate = costs <= np.partition(costs, count - 1)[count - 1]
    spots = np.flatnonzero(candidate | (lsbs == 1))
    positions = shuffle.scatter(spots)
    progress(0.25)
    odd = lsbs[spots] == 1
    spot_costs = costs[spots]
    is_candidate = candidate[spots]

    problems, winners = [], []
    for region, bits in zip(regions, parts):
        cells = region.cells(positions)
        size = region.blocks * stc.TYPES
        values = stc.block_values(_parity(cells[odd], size).reshape(region.blocks, stc.TYPES))

        here = is_candidate & (cells >= 0)
        cheapest = np.full(size, np.inf, dtype=spot_costs.dtype)  # the same type keeps .at fast
        np.minimum.at(cheapest, cells[here], spot_costs[here])
        winner = np.full(size, -1, dtype=np.int64)
        wins = here & (spot_costs == cheapest[np.maximum(cells, 0)])
        winner[cells[wins]] = spots[wins]

        problems.append((cheapest.reshape(region.blocks, stc.TYPES), bits ^ stc.syndrome(values)))
        winners.append(winner)
    progress(0.58)
    flips = stc.solve_together(problems, part(progress, 0.58, 1))
    return np.concatenate([winner[flip.reshape(-1)] for winner, flip in zip(winners, flips)])


def _parity(cells: np.ndarray, size: int) -> np.ndarray:
    """For each cell, whether an odd number of the given spots fall in it."""
    return np.bincount(cells[cells >= 0], minlength=size) & 1


class _Reader:
    """Reads the hidden bytes region by region: the prefix first, then the payload."""

    def __init__(self, lsbs: np.ndarray, shuffle: KeyedShuffle, prefix_size: int):
        self._range_size = shuffle.range_size
        self._positions = shuffle.scatter(np.flatnonzero(lsbs))  # only spots holding a 1 count
        self._prefix_size = prefix_size
        self._prefix_done = False

    def read(self, size: int) -> bytes:
        if not self._prefix_done:
            assert size == self._prefix_size
            region = prefix_region(self._range_size, 8 * size)
            self._prefix_done = True
        else:
            region = payload_region(self._range_size, 8 * size)
        if not region.usable:
            return b""
        size_in_cells = region.blocks * stc.TYPES
        parity = _parity(region.cells(self._positions), size_in_cells)
        values = stc.block_values(parity.reshape(region.blocks, stc.TYPES))
        return bits_to_bytes(stc.syndrome(values))
