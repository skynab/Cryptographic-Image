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

Images made with layout 1 (before syndrome-trellis codes) are still read: ``stego.legacy``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from stego import legacy, stc
from stego.carriers import Carrier
from stego.crypto import (
    DEFAULT_KDF,
    HEADER_SIZE,
    OVERHEAD,
    SALT_SIZE,
    KdfParams,
    derive_position_key,
    pack,
    packed_size,
    unpack_from,
)
from stego.errors import CapacityError, NotFoundError
from stego.positions import KeyedShuffle, bits_to_bytes, bytes_to_bits

PREFIX_SIZE = SALT_SIZE + HEADER_SIZE  # the part read before the payload's size is known
PREFIX_BITS = 8 * PREFIX_SIZE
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


def safe_capacity(carrier: Carrier) -> int:
    """The largest message (after compression) that fits within the carrier's safe limit."""
    by_safety = int(carrier.usable_count * carrier.safe_rate) // 8
    spots = carrier.spot_count
    prefix_spots = spots // HEADER_SHARE
    if prefix_spots < SPOTS_PER_BIT * PREFIX_BITS:
        return 0
    by_room = PREFIX_SIZE + (spots - prefix_spots) // SPOTS_PER_BIT // 8
    return max(0, min(by_safety, by_room) - OVERHEAD)


def check_fits(carrier: Carrier, message: bytes) -> None:
    needed = packed_size(message) - OVERHEAD
    if needed > safe_capacity(carrier):
        raise CapacityError(
            f"This message is too big for this image. After compression it needs {needed:,} bytes, "
            f"but the image can safely hide {safe_capacity(carrier):,}. "
            "Use a larger image or a shorter message."
        )


def hide(
    carrier: Carrier,
    message: bytes,
    passphrase: str,
    *,
    params: KdfParams = DEFAULT_KDF,
    rng: np.random.Generator | None = None,
) -> HideResult:
    check_fits(carrier, message)
    packed = pack(message, passphrase, params=params)
    shuffle = _shuffle(derive_position_key(passphrase, params), carrier.spot_count)
    size = shuffle.range_size
    regions = [prefix_region(size), payload_region(size, 8 * (len(packed) - PREFIX_SIZE))]
    bits = bytes_to_bits(packed)
    parts = [bits[:PREFIX_BITS], bits[PREFIX_BITS:]]

    lsbs, costs = carrier.lsbs(), carrier.costs()
    try:
        spots = _plan(lsbs, costs, shuffle, regions, parts, _candidate_share(regions, shuffle))
    except stc.Unsolvable:  # some block had no candidates at all; look at every spot instead
        try:
            spots = _plan(lsbs, costs, shuffle, regions, parts, 1.0)
        except stc.Unsolvable:
            raise CapacityError("The message can't be hidden in this image. Try another image.") from None
    changed = carrier.change(spots, rng or np.random.default_rng())
    return HideResult(hidden_bytes=len(packed), values_changed=changed)


def reveal(carrier: Carrier, passphrase: str, *, params: KdfParams = DEFAULT_KDF) -> bytes:
    position_key = derive_position_key(passphrase, params)
    lsbs = carrier.lsbs()
    reader = _Reader(lsbs, _shuffle(position_key, len(lsbs)))
    try:
        return unpack_from(reader.read, passphrase, params=params)
    except NotFoundError:
        pass
    # Made with layout 1, made for another passphrase, or not hiding anything at all.
    return legacy.reveal(lsbs, carrier.legacy_spots(), position_key, passphrase, params)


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


def prefix_region(range_size: int) -> Region:
    return Region(0, PREFIX_BITS, (range_size // HEADER_SHARE) // PREFIX_BITS)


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
) -> np.ndarray:
    """The spots to change so that each region hides its part of the bits."""
    count = int(np.ceil(share * len(costs)))
    if count >= len(costs):
        candidate = np.ones(len(costs), dtype=bool)
    else:
        candidate = costs <= np.partition(costs, count - 1)[count - 1]
    spots = np.flatnonzero(candidate | (lsbs == 1))
    positions = shuffle.scatter(spots)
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
    flips = stc.solve_together(problems)
    return np.concatenate([winner[flip.reshape(-1)] for winner, flip in zip(winners, flips)])


def _parity(cells: np.ndarray, size: int) -> np.ndarray:
    """For each cell, whether an odd number of the given spots fall in it."""
    return np.bincount(cells[cells >= 0], minlength=size) & 1


class _Reader:
    """Reads the hidden bytes region by region: the prefix first, then the payload."""

    def __init__(self, lsbs: np.ndarray, shuffle: KeyedShuffle):
        self._range_size = shuffle.range_size
        self._positions = shuffle.scatter(np.flatnonzero(lsbs))  # only spots holding a 1 count
        self._prefix_done = False

    def read(self, size: int) -> bytes:
        if not self._prefix_done:
            assert size == PREFIX_SIZE
            region = prefix_region(self._range_size)
            self._prefix_done = True
        else:
            region = payload_region(self._range_size, 8 * size)
        if not region.usable:
            return b""
        size_in_cells = region.blocks * stc.TYPES
        parity = _parity(region.cells(self._positions), size_in_cells)
        values = stc.block_values(parity.reshape(region.blocks, stc.TYPES))
        return bits_to_bytes(stc.syndrome(values))
