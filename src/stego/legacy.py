"""Reading images made with hiding layout 1 (this tool before syndrome-trellis codes).

Layout 1 hid the bytes with Hamming codes (``stego.matrix``) in the busy spots each carrier picked
by its old rules (``Carrier.legacy_spots``), taken in the order of ``KeyedShuffle``. The shuffled
spots were split into two consecutive regions:

1. the salt and header, a fixed 38 bytes, which may use up to 1/8 of the spots. Its code (p)
   depends only on the number of spots;
2. the payload, which uses all the remaining spots. Its code depends on its size, which the header
   gives.

Each region used the largest code that fit in it. Images are no longer made this way, but the
ones that exist stay readable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stego import matrix
from stego.crypto import HEADER_SIZE, SALT_SIZE, KdfParams, unpack_from
from stego.positions import KeyedShuffle, bits_to_bytes

PREFIX_SIZE = SALT_SIZE + HEADER_SIZE
HEADER_SHARE = 8


def reveal(
    lsbs: np.ndarray, spots: np.ndarray, position_key: bytes, passphrase: str, params: KdfParams
) -> bytes:
    """The message hidden with layout 1. ``lsbs`` are every spot's lowest bits, and ``spots`` the
    spots layout 1 used, in its order, as indices into ``lsbs``."""
    shuffle = KeyedShuffle(position_key, len(spots))
    return unpack_from(_SpotReader(lsbs, spots, shuffle).read, passphrase, params=params)


@dataclass(frozen=True)
class Region:
    p: int  # Hamming code parameter: p bits per group of 2^p - 1 spots
    start: int  # first shuffled position
    stop: int  # one past the last


class Layout:
    """Hands out consecutive regions of shuffled spots: the first for the prefix, then the payload."""

    def __init__(self, spot_count: int):
        self._spot_count = spot_count
        self._next = 0
        self._first = True

    def next_region(self, bits: int) -> Region | None:
        remaining = self._spot_count - self._next
        if self._first:
            remaining = min(remaining, max(bits, self._spot_count // HEADER_SHARE))
            self._first = False
        p = matrix.choose_p(bits, remaining)
        if p == 0:
            return None
        start, self._next = self._next, self._next + matrix.spots_needed(bits, p)
        return Region(p, start, self._next)


class _SpotReader:
    """Reads hidden bytes region by region, following the same layout as hiding did."""

    def __init__(self, lsbs: np.ndarray, spots: np.ndarray, shuffle: KeyedShuffle):
        self._lsbs = lsbs
        self._spots = spots
        self._shuffle = shuffle
        self._layout = Layout(len(shuffle))

    def read(self, size: int) -> bytes:
        region = self._layout.next_region(8 * size)
        if region is None:
            return b""
        shuffled = self._shuffle.take(region.start, region.stop)
        lsbs = self._lsbs[self._spots[shuffled]].reshape(-1, matrix.group_size(region.p))
        return bits_to_bytes(matrix.extract(lsbs, region.p, 8 * size))
