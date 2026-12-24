"""Hiding a message in a carrier image and getting it back.

Hiding: encrypt the message (``crypto.pack``) and hide the bytes in the passphrase's shuffled
order of spots, using matrix embedding (``stego.matrix``) so that few spots change.

The shuffled spots are split into two consecutive regions:

1. the salt and header, a fixed 38 bytes, which may use up to 1/8 of the spots. Its code (p)
   depends only on the number of spots, so the receiver can find and decode it knowing only the
   image and the passphrase;
2. the payload, which uses all the remaining spots. Its code depends on its size, which the
   receiver learns from the header.

Each region uses the largest code that fits in it, so a message is always spread over the whole
image and needs as few changes as possible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stego import matrix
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
from stego.errors import CapacityError
from stego.positions import KeyedShuffle, bits_to_bytes, bytes_to_bits

PREFIX_SIZE = SALT_SIZE + HEADER_SIZE  # the part read before the payload's size is known
HEADER_SHARE = 8  # the prefix may use up to 1/8 of the spots


@dataclass(frozen=True)
class HideResult:
    hidden_bytes: int  # bytes written into the image, after compression and encryption
    values_changed: int  # spots whose value actually had to change


def safe_capacity(carrier: Carrier) -> int:
    """The largest message (after compression) that fits within the carrier's safe limit."""
    by_safety = int(carrier.usable_count * carrier.safe_rate) // 8
    layout = _Layout(carrier.slot_count)
    prefix = layout.next_region(8 * PREFIX_SIZE)
    if prefix is None:
        return 0
    by_room = PREFIX_SIZE + (carrier.slot_count - prefix.stop) // 8  # payload at one bit per spot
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
    shuffle = KeyedShuffle(derive_position_key(passphrase, params), carrier.slot_count)
    layout = _Layout(carrier.slot_count)
    rng = rng or np.random.default_rng()
    changed = sum(
        _write(carrier, shuffle, layout, part, rng) for part in (packed[:PREFIX_SIZE], packed[PREFIX_SIZE:])
    )
    return HideResult(hidden_bytes=len(packed), values_changed=changed)


def reveal(carrier: Carrier, passphrase: str, *, params: KdfParams = DEFAULT_KDF) -> bytes:
    shuffle = KeyedShuffle(derive_position_key(passphrase, params), carrier.slot_count)
    return unpack_from(_SpotReader(carrier, shuffle).read, passphrase, params=params)


@dataclass(frozen=True)
class _Region:
    p: int  # Hamming code parameter: p bits per group of 2^p - 1 spots
    start: int  # first shuffled position
    stop: int  # one past the last


class _Layout:
    """Hands out consecutive regions of shuffled spots: the first for the prefix, then the payload."""

    def __init__(self, spot_count: int):
        self._spot_count = spot_count
        self._next = 0
        self._first = True

    def next_region(self, bits: int) -> _Region | None:
        remaining = self._spot_count - self._next
        if self._first:
            remaining = min(remaining, max(bits, self._spot_count // HEADER_SHARE))
            self._first = False
        p = matrix.choose_p(bits, remaining)
        if p == 0:
            return None
        start, self._next = self._next, self._next + matrix.spots_needed(bits, p)
        return _Region(p, start, self._next)


def _write(carrier: Carrier, shuffle: KeyedShuffle, layout: _Layout, data: bytes, rng) -> int:
    bits = bytes_to_bits(data)
    region = layout.next_region(len(bits))
    if region is None:  # check_fits rules this out
        raise CapacityError("The message doesn't fit in this image.")
    spots = shuffle.take(region.start, region.stop).reshape(-1, matrix.group_size(region.p))
    lsbs = carrier.read_bits(spots.reshape(-1)).reshape(spots.shape)
    groups, positions = matrix.changes(lsbs, bits, region.p)
    return carrier.write_bits(spots[groups, positions], 1 - lsbs[groups, positions], rng)


class _SpotReader:
    """Reads hidden bytes region by region, following the same layout as hiding."""

    def __init__(self, carrier: Carrier, shuffle: KeyedShuffle):
        self._carrier = carrier
        self._shuffle = shuffle
        self._layout = _Layout(len(shuffle))

    def read(self, size: int) -> bytes:
        region = self._layout.next_region(8 * size)
        if region is None:
            return b""
        spots = self._shuffle.take(region.start, region.stop)
        lsbs = self._carrier.read_bits(spots).reshape(-1, matrix.group_size(region.p))
        return bits_to_bytes(matrix.extract(lsbs, region.p, 8 * size))
