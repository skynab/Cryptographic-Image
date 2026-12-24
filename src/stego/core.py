"""Hiding a message in a carrier image and getting it back.

Hiding: encrypt the message (``crypto.pack``), turn the bytes into bits, and write bit i to the
i-th spot of the passphrase's shuffle. Revealing: read the spots back in the same order, the
salt and header first and then exactly as many more as the header says.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stego.carriers import Carrier
from stego.crypto import DEFAULT_KDF, OVERHEAD, KdfParams, derive_position_key, pack, packed_size, unpack_from
from stego.errors import CapacityError
from stego.positions import KeyedShuffle, bits_to_bytes, bytes_to_bits


@dataclass(frozen=True)
class HideResult:
    hidden_bytes: int  # bytes written into the image, after compression and encryption
    values_changed: int  # spots whose value actually had to change


def safe_capacity(carrier: Carrier) -> int:
    """The largest message (after compression) that fits within the carrier's safe limit."""
    return max(0, _safe_bytes(carrier) - OVERHEAD)


def check_fits(carrier: Carrier, message: bytes) -> None:
    needed = packed_size(message)
    if needed > _safe_bytes(carrier):
        raise CapacityError(
            f"This message is too big for this image. After compression it needs "
            f"{needed - OVERHEAD:,} bytes, but the image can safely hide {safe_capacity(carrier):,}. "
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
    spots = shuffle.take(0, 8 * len(packed))
    changed = carrier.write_bits(spots, bytes_to_bits(packed), rng or np.random.default_rng())
    return HideResult(hidden_bytes=len(packed), values_changed=changed)


def reveal(carrier: Carrier, passphrase: str, *, params: KdfParams = DEFAULT_KDF) -> bytes:
    shuffle = KeyedShuffle(derive_position_key(passphrase, params), carrier.slot_count)
    return unpack_from(_SpotReader(carrier, shuffle).read, passphrase, params=params)


def _safe_bytes(carrier: Carrier) -> int:
    return int(carrier.slot_count * carrier.safe_rate) // 8


class _SpotReader:
    """Reads hidden bytes from the carrier in shuffled order, only as many as asked for."""

    def __init__(self, carrier: Carrier, shuffle: KeyedShuffle):
        self._carrier = carrier
        self._shuffle = shuffle
        self._next_bit = 0
        self._end = len(shuffle) // 8 * 8

    def read(self, size: int) -> bytes:
        stop = min(self._next_bit + 8 * size, self._end)
        spots = self._shuffle.take(self._next_bit, stop)
        self._next_bit = stop
        return bits_to_bytes(self._carrier.read_bits(spots))
