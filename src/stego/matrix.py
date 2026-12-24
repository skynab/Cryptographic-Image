"""Matrix embedding with binary Hamming codes: p bits in a group of 2^p - 1 spots, at most one change.

Number the spots of a group 1..2^p-1. The group's *syndrome* is the XOR of the numbers of the
spots whose lowest bit is 1, a p-bit number. The receiver just reads the syndrome: those are the
p hidden bits. To hide p bits, the sender compares the syndrome with them; if they differ,
flipping the lowest bit of spot (syndrome XOR bits) makes them equal. So each group needs at most
one change, and none at all with probability 2^-p.

Plain embedding hides 2 bits per change on average (half the bits already match). With p = 4 that
becomes about 4.3, and with p = 12 about 12, at the cost of using more spots per bit. When a message
is small next to the image, a large p spreads it over the whole image with very few changes.
"""

from __future__ import annotations

import numpy as np

MAX_P = 20


def group_size(p: int) -> int:
    return (1 << p) - 1


def spots_needed(bits: int, p: int) -> int:
    """Spots used to hide ``bits`` bits with groups of size 2^p - 1."""
    return -(-bits // p) * group_size(p)


def choose_p(bits: int, spots: int) -> int:
    """The largest p whose groups for ``bits`` bits fit into ``spots`` spots; 0 if none fit."""
    best = 0
    for p in range(1, MAX_P + 1):
        if spots_needed(bits, p) > spots:
            break  # spots needed only grows with p
        best = p
    return best


def syndromes(lsbs: np.ndarray, p: int) -> np.ndarray:
    """For lowest bits shaped (groups, 2^p - 1): XOR of the 1-based positions holding a 1."""
    positions = np.arange(1, group_size(p) + 1, dtype=np.int64)
    return np.bitwise_xor.reduce(np.where(lsbs.astype(bool), positions, 0), axis=1)


def changes(lsbs: np.ndarray, bits: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Which spots to flip so the groups hide ``bits``: (group indices, positions within group)."""
    flip = syndromes(lsbs, p) ^ _bits_to_chunks(bits, p, len(lsbs))
    groups = np.flatnonzero(flip)
    return groups, flip[groups] - 1


def extract(lsbs: np.ndarray, p: int, count: int) -> np.ndarray:
    """The first ``count`` hidden bits, from lowest bits shaped (groups, 2^p - 1)."""
    shifts = np.arange(p - 1, -1, -1, dtype=np.int64)
    bits = (syndromes(lsbs, p)[:, None] >> shifts) & 1
    return bits.reshape(-1)[:count].astype(np.uint8)


def _bits_to_chunks(bits: np.ndarray, p: int, groups: int) -> np.ndarray:
    """``bits`` padded with zeros to fill every group, read p at a time as numbers (first bit highest)."""
    padded = np.zeros(groups * p, dtype=np.int64)
    padded[: len(bits)] = bits
    weights = np.int64(1) << np.arange(p - 1, -1, -1, dtype=np.int64)
    return padded.reshape(groups, p) @ weights
