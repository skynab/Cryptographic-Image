"""Syndrome-trellis codes: hide bits while keeping the total cost of the changes as low as possible.

Every spot has a cost: how noticeable a change there would be (low in busy texture, high in smooth
areas). Matrix embedding with Hamming codes treats all chosen spots alike. This code instead finds,
among all the ways of changing spots that hide the message, the one whose changes cost least in
total. It is the coding method used by current research tools (Filler, Judas and Fridrich, 2011).

The code. A region's spots are split into blocks, one block per hidden bit, and each spot gets one
of 32 *column values*: the 7-bit numbers whose lowest and highest bits are both 1. A block's
*value* is the XOR of the column values of its spots whose lowest bit is 1. Hidden bit r is the
XOR of bit 0 of block r's value, bit 1 of block r-1's, and so on up to bit 6 of block r-6's, so
each block influences seven consecutive hidden bits. The receiver needs nothing but the spots'
lowest bits. The blocks are grouped into segments of up to 256, and blocks never influence the
bits of another segment.

Hiding. Flipping the lowest bit of a spot (changing its value by one) XORs its column value into
its block's value. Flipping two spots with the same column value in a block cancels out, so the
sender only ever needs the cheapest spot of each column value in each block: 32 candidates per
block. Choosing which of them to flip is a shortest-path problem through a "trellis" whose 128
states are the 7 hidden bits still being worked on; the Viterbi algorithm solves it exactly.
Segments are solved side by side, which keeps the work in large array operations.

The column values, the segment size and the bit order above are part of the file format.
"""

from __future__ import annotations

import numpy as np

from stego.progress import Report, nothing

HEIGHT = 7  # hidden bits each block influences
STATES = 1 << HEIGHT
TYPES = 1 << (HEIGHT - 2)  # column values with the lowest and highest bit set
COLUMNS = (1 << (HEIGHT - 1)) | (np.arange(TYPES, dtype=np.int64) << 1) | 1
SEGMENT = 256  # blocks per independently solved segment, at most

_BATCH = 32  # segments solved at once; bounds the memory for the way back to 32 MiB
_PREDECESSOR = np.arange(STATES)[None, :] ^ COLUMNS[:, None]  # state before flipping each type
_EVEN_STATES = np.arange(STATES // 2) << 1


class Unsolvable(ValueError):
    """No set of flips among the candidates hides the bits."""


def segment_bounds(blocks: int) -> np.ndarray:
    """Block numbers where each segment starts, plus ``blocks`` at the end. Sizes differ by 1 at most."""
    count = max(1, -(-blocks // SEGMENT))
    return (np.arange(count + 1, dtype=np.int64) * blocks) // count


def block_values(parity: np.ndarray) -> np.ndarray:
    """Each block's value from ``parity`` (blocks, TYPES): whether an odd number of the block's
    spots with that column value have lowest bit 1."""
    return np.bitwise_xor.reduce(np.where(parity.astype(bool), COLUMNS, 0), axis=1)


def syndrome(values: np.ndarray) -> np.ndarray:
    """The hidden bits (one per block, as uint8) given every block's value."""
    blocks = len(values)
    bounds = segment_bounds(blocks)
    segment_start = np.repeat(bounds[:-1], np.diff(bounds))
    rows = np.arange(blocks)
    bits = np.zeros(blocks, dtype=np.int64)
    for k in range(HEIGHT):
        source = rows - k
        inside = source >= segment_start
        bits[inside] ^= (values[source[inside]] >> k) & 1
    return bits.astype(np.uint8)


def solve(costs: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The cheapest set of flips whose effect on the hidden bits is ``target``.

    ``costs`` is (blocks, TYPES): the cost of flipping the cheapest spot with each column value in
    each block, ``inf`` where a block has no such spot. ``target`` is (blocks,) bits: the hidden
    bits wanted, XOR the ones already there. Returns a (blocks, TYPES) boolean array of the
    candidates to flip. Raises Unsolvable if no set of flips works.
    """
    return solve_together([(costs, target)])[0]


def solve_together(
    problems: list[tuple[np.ndarray, np.ndarray]], progress: Report = nothing
) -> list[np.ndarray]:
    """``solve`` for several independent (costs, target) pairs, in the time of the longest one.
    ``progress`` hears how far along it is after each batch of segments."""
    bounds, offset = [0], 0
    for costs, target in problems:
        if np.shape(costs) != (len(target), TYPES):
            raise ValueError(f"costs must be shaped ({len(target)}, {TYPES}).")
        bounds.extend(segment_bounds(len(target))[1:] + offset)
        offset += len(target)
    costs = np.concatenate([np.asarray(c, dtype=np.float64) for c, _ in problems])
    target = np.concatenate([np.asarray(t, dtype=np.int64) for _, t in problems])
    bounds = np.array(bounds, dtype=np.int64)
    flips = np.zeros(costs.shape, dtype=bool)
    segments = len(bounds) - 1
    for first in range(0, segments, _BATCH):
        _solve_segments(costs, target, bounds[first : first + _BATCH + 1], flips)
        progress(min(first + _BATCH, segments) / segments)
    return np.split(flips, np.cumsum([len(t) for _, t in problems])[:-1])


def _solve_segments(costs: np.ndarray, target: np.ndarray, bounds: np.ndarray, flips: np.ndarray) -> None:
    starts, lengths = bounds[:-1], np.diff(bounds)
    segments, rows = len(starts), np.arange(len(starts))
    steps = int(lengths.max(initial=0))

    # Forward: total[s, state] is the lowest cost of reaching ``state`` so far in segment s, and
    # took[i, t, s, state] whether getting there flipped block i's candidate with column value t.
    total = np.full((segments, STATES), np.inf)
    total[:, 0] = 0.0
    took = np.empty((steps, TYPES, segments, STATES), dtype=bool)
    for i in range(steps):
        active = i < lengths
        block = starts + np.minimum(i, lengths - 1)
        cost = costs[block].T[:, :, None]  # (TYPES, segments, 1)
        current = total.copy()
        for t in range(TYPES):
            flipped = current[:, _PREDECESSOR[t]]
            flipped += cost[t]
            np.less(flipped, current, out=took[i, t])
            np.minimum(current, flipped, out=current)
        # Block i's hidden bit is final now: keep the states where it is right, and move on by one.
        settled = np.full_like(current, np.inf)
        settled[:, : STATES // 2] = np.take_along_axis(current, _EVEN_STATES | target[block][:, None], axis=1)
        total = np.where(active[:, None], settled, total)
        if not active.all():
            took[i][:, ~active] = False  # segments already finished flip nothing more

    # Back: from the cheapest final state, retrace which candidates were flipped.
    state = np.argmin(total, axis=1)
    if not np.isfinite(total[rows, state]).all():
        raise Unsolvable("These bits can't be hidden in these spots.")
    chosen = np.empty((steps, TYPES, segments), dtype=bool)
    for i in range(steps - 1, -1, -1):
        active = i < lengths
        state = np.where(active, (state << 1) | target[starts + np.minimum(i, lengths - 1)], state)
        for t in range(TYPES - 1, -1, -1):
            chosen[i, t] = took[i, t, rows, state]
            state ^= chosen[i, t] * COLUMNS[t]
    assert not state.any(), "the way back must end where the trellis started"
    step, segment = np.nonzero(np.arange(steps)[:, None] < lengths)
    flips[starts[segment] + step] = chosen[step, :, segment]
