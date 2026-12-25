import itertools

import numpy as np
import pytest

from stego import stc


def random_problem(rng, blocks, missing=0.0):
    costs = rng.random((blocks, stc.TYPES))
    costs[rng.random(costs.shape) < missing] = np.inf
    return costs, rng.integers(0, 2, blocks)


def hidden_bits(flips):
    return stc.syndrome(stc.block_values(flips))


# --- The code itself (part of the file format) -----------------------------------------------


def test_column_values_have_their_lowest_and_highest_bits_set():
    assert stc.COLUMNS.tolist() == list(range(65, 128, 2))


def test_segments_are_at_most_256_blocks_and_as_even_as_possible():
    assert stc.segment_bounds(1).tolist() == [0, 1]
    assert stc.segment_bounds(256).tolist() == [0, 256]
    assert stc.segment_bounds(257).tolist() == [0, 128, 257]
    assert stc.segment_bounds(304).tolist() == [0, 152, 304]


def test_hidden_bits_follow_the_documented_rule():
    """Bit r is bit 0 of block r's value XOR bit 1 of block r-1's ... XOR bit 6 of block r-6's."""
    rng = np.random.default_rng(1)
    values = rng.integers(0, 128, 600)
    bounds = stc.segment_bounds(600)
    expected = []
    for r in range(600):
        first = bounds[np.searchsorted(bounds, r, side="right") - 1]
        expected.append(np.bitwise_xor.reduce([(values[r - k] >> k) & 1 for k in range(7) if r - k >= first]))
    np.testing.assert_array_equal(stc.syndrome(values), expected)


def test_pinned_example():
    values = np.arange(10) * 13 % 128
    assert stc.syndrome(values).tolist() == [0, 1, 0, 1, 0, 1, 0, 0, 0, 1]
    parity = np.zeros((2, stc.TYPES), dtype=np.uint8)
    parity[0, [0, 5]] = 1
    parity[1, 31] = 1
    assert stc.block_values(parity).tolist() == [65 ^ 75, 127]


def test_each_block_influences_seven_bits_but_never_another_segment():
    values = np.zeros(300, dtype=np.int64)  # two segments: blocks 0-149 and 150-299
    values[[100, 147]] = 127  # every bit set
    bits = stc.syndrome(values)
    assert np.flatnonzero(bits).tolist() == [100, 101, 102, 103, 104, 105, 106, 147, 148, 149]


# --- Solving ---------------------------------------------------------------------------------


@pytest.mark.parametrize("blocks", [1, 2, 7, 255, 256, 257, 1000])
def test_flips_hide_exactly_the_target(blocks):
    costs, target = random_problem(np.random.default_rng(blocks), blocks, missing=0.3)
    np.testing.assert_array_equal(hidden_bits(stc.solve(costs, target)), target)


def test_solution_is_the_cheapest_possible():
    """Against every possible choice, on problems small enough to try them all."""
    rng = np.random.default_rng(2)
    for _ in range(40):
        blocks = int(rng.integers(1, 5))
        costs = np.full((blocks, stc.TYPES), np.inf)
        cells = []
        for block in range(blocks):
            types = rng.choice(stc.TYPES, 3, replace=False)
            costs[block, types] = rng.random(3)
            cells += [(block, t) for t in types]
        target = rng.integers(0, 2, blocks)

        # The hidden bits are linear in the flips, so each choice's effect is the XOR of its cells'.
        effects = []
        for cell in cells:
            single = np.zeros(costs.shape, dtype=bool)
            single[cell] = True
            effects.append(hidden_bits(single))
        choices = np.array(list(itertools.product((0, 1), repeat=len(cells))))
        works = ((choices @ np.array(effects)) % 2 == target).all(axis=1)
        totals = choices @ np.array([costs[cell] for cell in cells])
        best = totals[works].min() if works.any() else np.inf
        if best == np.inf:
            with pytest.raises(stc.Unsolvable):
                stc.solve(costs, target)
        else:
            assert costs[stc.solve(costs, target)].sum() == pytest.approx(best)


def test_cheap_candidates_are_preferred():
    rng = np.random.default_rng(3)
    costs = np.full((500, stc.TYPES), 100.0)
    cheap = rng.random(costs.shape) < 0.25
    costs[cheap] = 1.0
    flips = stc.solve(costs, rng.integers(0, 2, 500))
    assert cheap[flips].all()


def test_a_target_already_met_needs_no_flips():
    costs, _ = random_problem(np.random.default_rng(4), 300)
    assert not stc.solve(costs, np.zeros(300, dtype=np.int64)).any()


def test_solving_together_matches_solving_apart():
    rng = np.random.default_rng(5)
    problems = [random_problem(rng, 304), random_problem(rng, 41), random_problem(rng, 300)]
    together = stc.solve_together(problems)
    for (costs, target), flips in zip(problems, together):
        np.testing.assert_array_equal(hidden_bits(flips), target)
        assert costs[flips].sum() == pytest.approx(costs[stc.solve(costs, target)].sum())


def test_more_segments_than_one_batch(monkeypatch):
    monkeypatch.setattr(stc, "_BATCH", 2)
    costs, target = random_problem(np.random.default_rng(6), 5 * 200)
    np.testing.assert_array_equal(hidden_bits(stc.solve(costs, target)), target)


def test_impossible_problem_is_reported():
    costs = np.full((5, stc.TYPES), np.inf)
    with pytest.raises(stc.Unsolvable):
        stc.solve(costs, np.ones(5, dtype=np.int64))


def test_wrongly_shaped_costs_are_refused():
    with pytest.raises(ValueError, match="shaped"):
        stc.solve(np.zeros((5, 3)), np.zeros(5))
