import numpy as np
import pytest

from stego import matrix


def apply(lsbs, groups, positions):
    changed = lsbs.copy()
    changed[groups, positions] ^= 1
    return changed


@pytest.mark.parametrize("p", [1, 2, 3, 4, 8, 12])
def test_hidden_bits_come_back_with_at_most_one_change_per_group(p):
    rng = np.random.default_rng(p)
    bit_count = 50 * p + 3  # not a whole number of groups
    groups = -(-bit_count // p)
    lsbs = rng.integers(0, 2, (groups, matrix.group_size(p))).astype(np.uint8)
    bits = rng.integers(0, 2, bit_count).astype(np.uint8)

    changed_groups, positions = matrix.changes(lsbs, bits, p)
    assert len(np.unique(changed_groups)) == len(changed_groups)  # at most one per group
    assert np.all((0 <= positions) & (positions < matrix.group_size(p)))
    np.testing.assert_array_equal(matrix.extract(apply(lsbs, changed_groups, positions), p, bit_count), bits)


def test_groups_that_already_match_need_no_change():
    p = 3
    lsbs = np.array([[1, 0, 1, 0, 0, 0, 0]], dtype=np.uint8)  # syndrome: 1 XOR 3 = 2 = binary 010
    groups, _ = matrix.changes(lsbs, np.array([0, 1, 0], dtype=np.uint8), p)
    assert groups.size == 0
    groups, positions = matrix.changes(lsbs, np.array([1, 1, 0], dtype=np.uint8), p)  # want 6
    # 2 XOR 6 = 4: flipping spot 4 (index 3) turns the syndrome into 1 XOR 3 XOR 4 = 6.
    assert groups.tolist() == [0] and positions.tolist() == [3]


def test_syndrome_is_xor_of_positions_holding_a_one():
    lsbs = np.array([[1, 0, 1], [0, 0, 0], [1, 1, 1]], dtype=np.uint8)
    assert matrix.syndromes(lsbs, 2).tolist() == [1 ^ 3, 0, 1 ^ 2 ^ 3]


def test_changes_needed_fall_as_p_grows():
    """About (1 - 2^-p) changes per p bits: around 0.5 per bit for p = 1, 0.083 for p = 12."""
    rng = np.random.default_rng(0)
    for p, expected_per_bit in [(1, 0.5), (4, 15 / 16 / 4), (12, 1 / 12)]:
        bit_count = 1200
        lsbs = rng.integers(0, 2, (bit_count // p, matrix.group_size(p))).astype(np.uint8)
        bits = rng.integers(0, 2, bit_count).astype(np.uint8)
        per_bit = len(matrix.changes(lsbs, bits, p)[0]) / bit_count
        assert abs(per_bit - expected_per_bit) < 0.05


def test_choose_p_picks_the_largest_code_that_fits():
    assert matrix.choose_p(100, 99) == 0  # not even one bit per spot fits
    assert matrix.choose_p(100, 100) == 1
    for bits, spots in [(304, 5000), (504, 1_500_000), (7, 10**9)]:
        p = matrix.choose_p(bits, spots)
        assert matrix.spots_needed(bits, p) <= spots
        assert p == matrix.MAX_P or matrix.spots_needed(bits, p + 1) > spots


def test_spots_needed():
    assert matrix.spots_needed(10, 1) == 10
    assert matrix.spots_needed(10, 3) == 4 * 7  # 4 groups (the last one part-filled) of 7
