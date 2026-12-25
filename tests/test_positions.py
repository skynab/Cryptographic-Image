import os

import numpy as np
import pytest

from stego.positions import KeyedShuffle, bits_to_bytes, bytes_to_bits

KEY = bytes(range(32))


# --- Keyed shuffle ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 17, 64, 100, 1000, 65_536, 100_003])
def test_every_spot_is_used_exactly_once(n):
    spots = KeyedShuffle(KEY, n).take(0, n)
    assert spots.dtype == np.int64
    np.testing.assert_array_equal(np.sort(spots), np.arange(n))


@pytest.mark.parametrize("n", [1, 2, 5, 1000, 100_003])
def test_scatter_gives_every_spot_its_own_position_in_range(n):
    shuffle = KeyedShuffle(KEY, n)
    positions = shuffle.scatter(np.arange(n))
    assert n <= shuffle.range_size < 4 * max(n, 2)
    assert positions.min() >= 0 and positions.max() < shuffle.range_size
    assert len(np.unique(positions)) == n


def test_scatter_is_pinned():
    """Layout 2 places spots by these positions, so they are part of the file format."""
    shuffle = KeyedShuffle(KEY, 1000)
    assert shuffle.range_size == 1024
    # The same as take(0, 8): none of these needed cycle walking.
    assert shuffle.scatter(np.arange(8)).tolist() == [609, 753, 383, 474, 261, 481, 60, 100]


def test_scatter_refuses_spots_out_of_range():
    with pytest.raises(IndexError):
        KeyedShuffle(KEY, 10).scatter(np.array([10]))


def test_taking_in_pieces_matches_taking_all_at_once():
    """Extraction reads the header first and the rest later; both must see the same order."""
    shuffle = KeyedShuffle(KEY, 10_000)
    pieces = np.concatenate([shuffle.take(0, 304), shuffle.take(304, 5000), shuffle.take(5000, 10_000)])
    np.testing.assert_array_equal(pieces, shuffle.take(0, 10_000))


def test_same_key_gives_same_order():
    np.testing.assert_array_equal(KeyedShuffle(KEY, 5000).take(0, 5000), KeyedShuffle(KEY, 5000).take(0, 5000))


def test_different_keys_give_unrelated_orders():
    a = KeyedShuffle(KEY, 5000).take(0, 5000)
    b = KeyedShuffle(os.urandom(32), 5000).take(0, 5000)
    assert np.mean(a == b) < 0.01  # two random orders agree on about 1 in 5000 places


def test_first_spots_are_spread_over_the_whole_range():
    """A short message must be scattered over the whole image, not bunched in one area."""
    n = 1_000_000
    spots = KeyedShuffle(KEY, n).take(0, 1000)
    per_tenth = np.bincount(spots * 10 // n, minlength=10)
    assert per_tenth.min() > 60 and per_tenth.max() < 140  # about 100 expected in each tenth
    assert not np.any(np.diff(np.sort(spots)) == 0)


def test_fixed_output_is_unchanged():
    """The order is part of the file format. If this fails, existing images can't be read."""
    assert KeyedShuffle(KEY, 1000).take(0, 12).tolist() == [609, 753, 383, 474, 261, 481, 60, 100, 116, 112, 357, 471]


def test_out_of_range_requests_are_refused():
    shuffle = KeyedShuffle(KEY, 100)
    for start, stop in [(-1, 5), (5, 4), (0, 101)]:
        with pytest.raises(IndexError):
            shuffle.take(start, stop)
    assert shuffle.take(100, 100).size == 0


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError):
        KeyedShuffle(b"short key", 100)
    with pytest.raises(ValueError):
        KeyedShuffle(KEY, -1)


# --- Bits and bytes --------------------------------------------------------------------------


def test_bits_are_most_significant_first():
    assert bytes_to_bits(b"\x80\x01").tolist() == [1, 0, 0, 0, 0, 0, 0, 0] + [0, 0, 0, 0, 0, 0, 0, 1]


def test_bits_round_trip():
    data = os.urandom(257)
    bits = bytes_to_bits(data)
    assert len(bits) == 8 * len(data)
    assert bits_to_bytes(bits) == data


def test_bits_to_bytes_uses_only_the_lowest_bit():
    """Carriers pass in raw pixel or coefficient values; only their lowest bit counts."""
    assert bits_to_bytes(np.array([3, 2, 2, 2, 2, 2, 2, 255])) == b"\x81"
    assert bits_to_bytes(np.array([-3, -2, 0, 0, 0, 0, -4, -1], dtype=np.int16)) == b"\x81"


def test_partial_bytes_are_refused():
    with pytest.raises(ValueError):
        bits_to_bytes(np.zeros(7, dtype=np.uint8))
