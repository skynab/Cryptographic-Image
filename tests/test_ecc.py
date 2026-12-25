from fractions import Fraction

import numpy as np
import pytest

from stego import ecc

HALF, ONE = Fraction(1, 2), Fraction(1)


def damage(data: bytes, count: int, rng: np.random.Generator) -> bytes:
    damaged = bytearray(data)
    for i in rng.choice(len(data), size=count, replace=False):
        damaged[i] ^= int(rng.integers(1, 256))
    return bytes(damaged)


def test_check_bytes_are_a_multiple_of_the_generator():
    # Every codeword, read as a polynomial, is zero at 2^0 .. 2^(check-1).
    codeword = ecc.encode(b"sturdy messages", 10)
    assert len(codeword) == 25 and codeword.startswith(b"sturdy messages")
    assert all(ecc._evaluate(list(codeword), ecc._EXP[i]) == 0 for i in range(10))


def test_the_code_is_fixed():
    # Part of the file format: the same data must always give the same check bytes.
    assert ecc.encode(b"hello world", 8).hex() == "68656c6c6f20776f726c64" + PINNED_CHECK


PINNED_CHECK = "3077ff25e4d60a85"


@pytest.mark.parametrize("check", [2, 7, 20, 38, 85])
def test_up_to_half_the_check_bytes_can_be_wrong(check):
    rng = np.random.default_rng(check)
    for trial in range(30):
        size = int(rng.integers(1, ecc.MAX_CODEWORD - check + 1))
        data = rng.integers(0, 256, size, dtype=np.uint8).tobytes()
        codeword = ecc.encode(data, check)
        wrong = int(rng.integers(0, check // 2 + 1))
        assert ecc.decode(damage(codeword, wrong, rng), check) == (data, wrong)


def test_more_damage_than_that_is_noticed():
    rng = np.random.default_rng(1)
    data = rng.integers(0, 256, 100, dtype=np.uint8).tobytes()
    codeword = ecc.encode(data, 20)
    for trial in range(200):
        with pytest.raises(ecc.Uncorrectable):
            ecc.decode(damage(codeword, int(rng.integers(11, 40)), rng), 20)


def test_damaged_check_bytes_are_fixed_too():
    codeword = bytearray(ecc.encode(b"data", 6))
    codeword[-1] ^= 0xFF
    codeword[-6] ^= 0x01
    assert ecc.decode(bytes(codeword), 6) == (b"data", 2)


def test_codewords_have_nearly_equal_sizes():
    assert ecc.layout(38, ONE) == [(38, 38)]
    assert ecc.layout(170, HALF) == [(170, 85)]
    assert ecc.layout(171, HALF) == [(86, 43), (85, 43)]
    assert ecc.layout(1000, HALF) == [(167, 84)] * 4 + [(166, 83)] * 2
    assert ecc.layout(0, HALF) == []
    assert all(k + check <= ecc.MAX_CODEWORD for k, check in ecc.layout(10_000, HALF))


def test_largest_fitting_is_the_inverse_of_encoded_size():
    for room in [0, 1, 2, 3, 100, 255, 256, 1000, 5000]:
        size = ecc.largest_fitting(room, HALF)
        assert ecc.encoded_size(size, HALF) <= room < ecc.encoded_size(size + 1, HALF)


def test_interleaved_data_round_trips():
    rng = np.random.default_rng(2)
    data = rng.integers(0, 256, 1000, dtype=np.uint8).tobytes()
    stream = ecc.protect(data, HALF)
    assert len(stream) == ecc.encoded_size(1000, HALF) == 4 * 251 + 2 * 249
    recovered, report = ecc.recover(stream, 1000, HALF)
    assert recovered == data
    assert report.errors == (0,) * 6 and report.correctable == (42,) * 4 + (41,) * 2


def test_interleaving_spreads_a_burst_over_the_codewords():
    rng = np.random.default_rng(3)
    data = rng.integers(0, 256, 1000, dtype=np.uint8).tobytes()
    stream = bytearray(ecc.protect(data, HALF))
    stream[300:540] = bytes(240)  # 240 bytes in a row: 40 per codeword, each fixes 41 or 42
    recovered, report = ecc.recover(bytes(stream), 1000, HALF)
    assert recovered == data
    assert max(report.errors) <= 41


def test_too_much_damage_in_one_codeword_fails():
    data = bytes(range(200))
    stream = bytearray(ecc.protect(data, HALF))
    for i in range(0, 2 * 60, 2):  # every other byte belongs to the first codeword
        stream[i] ^= 0x55
    with pytest.raises(ecc.Uncorrectable):
        ecc.recover(bytes(stream), 200, HALF)


def test_cut_off_data_fails():
    with pytest.raises(ecc.Uncorrectable):
        ecc.recover(ecc.protect(b"x" * 50, HALF)[:-1], 50, HALF)
