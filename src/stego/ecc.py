"""Reed-Solomon error correction, so a message hidden in sturdy mode survives damaged bytes.

When an image is re-saved, a few of the values carrying a sturdy message can end up on the wrong
side of their band (``stego.sturdy``), and each one garbles up to two neighboring hidden bytes.
A Reed-Solomon code adds check bytes to each block of data (a codeword); with 2t check bytes, the
receiver can find and fix any t wrong bytes in the codeword, wherever they are.

The code is the usual one over GF(256): the field built on x^8 + x^4 + x^3 + x^2 + 1 (0x11D) with
generator 2, codewords of at most 255 bytes, the data first and the check bytes after it, and
check bytes whose polynomial has the roots 2^0 .. 2^(2t-1).

Longer data is split into codewords of nearly equal size, and their bytes are interleaved: the
first byte of each codeword, then the second byte of each, and so on. Damage to neighboring bytes
then lands in different codewords, and is spread evenly across them.

All of this is part of the file format.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import zip_longest

import numpy as np

MAX_CODEWORD = 255

_PRIMITIVE = 0x11D
_EXP = [0] * 510  # _EXP[i] = 2^i, twice over so sums of two logarithms need no reduction
_LOG = [0] * 256
_value = 1
for _power in range(255):
    _EXP[_power] = _EXP[_power + 255] = _value
    _LOG[_value] = _power
    _value <<= 1
    if _value & 0x100:
        _value ^= _PRIMITIVE


_EXP_ARRAY = np.array(_EXP, dtype=np.int64)
_LOG_ARRAY = np.array(_LOG, dtype=np.int64)


class Uncorrectable(ValueError):
    """Too many bytes of a codeword are wrong to fix."""


@dataclass(frozen=True)
class Report:
    """How damaged each codeword was: wrong bytes found and fixed, and how many could have been."""

    errors: tuple[int, ...]
    correctable: tuple[int, ...]


def _multiply(a: int, b: int) -> int:
    return _EXP[_LOG[a] + _LOG[b]] if a and b else 0


def _divide(a: int, b: int) -> int:
    return _EXP[_LOG[a] + 255 - _LOG[b]] if a else 0


def _evaluate(high_first: list[int], x: int) -> int:
    """The polynomial whose coefficients are given highest power first, at x."""
    total = 0
    for coefficient in high_first:
        total = _multiply(total, x) ^ coefficient
    return total


def _evaluate_low(low_first: list[int], x: int) -> int:
    """The polynomial whose coefficients are given lowest power first, at x."""
    return _evaluate(low_first[::-1], x)


@lru_cache
def _generator(check: int) -> tuple[int, ...]:
    """(x + 2^0)(x + 2^1)...(x + 2^(check-1)), highest power first."""
    polynomial = [1]
    for i in range(check):
        polynomial = [a ^ _multiply(b, _EXP[i]) for a, b in zip(polynomial + [0], [0] + polynomial)]
    return tuple(polynomial)


def encode(data: bytes, check: int) -> bytes:
    """``data`` followed by ``check`` check bytes."""
    if len(data) + check > MAX_CODEWORD:
        raise ValueError(f"A codeword holds at most {MAX_CODEWORD} bytes.")
    if not check or not data:
        return bytes(data) + bytes(check)
    # The check bytes are the remainder of data(x) * x^check divided by the generator. That is
    # linear in the data, so it is the XOR of each data byte times its own remainder row.
    rows = _remainder_logs(len(data), check)  # (len(data), check) logarithms, -1 for zero
    values = np.frombuffer(bytes(data), dtype=np.uint8).astype(np.int64)
    present = values > 0
    logs = _LOG_ARRAY[values[present]][:, None] + rows[present]
    products = np.where(rows[present] >= 0, _EXP_ARRAY[logs % 255], 0)
    return bytes(data) + np.bitwise_xor.reduce(products, axis=0).astype(np.uint8).tobytes()


@lru_cache
def _remainder_logs(size: int, check: int) -> np.ndarray:
    """Row i: the logarithms of x^(check + size - 1 - i) mod the generator's coefficients, highest
    power first (-1 for a zero coefficient)."""
    generator = _generator(check)
    rows, remainder = [], list(generator[1:])  # x^check mod the generator, which is monic
    for _ in range(size):
        rows.append(remainder)
        top, remainder = remainder[0], remainder[1:] + [0]  # times x ...
        if top:  # ... minus top times the generator
            remainder = [r ^ _multiply(g, top) for r, g in zip(remainder, generator[1:])]
    logs = np.array([[_LOG[v] if v else -1 for v in row] for row in rows[::-1]], dtype=np.int64)
    return logs


def decode(codeword: bytes, check: int) -> tuple[bytes, int]:
    """The data in ``codeword``, with up to check // 2 wrong bytes fixed, and how many were wrong.

    Raises Uncorrectable if more bytes are wrong than that (when the damage can be told apart from
    a smaller amount of damage to another codeword, which is nearly always).
    """
    received = list(codeword)
    n = len(received)
    syndromes = _syndromes(received, check)
    if not any(syndromes):
        return bytes(received[: n - check]), 0

    locator, count = _error_locator(syndromes)
    if 2 * count > check:
        raise Uncorrectable("Too many wrong bytes.")
    # Byte j is the coefficient of x^(n-1-j); an error there has locator 2^(n-1-j), a root of the
    # error locator polynomial at its inverse.
    wrong = _roots(locator, n)
    if len(wrong) != count:  # the roots aren't all inside the codeword
        raise Uncorrectable("Too many wrong bytes.")

    # Forney's formula, for check-byte roots starting at 2^0: the error is
    # X * omega(1/X) / locator'(1/X), where X is the error's locator.
    omega = _multiply_low(syndromes, locator)[:check]
    derivative = [c if i % 2 else 0 for i, c in enumerate(locator)][1:]
    for j in wrong:
        power = n - 1 - j
        inverse = _EXP[255 - power]
        denominator = _evaluate_low(derivative, inverse)
        if not denominator:
            raise Uncorrectable("Too many wrong bytes.")
        received[j] ^= _multiply(_EXP[power], _divide(_evaluate_low(omega, inverse), denominator))
    if any(_syndromes(received, check)):
        raise Uncorrectable("Too many wrong bytes.")
    return bytes(received[: n - check]), count


def _syndromes(received: list[int], check: int) -> list[int]:
    """The codeword at 2^0 .. 2^(check-1): all zero for an undamaged codeword."""
    values = np.array(received, dtype=np.int64)
    where = np.flatnonzero(values)
    if not where.size:
        return [0] * check
    powers = len(values) - 1 - where  # byte j is the coefficient of x^(n-1-j)
    logs = _LOG_ARRAY[values[where]][None, :] + np.arange(check)[:, None] * powers[None, :]
    return np.bitwise_xor.reduce(_EXP_ARRAY[logs % 255], axis=1).tolist()


def _roots(locator: list[int], n: int) -> list[int]:
    """The bytes j whose error locator 2^(n-1-j) has an inverse that is a root of ``locator``
    (lowest power first)."""
    coefficients = np.array(locator, dtype=np.int64)
    where = np.flatnonzero(coefficients)
    inverse_powers = (255 - (n - 1 - np.arange(n))) % 255  # 1 / 2^(n-1-j) = 2^(255-(n-1-j))
    logs = _LOG_ARRAY[coefficients[where]][None, :] + inverse_powers[:, None] * where[None, :]
    values = np.bitwise_xor.reduce(_EXP_ARRAY[logs % 255], axis=1)
    return np.flatnonzero(values == 0).tolist()


def _multiply_low(a: list[int], b: list[int]) -> list[int]:
    product = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                product[i + j] ^= _multiply(x, y)
    return product


def _error_locator(syndromes: list[int]) -> tuple[list[int], int]:
    """Berlekamp-Massey: the shortest polynomial (lowest power first) that generates the syndromes,
    and the number of errors it stands for."""
    current, previous = [1], [1]
    count, shift, last = 0, 1, 1
    for n, syndrome in enumerate(syndromes):
        discrepancy = syndrome
        for i in range(1, min(count, len(current) - 1) + 1):
            discrepancy ^= _multiply(current[i], syndromes[n - i])
        if not discrepancy:
            shift += 1
            continue
        factor = _divide(discrepancy, last)
        update = [0] * shift + [_multiply(factor, c) for c in previous]
        new = [a ^ b for a, b in zip_longest(current, update, fillvalue=0)]
        if 2 * count <= n:
            previous, last, count, shift = current, discrepancy, n + 1 - count, 1
        else:
            shift += 1
        current = new
    while len(current) > 1 and not current[-1]:
        current.pop()
    if len(current) - 1 != count:  # no polynomial of the right degree: not correctable damage
        raise Uncorrectable("Too many wrong bytes.")
    return current, count


# --- Longer data: several interleaved codewords ------------------------------------------------


def layout(size: int, redundancy: Fraction) -> list[tuple[int, int]]:
    """(data bytes, check bytes) of each codeword for ``size`` bytes of data, with
    ``redundancy`` check bytes per data byte (rounded up)."""
    if size <= 0:
        return []
    most = int((MAX_CODEWORD / (1 + redundancy)))
    while most + _check_bytes(most, redundancy) > MAX_CODEWORD:
        most -= 1
    count = -(-size // most)
    sizes = [size // count + (i < size % count) for i in range(count)]
    return [(k, _check_bytes(k, redundancy)) for k in sizes]


def _check_bytes(data_size: int, redundancy: Fraction) -> int:
    return -(-data_size * redundancy.numerator // redundancy.denominator)


def encoded_size(size: int, redundancy: Fraction) -> int:
    return sum(k + check for k, check in layout(size, redundancy))


def largest_fitting(room: int, redundancy: Fraction) -> int:
    """The most data bytes whose encoded size is at most ``room``."""
    low, high = 0, room
    while low < high:
        middle = (low + high + 1) // 2
        if encoded_size(middle, redundancy) <= room:
            low = middle
        else:
            high = middle - 1
    return low


def protect(data: bytes, redundancy: Fraction) -> bytes:
    """``data`` as interleaved codewords."""
    codewords, start = [], 0
    for k, check in layout(len(data), redundancy):
        codewords.append(encode(data[start : start + k], check))
        start += k
    return bytes(_interleave(codewords))


def recover(stream: bytes, size: int, redundancy: Fraction) -> tuple[bytes, Report]:
    """The ``size`` bytes of data that ``protect`` turned into ``stream``, with errors fixed.

    Raises Uncorrectable if any codeword has too many wrong bytes.
    """
    shape = layout(size, redundancy)
    if len(stream) < sum(k + check for k, check in shape):
        raise Uncorrectable("The data is cut off.")
    codewords = _deinterleave(stream, [k + check for k, check in shape])
    parts, errors = [], []
    for codeword, (_, check) in zip(codewords, shape):
        data, count = decode(codeword, check)
        parts.append(data)
        errors.append(count)
    return b"".join(parts), Report(tuple(errors), tuple(check // 2 for _, check in shape))


def _interleave(codewords: list[bytes]) -> list[int]:
    longest = max((len(c) for c in codewords), default=0)
    return [c[i] for i in range(longest) for c in codewords if i < len(c)]


def _deinterleave(stream: bytes, lengths: list[int]) -> list[bytes]:
    codewords = [bytearray() for _ in lengths]
    position = 0
    for i in range(max(lengths, default=0)):
        for codeword, length in zip(codewords, lengths):
            if i < length:
                codeword.append(stream[position])
                position += 1
    return [bytes(c) for c in codewords]
