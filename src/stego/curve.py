"""Curve25519 maths for public-key mode: one-time public keys that look like random bytes.

Public-key mode stores the sender's one-time X25519 public key in the image. A plain public key
doesn't look random, so it would give the message away. Two steps fix that, as in Elligator 2
(Bernstein, Hamburg, Krasnova and Lange, 2013) and Monocypher's "hidden" key exchange:

1. Dirty keys. X25519 public keys always lie in the curve's large subgroup of prime order, which
   anyone can test by multiplying by that order. Adding a random point of small order (one of the
   8 points whose order divides 8) spreads them evenly over the whole curve. It doesn't change the
   shared secret: X25519 multiplies by a multiple of 8, which removes it again.
2. Elligator 2 turns a point into its *representative*: a number below 2^254 that maps back to the
   point, and that is evenly distributed when the points are. Only about half of all points have
   one, so new keys are made until one does. The top two bits of the 32 bytes are random filler.

The dirty key is computed in one go: multiplying a point of full order (8 times the large
subgroup's) by a scalar that is the clamped private key modulo the large order and a random number
modulo 8 gives the clean public key plus a random small point.

Only the sender's one-time key and the decoding of representatives use the plain-integer
arithmetic here; the key exchange itself is done by the ``cryptography`` library. The arithmetic
doesn't take the same time for every key, which is fine for a key used once, on the sender's own
computer, and never for the long-term private key.
"""

from __future__ import annotations

import functools
import os

P = 2**255 - 19
A = 486662  # the curve is v^2 = u^3 + A u^2 + u
ORDER = 2**252 + 27742317777372353535851937790883648493  # of the large subgroup
BASE = (9, 14781619447589544791020593568409986887264606134616475288964881837755586237401)
REPRESENTATIVE_BITS = 254

Point = tuple[int, int] | None  # None is the neutral point (the "point at infinity")

_SQRT_MINUS_ONE = pow(2, (P - 1) // 4, P)
_A24 = (A - 2) // 4
_ORDER_INVERSE_MOD_8 = pow(ORDER, -1, 8)


def hidden_key_pair() -> tuple[bytes, bytes]:
    """A one-time X25519 private key, and its public key disguised as 32 random-looking bytes."""
    while True:
        private = os.urandom(32)
        small = os.urandom(1)[0] % 8  # which of the 8 small points to add
        scalar = clamp(private) + (small * _ORDER_INVERSE_MOD_8 % 8) * ORDER  # = small modulo 8
        u = ladder(scalar, _full_order_base())
        choice = os.urandom(1)[0]
        representative = _representative(u, branch=choice & 1)
        if representative is not None:
            filler = choice >> 6  # two random bits on top
            return private, (representative | filler << REPRESENTATIVE_BITS).to_bytes(32, "little")


def public_key_from_representative(data: bytes) -> bytes:
    """The X25519 public key (32 bytes) whose disguise is ``data``. Any 32 bytes give a point."""
    r = int.from_bytes(data, "little") & ((1 << REPRESENTATIVE_BITS) - 1)
    w = -A * _inverse(1 + 2 * r * r) % P
    u = w if _is_square(_curve(w)) else (-w - A) % P
    return u.to_bytes(32, "little")


def clamp(private: bytes) -> int:
    """The scalar X25519 multiplies by (RFC 7748): a multiple of 8 with bit 254 set."""
    k = int.from_bytes(private, "little")
    return (k & ~7 & ~(1 << 255)) | (1 << 254)


def ladder(k: int, u: int) -> int | None:
    """The u-coordinate of k times a point with u-coordinate ``u`` (the Montgomery ladder of
    RFC 7748, without clamping). None if the result is the neutral point."""
    x1, x2, z2, x3, z3, swap = u % P, 1, 0, u % P, 1, 0
    for t in range(k.bit_length() - 1, -1, -1):
        bit = (k >> t) & 1
        if swap ^ bit:
            x2, x3, z2, z3 = x3, x2, z3, z2
        swap = bit
        a, b = (x2 + z2) % P, (x2 - z2) % P
        aa, bb = a * a % P, b * b % P
        e = (aa - bb) % P
        c, d = (x3 + z3) % P, (x3 - z3) % P
        da, cb = d * a % P, c * b % P
        x3, z3 = (da + cb) ** 2 % P, x1 * (da - cb) ** 2 % P
        x2, z2 = aa * bb % P, e * (aa + _A24 * e) % P
    if swap:
        x2, z2 = x3, z3
    return None if z2 == 0 else x2 * _inverse(z2) % P


def add(first: Point, second: Point) -> Point:
    if first is None:
        return second
    if second is None:
        return first
    (u1, v1), (u2, v2) = first, second
    if u1 == u2:
        if (v1 + v2) % P == 0:
            return None
        slope = (3 * u1 * u1 + 2 * A * u1 + 1) * _inverse(2 * v1) % P
    else:
        slope = (v2 - v1) * _inverse(u2 - u1) % P
    u3 = (slope * slope - A - u1 - u2) % P
    return u3, (slope * (u1 - u3) - v1) % P


def multiply(k: int, point: Point) -> Point:
    result = None
    for bit in bin(k)[2:]:
        result = add(result, result)
        if bit == "1":
            result = add(result, point)
    return result


def lift(u: int) -> Point:
    """A point with u-coordinate ``u`` (one of the two), or None if there is none on the curve."""
    value = _curve(u)
    if not _is_square(value):
        return None
    return u % P, _sqrt(value)


def _representative(u: int, *, branch: int) -> int | None:
    """One of the two representatives of the points with u-coordinate ``u``, or None if it has none.

    Choosing the branch at random has the same effect as Elligator's rule of choosing by the
    sign of v, so the representatives come out evenly distributed.
    """
    if u == 0 or (u + A) % P == 0 or not _is_square(-2 * u * (u + A)):
        return None
    if branch:
        square = -u * _inverse(2 * (u + A))
    else:
        square = -(u + A) * _inverse(2 * u)
    root = _sqrt(square)
    return min(root, P - root)


@functools.cache
def _small_point_generator() -> Point:
    """A point of order 8, found the same way every time: the curve's small points are its multiples."""
    u = 2
    while True:
        point = lift(u)
        if point is not None:
            small = multiply(ORDER, point)
            if multiply(4, small) is not None:
                return small
        u += 1


@functools.cache
def _full_order_base() -> int:
    """The u-coordinate of BASE plus a point of order 8: a point of order 8 times ORDER."""
    return add(BASE, _small_point_generator())[0]


def _curve(u: int) -> int:
    return (u * u * u + A * u * u + u) % P


def _inverse(x: int) -> int:
    return pow(x % P, P - 2, P)


def _is_square(x: int) -> bool:
    x %= P
    return x == 0 or pow(x, (P - 1) // 2, P) == 1


def _sqrt(x: int) -> int:
    x %= P
    root = pow(x, (P + 3) // 8, P)
    if (root * root - x) % P:
        root = root * _SQRT_MINUS_ONE % P
    if (root * root - x) % P:
        raise ValueError("Not a square.")
    return root
