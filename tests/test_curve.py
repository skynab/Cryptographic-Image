import os

import pytest
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey

from stego import curve


def public_bytes(private: bytes) -> bytes:
    return X25519PrivateKey.from_private_bytes(private).public_key().public_bytes_raw()


def test_base_point_lies_on_the_curve_and_has_the_large_order():
    u, v = curve.BASE
    assert (v * v - curve._curve(u)) % curve.P == 0
    assert curve.multiply(curve.ORDER, curve.BASE) is None


def test_multiplying_matches_the_x25519_library():
    for _ in range(10):
        private = os.urandom(32)
        u, _ = curve.multiply(curve.clamp(private), curve.BASE)
        assert u.to_bytes(32, "little") == public_bytes(private)


def test_ladder_matches_the_x25519_library():
    for _ in range(10):
        private = os.urandom(32)
        assert curve.ladder(curve.clamp(private), 9).to_bytes(32, "little") == public_bytes(private)
    assert curve.ladder(curve.ORDER, 9) is None


def test_full_order_base_point_has_order_8_times_the_large_order():
    u = curve._full_order_base()
    assert curve.ladder(8 * curve.ORDER, u) is None
    assert curve.ladder(4 * curve.ORDER, u) is not None
    assert curve.ladder(8, u) is not None


def test_small_points_have_order_8():
    small = curve._small_point_generator()
    assert curve.multiply(8, small) is None
    assert curve.multiply(4, small) is not None


def test_disguised_keys_give_the_same_shared_secret():
    for _ in range(10):
        recipient = X25519PrivateKey.generate()
        private, disguised = curve.hidden_key_pair()
        one_time = X25519PublicKey.from_public_bytes(curve.public_key_from_representative(disguised))
        sender_view = X25519PrivateKey.from_private_bytes(private).exchange(recipient.public_key())
        assert recipient.exchange(one_time) == sender_view


def test_disguised_keys_are_dirty():
    """Plain X25519 keys all lie in the large subgroup; these must not, or they'd stand out."""
    outside = 0
    for _ in range(40):
        _, disguised = curve.hidden_key_pair()
        u = int.from_bytes(curve.public_key_from_representative(disguised), "little")
        if curve.ladder(curve.ORDER, u) is not None:
            outside += 1
    assert outside >= 25  # 35 expected (7 in 8); fewer than 25 is a 1-in-a-million fluke


def test_disguised_keys_look_random():
    keys = [curve.hidden_key_pair()[1] for _ in range(200)]
    bits = [(int.from_bytes(key, "little") >> i) & 1 for key in keys for i in range(256)]
    assert 0.47 < sum(bits) / len(bits) < 0.53
    top = [key[31] >> 6 for key in keys]  # the two filler bits
    assert set(top) == {0, 1, 2, 3}
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize("branch", [0, 1])
def test_representatives_map_back_to_their_point(branch):
    found = 0
    for _ in range(60):
        u = curve.ladder(curve.clamp(os.urandom(32)), 9)
        r = curve._representative(u, branch=branch)
        if r is None:
            continue
        found += 1
        assert r < 2**curve.REPRESENTATIVE_BITS
        decoded = curve.public_key_from_representative(r.to_bytes(32, "little"))
        assert int.from_bytes(decoded, "little") == u
    assert 15 < found < 45  # about half of all points have a representative


def test_any_32_bytes_decode_to_a_point_on_the_curve():
    for _ in range(50):
        u = int.from_bytes(curve.public_key_from_representative(os.urandom(32)), "little")
        assert curve.lift(u) is not None
