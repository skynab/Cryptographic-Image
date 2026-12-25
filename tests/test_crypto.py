import os

import pytest

from stego import crypto
from stego.crypto import (
    HEADER_SIZE,
    OVERHEAD,
    SALT_SIZE,
    DecryptionError,
    KdfParams,
    UnsupportedFormatError,
    derive_position_key,
    pack,
    unpack,
)

PASS = "correct horse battery staple"

MESSAGES = {
    "empty": b"",
    "short": b"hi",
    "unicode": "Meet at the café at 9 ☕".encode(),
    "repetitive": b"attack at dawn. " * 200,
    "random": os.urandom(3000),
}


# --- Round trips -----------------------------------------------------------------------------


@pytest.mark.parametrize("message", MESSAGES.values(), ids=MESSAGES.keys())
def test_round_trip(message, fast_kdf):
    assert unpack(pack(message, PASS, params=fast_kdf), PASS, params=fast_kdf) == message


def test_bytes_after_the_message_are_ignored(fast_kdf):
    """Extraction will read more bits from the image than the message needs."""
    packed = pack(b"hello", PASS, params=fast_kdf)
    assert unpack(packed + os.urandom(500), PASS, params=fast_kdf) == b"hello"


def test_unicode_passphrase_forms_match(fast_kdf):
    composed, decomposed = "caf\u00e9", "cafe\u0301"  # both display as "café"
    assert composed != decomposed
    assert unpack(pack(b"hello", composed, params=fast_kdf), decomposed, params=fast_kdf) == b"hello"


def test_format_v1_test_vector_still_decodes():
    """Made once with format v1 and the default settings. If this fails, images made with
    earlier versions of the tool can no longer be read."""
    vector = bytes.fromhex(
        "f776c9df5178fc417df996b7746572063fae08beefbc40ae31c4d6042608fbc69efdc85c929775ae"
        "836531e3e856fc8f64e9457babc2ddec0de188667b8c618d47f11a4cfa72d526ed4b6a2c145b683a"
        "f4112c6a8b75ef778143b531068ec4dc6c1a5655"
    )
    expected = "Format v1 test vector: meet at the café at 9.".encode()
    assert unpack(vector, "test vector passphrase") == expected


def test_unpack_from_reads_only_what_it_needs(fast_kdf):
    message = os.urandom(100)
    packed = pack(message, PASS, params=fast_kdf)
    requests = []
    stream = iter([packed[: SALT_SIZE + HEADER_SIZE], packed[SALT_SIZE + HEADER_SIZE :]])

    def read(size):
        requests.append(size)
        return next(stream)

    assert crypto.unpack_from(read, PASS, params=fast_kdf) == message
    assert requests == [SALT_SIZE + HEADER_SIZE, len(message) + crypto.TAG_SIZE]


# --- Size and appearance ---------------------------------------------------------------------


@pytest.mark.parametrize("message", MESSAGES.values(), ids=MESSAGES.keys())
def test_packed_size_is_exact(message, fast_kdf):
    assert crypto.packed_size(message) == len(pack(message, PASS, params=fast_kdf))



def test_layout_sizes():
    assert (SALT_SIZE, HEADER_SIZE, OVERHEAD) == (16, 22, 54)


def test_short_message_is_stored_uncompressed(fast_kdf):
    assert len(pack(b"hi", PASS, params=fast_kdf)) == 2 + OVERHEAD


def test_repetitive_message_is_compressed(fast_kdf):
    message = MESSAGES["repetitive"]
    assert len(pack(message, PASS, params=fast_kdf)) < len(message) // 10


def test_same_message_packs_differently_each_time(fast_kdf):
    assert pack(b"hello", PASS, params=fast_kdf) != pack(b"hello", PASS, params=fast_kdf)


def test_packed_bytes_reveal_neither_message_nor_passphrase(fast_kdf):
    packed = pack(b"attack at dawn", PASS, params=fast_kdf)
    assert b"attack" not in packed
    assert PASS.encode() not in packed


# --- Failures --------------------------------------------------------------------------------


def test_wrong_passphrase_fails(fast_kdf):
    packed = pack(b"hello", PASS, params=fast_kdf)
    with pytest.raises(DecryptionError, match="No hidden message found"):
        unpack(packed, "wrong passphrase", params=fast_kdf)


def test_random_data_fails_the_same_way(fast_kdf):
    with pytest.raises(DecryptionError, match="No hidden message found"):
        unpack(os.urandom(1000), PASS, params=fast_kdf)


def test_too_little_data_fails_the_same_way(fast_kdf):
    with pytest.raises(DecryptionError, match="No hidden message found"):
        unpack(os.urandom(OVERHEAD - 1), PASS, params=fast_kdf)


def test_every_changed_byte_is_detected(fast_kdf):
    """Damage to the salt or header looks like "no message"; damage after that, which can only
    be seen with the right passphrase, is reported as damage."""
    packed = pack(b"meet at the usual place", PASS, params=fast_kdf)
    for i in range(len(packed)):
        damaged = bytearray(packed)
        damaged[i] ^= 0x01
        expected = "No hidden message found" if i < SALT_SIZE + HEADER_SIZE else "damaged"
        with pytest.raises(DecryptionError, match=expected):
            unpack(bytes(damaged), PASS, params=fast_kdf)


def test_cut_off_message_is_reported_as_incomplete(fast_kdf):
    packed = pack(os.urandom(100), PASS, params=fast_kdf)
    with pytest.raises(DecryptionError, match="incomplete"):
        unpack(packed[:-1], PASS, params=fast_kdf)


def test_kdf_settings_must_match(fast_kdf):
    packed = pack(b"hello", PASS, params=fast_kdf)
    other = KdfParams(time_cost=2, memory_cost_kib=1024, parallelism=1)
    with pytest.raises(DecryptionError):
        unpack(packed, PASS, params=other)


def test_newer_format_version_is_reported(fast_kdf, monkeypatch):
    monkeypatch.setattr(crypto, "FORMAT_VERSION", 2)
    packed = pack(b"hello", PASS, params=fast_kdf)
    monkeypatch.setattr(crypto, "FORMAT_VERSION", 1)
    with pytest.raises(UnsupportedFormatError):
        unpack(packed, PASS, params=fast_kdf)


def test_oversized_message_is_refused_when_decompressing(fast_kdf, monkeypatch):
    packed = pack(bytes(5000), PASS, params=fast_kdf)
    monkeypatch.setattr(crypto, "MAX_MESSAGE_SIZE", 1000)
    with pytest.raises(DecryptionError):
        unpack(packed, PASS, params=fast_kdf)


def test_empty_passphrase_is_rejected(fast_kdf):
    with pytest.raises(ValueError):
        pack(b"hello", "", params=fast_kdf)
    with pytest.raises(ValueError):
        unpack(os.urandom(100), "", params=fast_kdf)


# --- Position key ----------------------------------------------------------------------------


def test_position_key_is_repeatable_and_passphrase_specific(fast_kdf):
    key = derive_position_key(PASS, fast_kdf)
    assert len(key) == 32
    assert key == derive_position_key(PASS, fast_kdf)
    assert key != derive_position_key(PASS + "!", fast_kdf)
