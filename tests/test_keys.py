"""Public-key mode: the encrypted format, key files, public key text, and hiding in images."""

import io
import os

import pytest
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from stego import core, crypto, keys
from stego.errors import DecryptionError, NotFoundError, StegoError
from test_core import FakeCarrier

MESSAGE = "Meet at the café at 9. Bring the blue notebook.".encode()
PASS = "correct horse battery staple"


def public_of(private_key):
    return private_key.public_key().public_bytes_raw()


def unpack(data, private_key):
    return crypto.unpack_with(io.BytesIO(data).read, private_key)


# --- The encrypted format --------------------------------------------------------------------


@pytest.mark.parametrize("message", [b"", b"hi", MESSAGE, b"attack at dawn. " * 200, os.urandom(3000)])
def test_round_trip(message):
    me = X25519PrivateKey.generate()
    packed = crypto.pack_for(message, public_of(me))
    assert len(packed) == crypto.packed_size(message, for_key=True)
    assert unpack(packed + os.urandom(100), me) == message


def test_overhead_is_70_bytes():
    assert crypto.KEY_OVERHEAD == 70
    assert len(crypto.pack_for(b"hi", public_of(X25519PrivateKey.generate()))) == 2 + 70


def test_every_message_looks_different():
    recipient = public_of(X25519PrivateKey.generate())
    first, second = crypto.pack_for(MESSAGE, recipient), crypto.pack_for(MESSAGE, recipient)
    assert first[:32] != second[:32] and first[32:] != second[32:]


def test_another_key_finds_nothing():
    packed = crypto.pack_for(MESSAGE, public_of(X25519PrivateKey.generate()))
    with pytest.raises(NotFoundError, match="No hidden message for this key"):
        unpack(packed, X25519PrivateKey.generate())


def test_random_data_finds_nothing():
    with pytest.raises(NotFoundError):
        unpack(os.urandom(500), X25519PrivateKey.generate())


def test_every_changed_byte_is_noticed():
    me = X25519PrivateKey.generate()
    packed = crypto.pack_for(b"short message", public_of(me))
    for i in range(len(packed)):
        damaged = bytearray(packed)
        damaged[i] ^= 0x01
        with pytest.raises(DecryptionError):
            unpack(bytes(damaged), me)


def test_unusable_public_key_is_refused():
    with pytest.raises(StegoError, match="can't be used"):
        crypto.pack_for(MESSAGE, bytes(32))  # a point of small order: no shared secret


def test_key_positions_depend_on_the_public_key_only():
    a, b = public_of(X25519PrivateKey.generate()), public_of(X25519PrivateKey.generate())
    assert crypto.key_position_key(a) == crypto.key_position_key(a) != crypto.key_position_key(b)


# --- Public key text -------------------------------------------------------------------------


def test_public_key_text_round_trip():
    key = os.urandom(32)
    text = keys.format_public(key)
    assert text.startswith("pub1") and len(text) == 62
    assert keys.parse_public(text) == key
    assert keys.parse_public(f"  {text[:20].upper()} {text[20:]}\n") == key  # case and spaces


def test_pinned_public_key_text():
    """People keep and share these, so the text form must never change."""
    pinned = "pub1aaaqeayeaudaocajbifqydiob4ibceqtcqkrmfyydenbwha5dyputjdlz4"
    assert keys.format_public(bytes(range(32))) == pinned


def test_every_single_letter_typo_is_caught():
    text = keys.format_public(os.urandom(32))
    for i in range(4, len(text)):
        for letter in "abcdefghijklmnopqrstuvwxyz234567":
            if letter != text[i]:
                with pytest.raises(StegoError):
                    keys.parse_public(text[:i] + letter + text[i + 1 :])


@pytest.mark.parametrize("change", [lambda t: t[:-1], lambda t: t + "a", lambda t: "pub2" + t[4:]])
def test_cut_off_or_wrong_kind_of_keys_are_caught(change):
    with pytest.raises(StegoError):
        keys.parse_public(change(keys.format_public(os.urandom(32))))


def test_public_key_from_a_file(tmp_path):
    key = os.urandom(32)
    sent = tmp_path / "friend.pub"
    sent.write_text(f"Hi! Here's my key:\n{keys.format_public(key)}\n")
    assert keys.read_public(str(sent)) == key
    (tmp_path / "empty.txt").write_text("nothing here")
    with pytest.raises(StegoError, match="doesn't contain a public key"):
        keys.read_public(str(tmp_path / "empty.txt"))


# --- Private key files -----------------------------------------------------------------------


def test_key_file_round_trip(tmp_path, fast_kdf):
    path = tmp_path / "private.key"
    public = keys.create(path, PASS, params=fast_kdf)
    assert keys.public_of(path) == public
    private_key = keys.load(path, PASS, params=fast_kdf)
    assert keys.format_public(public_of(private_key)) == public
    assert keys.read_public(str(path)) == keys.parse_public(public)  # a key file can be "sent" too


def test_key_file_needs_its_passphrase(tmp_path, fast_kdf):
    path = tmp_path / "private.key"
    keys.create(path, PASS, params=fast_kdf)
    with pytest.raises(StegoError, match="passphrase for this key file is wrong"):
        keys.load(path, "wrong passphrase", params=fast_kdf)


def test_key_file_public_key_cant_be_swapped(tmp_path, fast_kdf):
    path = tmp_path / "private.key"
    public = keys.create(path, PASS, params=fast_kdf)
    other = keys.format_public(os.urandom(32))
    path.write_text(path.read_text().replace(public, other))
    with pytest.raises(StegoError):
        keys.load(path, PASS, params=fast_kdf)


def test_key_file_is_plain_text_and_doesnt_name_the_tool(tmp_path, fast_kdf):
    path = tmp_path / "private.key"
    keys.create(path, PASS, params=fast_kdf)
    text = path.read_text(encoding="ascii").lower()
    assert "stego" not in text and "cryptographic" not in text
    assert len(text.splitlines()) == 3


@pytest.mark.parametrize("content", ["", "hello", "public: pub1abc\nprivate: v1:xyz"])
def test_damaged_key_files_are_refused(content, tmp_path, fast_kdf):
    path = tmp_path / "private.key"
    path.write_text(content)
    with pytest.raises(StegoError, match="isn't a private key file"):
        keys.load(path, PASS, params=fast_kdf)


# --- Hiding in images ------------------------------------------------------------------------


def test_hide_for_a_key_and_read_with_it():
    carrier = FakeCarrier()
    me = X25519PrivateKey.generate()
    result = core.hide_for(carrier, MESSAGE, public_of(me))
    assert result.hidden_bytes == crypto.packed_size(MESSAGE, for_key=True)
    assert core.reveal_with(carrier, me) == MESSAGE


def test_messages_for_a_key_and_with_a_passphrase_dont_mix(fast_kdf):
    carrier = FakeCarrier()
    me = X25519PrivateKey.generate()
    core.hide_for(carrier, MESSAGE, public_of(me))
    with pytest.raises(NotFoundError):
        core.reveal(carrier, PASS, params=fast_kdf)
    with pytest.raises(NotFoundError):
        core.reveal_with(carrier, X25519PrivateKey.generate())

    other = FakeCarrier(seed=1)
    core.hide(other, MESSAGE, PASS, params=fast_kdf)
    with pytest.raises(NotFoundError):
        core.reveal_with(other, me)


def test_capacity_for_a_key_is_16_bytes_less():
    carrier = FakeCarrier()
    assert core.safe_capacity(carrier, for_key=True) == core.safe_capacity(carrier) - 16
    limit = core.safe_capacity(carrier, for_key=True)
    core.check_fits(carrier, os.urandom(limit), for_key=True)
    with pytest.raises(StegoError, match="too big"):
        core.check_fits(carrier, os.urandom(limit + 1), for_key=True)
