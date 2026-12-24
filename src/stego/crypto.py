"""Encryption, and the exact bytes that get hidden in an image.

Layout of a packed message. Every byte looks random; nothing is stored in plaintext.

    salt     16 bytes   random, new for every message
    header   22 bytes   ChaCha20-Poly1305(header_key):  version(1) flags(1) length(4) + tag(16)
    payload  n+16 bytes ChaCha20-Poly1305(payload_key): the message (zlib-compressed when
                        that makes it smaller) + tag(16)

Both keys come from one Argon2id run over (passphrase, salt). Because the salt is new every
time, each key encrypts exactly one thing, so a fixed all-zero nonce is safe and no nonce has
to be stored. The payload is authenticated together with the header, so the two can't be
mixed and matched.

A wrong passphrase, an image with no message, and random data all fail the same way, so
someone without the passphrase can never confirm a message is there. Only after the header
decrypts (which needs the right passphrase) do the errors get more specific.

Public-key mode, for a recipient's X25519 public key instead of a shared passphrase, differs only
in the first field and in where the keys come from:

    key      32 bytes   the sender's one-time public key, disguised as random bytes
                        (``stego.curve``), new for every message
    header   22 bytes   as above
    payload  n+16 bytes as above

Both keys come from HKDF-SHA256 over the X25519 shared secret of the one-time key and the
recipient's key, bound to both public keys. Only the holder of the recipient's private key can
work them out; to anyone else, the first field is 32 random bytes.
"""

from __future__ import annotations

import hashlib
import io
import os
import struct
import unicodedata
import zlib
from collections.abc import Callable
from dataclasses import dataclass

from argon2.low_level import Type, hash_secret_raw
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from stego import curve
from stego.errors import DecryptionError, NotFoundError, StegoError, UnsupportedFormatError

FORMAT_VERSION = 1
FLAG_COMPRESSED = 0x01

SALT_SIZE = 16
KEY_SIZE = 32
TAG_SIZE = 16
_NONCE = bytes(12)
_HEADER = struct.Struct(">BBI")  # version, flags, length of the (compressed) message
HEADER_SIZE = _HEADER.size + TAG_SIZE
OVERHEAD = SALT_SIZE + HEADER_SIZE + TAG_SIZE  # bytes added on top of the (compressed) message
KEY_OVERHEAD = KEY_SIZE + HEADER_SIZE + TAG_SIZE  # the same in public-key mode

MAX_MESSAGE_SIZE = 64 * 1024 * 1024  # refuse to decompress beyond this (zip-bomb guard)

# The position key has to be derived before the per-message salt has been read, so it uses a
# fixed, tool-specific salt instead.
_POSITION_SALT = b"cryptographic-image/positions/v1"
_KEY_INFO = b"cryptographic-image/public-key/v1"

_NOT_FOUND = {
    "passphrase": "No hidden message found, or the passphrase is wrong.",
    "key": "No hidden message for this key found.",
}
_INCOMPLETE = (
    "Found a message for this {}, but it is incomplete. "
    "The image may have been cropped, resized or re-saved."
)
_DAMAGED = "Found a message for this {}, but it is damaged. The image may have been edited or re-saved."
_NEWER = "Found a message for this {}, but it was made by a newer version of this tool."


@dataclass(frozen=True)
class KdfParams:
    """Argon2id cost settings. The same values must be used to pack and to unpack.

    The defaults follow the second recommended option in RFC 9106 (64 MiB, 3 passes, 4 lanes).
    """

    time_cost: int = 3
    memory_cost_kib: int = 64 * 1024
    parallelism: int = 4


DEFAULT_KDF = KdfParams()


def _passphrase_bytes(passphrase: str) -> bytes:
    if not passphrase:
        raise ValueError("The passphrase must not be empty.")
    # NFC so that the same visible passphrase gives the same bytes on every system
    # (e.g. "é" typed as one character or as "e" plus an accent).
    return unicodedata.normalize("NFC", passphrase).encode("utf-8")


def _argon2(secret: bytes, salt: bytes, length: int, params: KdfParams) -> bytes:
    return hash_secret_raw(
        secret,
        salt,
        time_cost=params.time_cost,
        memory_cost=params.memory_cost_kib,
        parallelism=params.parallelism,
        hash_len=length,
        type=Type.ID,
    )


def _message_ciphers(secret: bytes, salt: bytes, params: KdfParams):
    material = _argon2(secret, salt, 2 * KEY_SIZE, params)
    return ChaCha20Poly1305(material[:KEY_SIZE]), ChaCha20Poly1305(material[KEY_SIZE:])


def passphrase_key(passphrase: str, salt: bytes, params: KdfParams = DEFAULT_KDF) -> bytes:
    """A 32-byte key from a passphrase and salt (Argon2id), for encrypting other things with."""
    return _argon2(_passphrase_bytes(passphrase), salt, KEY_SIZE, params)


def derive_position_key(passphrase: str, params: KdfParams = DEFAULT_KDF) -> bytes:
    """The 32-byte key that decides how an image's spots carry the hidden bytes."""
    return _argon2(_passphrase_bytes(passphrase), _POSITION_SALT, KEY_SIZE, params)


def key_position_key(public_key: bytes) -> bytes:
    """The same for messages hidden for ``public_key``. The receiver has to find the one-time
    key before anything else, so this depends on the recipient's public key alone."""
    return hashlib.blake2b(public_key, digest_size=KEY_SIZE, person=b"key positions v1").digest()


def _key_ciphers(shared: bytes, disguised: bytes, recipient: bytes):
    info = _KEY_INFO + disguised + recipient
    material = HKDF(hashes.SHA256(), 2 * KEY_SIZE, salt=None, info=info).derive(shared)
    return ChaCha20Poly1305(material[:KEY_SIZE]), ChaCha20Poly1305(material[KEY_SIZE:])


def _compress(message: bytes) -> tuple[bytes, int]:
    compressed = zlib.compress(message, level=9)
    if len(compressed) < len(message):
        return compressed, FLAG_COMPRESSED
    return message, 0


def packed_size(message: bytes, *, for_key: bool = False) -> int:
    """How many bytes ``pack(message, ...)``, or ``pack_for`` if ``for_key``, will return."""
    return len(_compress(message)[0]) + (KEY_OVERHEAD if for_key else OVERHEAD)


def pack(message: bytes, passphrase: str, *, params: KdfParams = DEFAULT_KDF) -> bytes:
    """Encrypt ``message`` into the byte layout described at the top of this module."""
    secret = _passphrase_bytes(passphrase)
    _check_size(message)
    salt = os.urandom(SALT_SIZE)
    return salt + _seal(message, *_message_ciphers(secret, salt, params))


def pack_for(message: bytes, recipient: bytes) -> bytes:
    """Encrypt ``message`` for whoever holds the private key of ``recipient`` (32 bytes)."""
    _check_size(message)
    one_time, disguised = curve.hidden_key_pair()
    try:
        shared = X25519PrivateKey.from_private_bytes(one_time).exchange(
            X25519PublicKey.from_public_bytes(recipient)
        )
    except ValueError:  # the wrong length, or one of the few points that give no shared secret
        raise StegoError("This public key can't be used: it isn't a real key.") from None
    return disguised + _seal(message, *_key_ciphers(shared, disguised, recipient))


def _check_size(message: bytes) -> None:
    if len(message) > MAX_MESSAGE_SIZE:
        raise ValueError(f"Messages are limited to {MAX_MESSAGE_SIZE} bytes.")


def _seal(message: bytes, header_cipher: ChaCha20Poly1305, payload_cipher: ChaCha20Poly1305) -> bytes:
    body, flags = _compress(message)
    header = header_cipher.encrypt(_NONCE, _HEADER.pack(FORMAT_VERSION, flags, len(body)), None)
    return header + payload_cipher.encrypt(_NONCE, body, header)


def unpack(data: bytes, passphrase: str, *, params: KdfParams = DEFAULT_KDF) -> bytes:
    """Recover the message from ``data``, which may continue past the end of the packed bytes.

    Raises DecryptionError if nothing can be recovered.
    """
    return unpack_from(io.BytesIO(data).read, passphrase, params=params)


def unpack_from(
    read: Callable[[int], bytes], passphrase: str, *, params: KdfParams = DEFAULT_KDF
) -> bytes:
    """Like ``unpack``, but pulls bytes on demand.

    ``read(n)`` must return the next n bytes, or fewer if the source runs out. It is called
    twice at most: once for the salt and header, then once for exactly the payload, so
    extraction never reads more of an image than the message occupies.
    """
    secret = _passphrase_bytes(passphrase)
    return _open(read, SALT_SIZE, lambda salt: _message_ciphers(secret, salt, params), "passphrase")


def unpack_with(read: Callable[[int], bytes], private_key: X25519PrivateKey) -> bytes:
    """``unpack_from`` for a message hidden with ``pack_for`` for this private key's public key."""
    own = private_key.public_key().public_bytes_raw()

    def ciphers(disguised: bytes):
        one_time = X25519PublicKey.from_public_bytes(curve.public_key_from_representative(disguised))
        try:
            shared = private_key.exchange(one_time)
        except ValueError:  # random bytes that happen to decode to a point without a shared secret
            raise NotFoundError(_NOT_FOUND["key"]) from None
        return _key_ciphers(shared, disguised, own)

    return _open(read, KEY_SIZE, ciphers, "key")


def _open(read: Callable[[int], bytes], first_size: int, ciphers_for, subject: str) -> bytes:
    """Read and decrypt a packed message whose first field (salt or one-time key) is
    ``first_size`` bytes; ``ciphers_for(first field)`` gives the header and payload ciphers."""
    prefix = read(first_size + HEADER_SIZE)
    if len(prefix) < first_size + HEADER_SIZE:
        raise NotFoundError(_NOT_FOUND[subject])

    first, header = prefix[:first_size], prefix[first_size:]
    header_cipher, payload_cipher = ciphers_for(first)
    try:
        version, flags, body_len = _HEADER.unpack(header_cipher.decrypt(_NONCE, header, None))
    except InvalidTag:
        raise NotFoundError(_NOT_FOUND[subject]) from None

    # From here on the passphrase or key is known to be right.
    if version != FORMAT_VERSION or flags & ~FLAG_COMPRESSED:
        raise UnsupportedFormatError(_NEWER.format(subject))

    payload = read(body_len + TAG_SIZE)
    if len(payload) < body_len + TAG_SIZE:
        raise DecryptionError(_INCOMPLETE.format(subject))
    try:
        body = payload_cipher.decrypt(_NONCE, payload, header)
    except InvalidTag:
        raise DecryptionError(_DAMAGED.format(subject)) from None

    if not flags & FLAG_COMPRESSED:
        return body
    inflater = zlib.decompressobj()
    message = inflater.decompress(body, MAX_MESSAGE_SIZE + 1)
    if len(message) > MAX_MESSAGE_SIZE or not inflater.eof:
        raise DecryptionError(_DAMAGED.format(subject))
    return message
