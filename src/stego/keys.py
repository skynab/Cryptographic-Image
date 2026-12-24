"""Key pairs for public-key mode: the private key file, and the public key people share.

A public key is written as ``pub1`` followed by 58 letters and digits (base32 of the 32-byte X25519
key and a 4-byte checksum). The checksum catches a mistyped or cut-off key, which would otherwise
hide a message nobody can read.

A private key file is a short text file:

    # Private key. Keep this file and its passphrase secret: ...
    public: pub1...
    private: v1:<base64 of salt(16) + encrypted private key(32) + tag(16)>

The private key is encrypted with ChaCha20-Poly1305 under a key from Argon2id over its passphrase
and salt, with the same settings as messages. The public key is authenticated together with it,
so it can be shown without the passphrase but not swapped for another. The file doesn't name this
tool.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
from os import PathLike
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

from stego.crypto import DEFAULT_KDF, KEY_SIZE, SALT_SIZE, KdfParams, passphrase_key
from stego.errors import StegoError
from stego.fileio import write_atomically

PUBLIC_PREFIX = "pub1"
_CHECKSUM_SIZE = 4
_PUBLIC_PATTERN = re.compile(rf"{PUBLIC_PREFIX}[a-z2-7]{{58}}")
_FILE_NOTE = (
    "# Private key. Keep this file and its passphrase secret: anyone with both can read messages "
    "meant for you. Without either, they can't be read at all."
)
_PRIVATE_VERSION = "v1"
_PRIVATE_AD = b"private key v1"
_NONCE = bytes(12)
_NOT_A_KEY_FILE = "{} isn't a private key file, or it is damaged."


# --- Public keys -----------------------------------------------------------------------------


def format_public(public_key: bytes) -> str:
    data = public_key + _checksum(public_key)
    return PUBLIC_PREFIX + base64.b32encode(data).decode("ascii").lower().rstrip("=")


def parse_public(text: str) -> bytes:
    """The 32-byte public key written in ``text``. Case and spaces don't matter."""
    cleaned = re.sub(r"\s+", "", text).lower()
    if not cleaned.startswith(PUBLIC_PREFIX):
        raise StegoError(f"A public key starts with {PUBLIC_PREFIX}. This doesn't look like one.")
    try:
        letters = cleaned[len(PUBLIC_PREFIX) :].upper()
        data = base64.b32decode(letters + "=" * (-len(letters) % 8))
    except binascii.Error:
        data = b""
    key, checksum = data[:KEY_SIZE], data[KEY_SIZE:]
    # The last letter carries 2 unused bits; requiring the one standard spelling catches a typo
    # there too.
    if len(data) != KEY_SIZE + _CHECKSUM_SIZE or checksum != _checksum(key) or format_public(key) != cleaned:
        raise StegoError("This public key is mistyped or incomplete. Copy it again from the sender.")
    return key


def read_public(source: str) -> bytes:
    """A public key given directly, or read from a file that contains one (such as a key file)."""
    path = Path(source)
    if not source.strip().lower().startswith(PUBLIC_PREFIX) and path.is_file():
        found = _PUBLIC_PATTERN.search(path.read_text(encoding="utf-8", errors="replace").lower())
        if found is None:
            raise StegoError(f"{source} doesn't contain a public key.")
        return parse_public(found.group())
    return parse_public(source)


def _checksum(public_key: bytes) -> bytes:
    return hashlib.blake2b(public_key, digest_size=_CHECKSUM_SIZE, person=b"public key v1").digest()


# --- Private key files -----------------------------------------------------------------------


def create(path: str | PathLike, passphrase: str, *, params: KdfParams = DEFAULT_KDF) -> str:
    """Make a new key pair, save the private key to ``path``, and return the public key's text."""
    private_key = X25519PrivateKey.generate()
    public = private_key.public_key().public_bytes_raw()
    salt = os.urandom(SALT_SIZE)
    cipher = ChaCha20Poly1305(passphrase_key(passphrase, salt, params))
    sealed = cipher.encrypt(_NONCE, private_key.private_bytes_raw(), _PRIVATE_AD + public)
    encoded = base64.b64encode(salt + sealed).decode("ascii")
    text = f"{_FILE_NOTE}\npublic: {format_public(public)}\nprivate: {_PRIVATE_VERSION}:{encoded}\n"
    write_atomically(path, text.encode("utf-8"))
    return format_public(public)


def public_of(path: str | PathLike) -> str:
    """The public key's text of a private key file. Needs no passphrase."""
    return format_public(_read(path)[0])


def load(path: str | PathLike, passphrase: str, *, params: KdfParams = DEFAULT_KDF) -> X25519PrivateKey:
    public, salt, sealed = _read(path)
    cipher = ChaCha20Poly1305(passphrase_key(passphrase, salt, params))
    try:
        private = cipher.decrypt(_NONCE, sealed, _PRIVATE_AD + public)
    except InvalidTag:
        raise StegoError("The passphrase for this key file is wrong, or the file is damaged.") from None
    return X25519PrivateKey.from_private_bytes(private)


def _read(path: str | PathLike) -> tuple[bytes, bytes, bytes]:
    fields = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        name, separator, value = line.partition(":")
        if separator and not line.startswith("#"):
            fields[name.strip().lower()] = value.strip()
    version, _, encoded = fields.get("private", "").partition(":")
    if "public" not in fields or version != _PRIVATE_VERSION:
        raise StegoError(_NOT_A_KEY_FILE.format(path))
    try:
        public = parse_public(fields["public"])
        data = base64.b64decode(encoded, validate=True)
    except (StegoError, binascii.Error):
        raise StegoError(_NOT_A_KEY_FILE.format(path)) from None
    if len(data) != SALT_SIZE + KEY_SIZE + 16:
        raise StegoError(_NOT_A_KEY_FILE.format(path))
    return public, data[:SALT_SIZE], data[SALT_SIZE:]
