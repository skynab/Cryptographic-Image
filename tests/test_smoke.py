"""Smoke tests: the dependencies load on this Python and do what later steps rely on."""

import jpeglib
import numpy as np
import pytest
from PIL import Image

from stego.cli import build_parser


@pytest.fixture
def sample_jpeg(tmp_path):
    """A small, slightly noisy photo-like JPEG."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:96, 0:128]
    base = np.stack([x * 2, y * 2, x + y], axis=-1).astype(np.float64)
    pixels = np.clip(base + rng.normal(0, 12, base.shape), 0, 255).astype(np.uint8)
    path = tmp_path / "sample.jpg"
    Image.fromarray(pixels).save(path, quality=90)
    return path


def test_jpeg_coefficients_round_trip_losslessly(sample_jpeg, tmp_path):
    original = jpeglib.read_dct(str(sample_jpeg))
    out = tmp_path / "copy.jpg"
    original.write_dct(str(out))
    copy = jpeglib.read_dct(str(out))

    for channel in ("Y", "Cb", "Cr"):
        np.testing.assert_array_equal(getattr(copy, channel), getattr(original, channel))
    np.testing.assert_array_equal(copy.qt, original.qt)


def test_single_coefficient_change_is_stored_exactly(sample_jpeg, tmp_path):
    """Step 5 depends on this: a +-1 change to one coefficient survives saving, and nothing else moves."""
    jpeg = jpeglib.read_dct(str(sample_jpeg))
    before = jpeg.Y.copy()
    jpeg.Y[1, 2, 0, 1] += 1  # one AC coefficient in one 8x8 block
    out = tmp_path / "changed.jpg"
    jpeg.write_dct(str(out))

    after = jpeglib.read_dct(str(out)).Y
    changed = np.argwhere(after != before)
    assert changed.tolist() == [[1, 2, 0, 1]]
    assert after[1, 2, 0, 1] - before[1, 2, 0, 1] == 1


def test_crypto_primitives_available():
    from argon2.low_level import Type, hash_secret_raw
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

    key = hash_secret_raw(
        b"passphrase", b"0123456789abcdef",
        time_cost=1, memory_cost=8 * 1024, parallelism=1, hash_len=32, type=Type.ID,
    )
    aead = ChaCha20Poly1305(key)
    nonce = bytes(12)
    assert aead.decrypt(nonce, aead.encrypt(nonce, b"hello", None), None) == b"hello"


def test_cli_parses_embed_command():
    args = build_parser().parse_args(["embed", "in.jpg", "-o", "out.jpg", "-m", "hi"])
    assert (args.cover, args.output, args.message) == ("in.jpg", "out.jpg", "hi")
