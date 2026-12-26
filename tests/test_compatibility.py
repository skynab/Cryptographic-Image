"""Images made by an earlier version must stay readable.

The files in tests/data were made once, with the real (default) Argon2 settings. They pin the whole
chain at once: encryption, key derivation, which spots each format uses, the shuffle, the codes and
the layout of header and payload. If one of these tests fails, a change has made existing images
unreadable. Don't regenerate the files to make it pass; fix the change instead, or bump the
format version and keep reading the old one.

- sample_v1.*: hiding layout 1 (Hamming codes over busy spots), made by step 7 of PLAN.md.
- sample_v2.*: hiding layout 2 (syndrome-trellis codes over all spots), made by step 8a.
- sample_key_v2.*: layout 2 in public-key mode, hidden for the public key of sample.key, made by
  step 8c. sample.key is a test key: its passphrase is below, so it protects nothing.
- sample_sturdy_v1.jpg: sturdy layout 1 (``stego.sturdy``), made by step 8d.
  sample_sturdy_v1_resaved.jpg is the same image as an app might pass it on: turned by 90 degrees
  and re-saved by Pillow at quality 75. sample_key_sturdy_v1.jpg: sturdy mode for sample.key.
- sample_sturdy_v2_*.jpg: sturdy layout 2 (``stego.shrinking``), made by step 10b, one for each size
  it survives shrinking to (640, 960, 1280). sample_sturdy_v2_960_shrunk.jpg is the 960 one as an
  app might pass it on: turned by 90 degrees, shrunk from 1200 to 1000 pixels (bilinear) and
  re-saved by Pillow at quality 75. sample_key_sturdy_v2_640.jpg: the same for sample.key.

All use version 1 of the encrypted format (``stego.crypto``), and the key file version 1 of its
format (``stego.keys``).
"""

from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from stego import core, keys
from stego.carriers import open_carrier
from stego.errors import NotFoundError

DATA = Path(__file__).parent / "data"
PASSPHRASE = "sample passphrase"
MESSAGES = {
    "v1": "Format v1 sample: meet at the café at 9.".encode(),
    "v2": "Layout 2 sample: meet at the café at 9.".encode(),
}
SAMPLES = ["sample_v1.png", "sample_v1.jpg", "sample_v2.png", "sample_v2.jpg"]


@pytest.mark.parametrize("name", SAMPLES)
def test_saved_sample_still_decodes(name):
    version = name.split("_")[1].split(".")[0]
    assert core.reveal(open_carrier(DATA / name), PASSPHRASE) == MESSAGES[version]


@pytest.mark.parametrize("name", SAMPLES)
def test_saved_sample_with_the_wrong_passphrase_finds_nothing(name):
    with pytest.raises(NotFoundError):
        core.reveal(open_carrier(DATA / name), "not the sample passphrase")


KEY_MESSAGE = "Key sample: meet at the café at 9.".encode()
KEY_PUBLIC = "pub1b7vc5twf27dsvdux6q6i3cwdtqpqxnl53la3fuwhinqgvsfuqindnakdka"


def test_saved_key_file_still_opens():
    assert keys.public_of(DATA / "sample.key") == KEY_PUBLIC
    private_key = keys.load(DATA / "sample.key", PASSPHRASE)
    assert keys.format_public(private_key.public_key().public_bytes_raw()) == KEY_PUBLIC


@pytest.mark.parametrize("name", ["sample_key_v2.png", "sample_key_v2.jpg"])
def test_saved_key_sample_still_decodes(name):
    private_key = keys.load(DATA / "sample.key", PASSPHRASE)
    assert core.reveal_with(open_carrier(DATA / name), private_key) == KEY_MESSAGE
    with pytest.raises(NotFoundError):
        core.reveal_with(open_carrier(DATA / name), X25519PrivateKey.generate())


STURDY_MESSAGE = "Sturdy sample: meet at the café at 9.".encode()


@pytest.mark.parametrize("name", ["sample_sturdy_v1.jpg", "sample_sturdy_v1_resaved.jpg"])
def test_saved_sturdy_sample_still_decodes(name):
    assert core.reveal(open_carrier(DATA / name), PASSPHRASE) == STURDY_MESSAGE
    with pytest.raises(NotFoundError):
        core.reveal(open_carrier(DATA / name), "not the sample passphrase")


def test_saved_sturdy_key_sample_still_decodes():
    private_key = keys.load(DATA / "sample.key", PASSPHRASE)
    carrier = open_carrier(DATA / "sample_key_sturdy_v1.jpg")
    assert core.reveal_with(carrier, private_key) == "Key sturdy sample: the café at 9.".encode()


SHRINKING_SAMPLES = [
    "sample_sturdy_v2_640.jpg",
    "sample_sturdy_v2_960.jpg",
    "sample_sturdy_v2_960_shrunk.jpg",
    "sample_sturdy_v2_1280.jpg",
]


@pytest.mark.parametrize("name", SHRINKING_SAMPLES)
def test_saved_shrinking_sample_still_decodes(name):
    assert core.reveal(open_carrier(DATA / name), PASSPHRASE) == "Shrinking sample: meet at the café at 9.".encode()
    with pytest.raises(NotFoundError):
        core.reveal(open_carrier(DATA / name), "not the sample passphrase")


def test_saved_shrinking_key_sample_still_decodes():
    private_key = keys.load(DATA / "sample.key", PASSPHRASE)
    carrier = open_carrier(DATA / "sample_key_sturdy_v2_640.jpg")
    assert core.reveal_with(carrier, private_key) == "Key shrinking sample: the café at 9.".encode()
