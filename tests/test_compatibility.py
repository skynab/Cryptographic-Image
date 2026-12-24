"""Images made by an earlier version must stay readable.

The files in tests/data were made once, with the real (default) Argon2 settings. They pin the whole
chain at once: encryption, key derivation, which spots each format uses, the shuffle, the codes and
the layout of header and payload. If one of these tests fails, a change has made existing images
unreadable. Don't regenerate the files to make it pass; fix the change instead, or bump the
format version and keep reading the old one.

- sample_v1.*: hiding layout 1 (Hamming codes over busy spots), made by step 7 of PLAN.md.
- sample_v2.*: hiding layout 2 (syndrome-trellis codes over all spots), made by step 8.

Both use version 1 of the encrypted format (``stego.crypto``).
"""

from pathlib import Path

import pytest

from stego import core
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
