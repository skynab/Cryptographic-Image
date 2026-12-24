"""Images made by an earlier version must stay readable.

The files in tests/data were made once, with the real (default) Argon2 settings. They pin the whole
chain at once: encryption, key derivation, which spots each format uses, the shuffle, the matrix
codes and the layout of header and payload. If one of these tests fails, a change has made existing
images unreadable. Don't regenerate the files to make it pass; fix the change instead, or bump the
format version and keep reading the old one.
"""

from pathlib import Path

import pytest

from stego import core
from stego.carriers import open_carrier

DATA = Path(__file__).parent / "data"
PASSPHRASE = "sample passphrase"
MESSAGE = "Format v1 sample: meet at the café at 9.".encode()


@pytest.mark.parametrize("name", ["sample_v1.png", "sample_v1.jpg"])
def test_saved_sample_still_decodes(name):
    assert core.reveal(open_carrier(DATA / name), PASSPHRASE) == MESSAGE
