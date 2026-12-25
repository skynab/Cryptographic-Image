"""Hiding reports how far along it is (``stego.progress``), for the progress line and bar."""

import io
import sys

import numpy as np
import pytest

from images import natural_like
from stego import core, progress, stc
from stego.carriers import open_carrier
from stego.cli import main

PASS = "correct horse battery staple"


@pytest.fixture(scope="module")
def photo(tmp_path_factory):
    path = tmp_path_factory.mktemp("progress") / "photo.jpg"
    natural_like((640, 480), seed=6).save(path, quality=92)
    return path


@pytest.mark.parametrize("sturdy", [False, True])
def test_hiding_reports_shares_that_grow_to_one(photo, fast_kdf, sturdy):
    shares = []
    carrier = open_carrier(photo)
    message = np.random.default_rng(0).bytes(core.safe_capacity(carrier, sturdy=sturdy))
    core.hide(carrier, message, PASS, params=fast_kdf, sturdy=sturdy, progress=shares.append)
    assert len(shares) >= 5 and shares == sorted(shares)
    assert 0 < shares[0] < 0.1 and shares[-1] == 1.0


def test_parts_map_onto_their_share_of_the_whole():
    shares = []
    middle = progress.part(shares.append, 0.2, 0.6)
    for share in (0.0, 0.5, 1.0, 2.0):
        middle(share)
    assert shares == pytest.approx([0.2, 0.4, 0.6, 0.6])
    assert progress.part(None, 0, 1) is progress.nothing


def test_the_trellis_code_reports_each_batch_of_segments():
    rng = np.random.default_rng(0)
    blocks = 100 * stc.SEGMENT  # 100 segments: batches of 32, 32, 32 and 4
    costs = rng.random((blocks, stc.TYPES))
    shares = []
    stc.solve_together([(costs, rng.integers(0, 2, blocks))], shares.append)
    assert shares == [0.32, 0.64, 0.96, 1.0]


class Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize("terminal", [True, False])
def test_the_command_line_shows_progress_only_on_a_terminal(photo, tmp_path, monkeypatch, capsys, terminal):
    monkeypatch.setattr("getpass.getpass", lambda prompt="": PASS)
    errors = Terminal() if terminal else io.StringIO()
    monkeypatch.setattr(sys, "stderr", errors)
    assert main(["embed", str(photo), "-o", str(tmp_path / "out.jpg"), "-m", "hi", "--sturdy"]) == 0
    written = errors.getvalue()
    if terminal:
        assert "\rHiding the message… 100%" in written
        assert written.endswith("\r")  # the line is cleared again before the summary
    else:
        assert written == ""
    assert "Hid 2 bytes" in capsys.readouterr().out
