"""Hiding and reading with a stand-in carrier, so the layout is tested apart from image formats."""

import os

import numpy as np
import pytest

from stego import core
from stego.errors import CapacityError, NotFoundError

PASS = "correct horse battery staple"
MESSAGE = "Meet at the café at 9. Bring the blue notebook.".encode()


class FakeCarrier:
    """Values 0..255 in a flat array; every value is a spot."""

    kind = "test"
    extensions = (".test",)
    safe_rate = 0.02
    warnings: list[str] = []

    def __init__(self, n=100_000, seed=0, costs=None):
        rng = np.random.default_rng(seed)
        self.values = rng.integers(0, 256, n).astype(np.int16)
        self.spot_costs = rng.random(n).astype(np.float32) if costs is None else costs.astype(np.float32)
        self.changed = np.zeros(n, dtype=bool)

    @property
    def usable_count(self):
        return len(self.values)

    @property
    def spot_count(self):
        return len(self.values)

    def lsbs(self):
        return (self.values & 1).astype(np.uint8)

    def costs(self):
        return self.spot_costs

    def change(self, spots, rng):
        assert len(np.unique(spots)) == len(spots), "a spot was changed twice"
        self.values[spots] += np.where(self.values[spots] == 255, -1, 1)
        self.changed[spots] = True
        return len(spots)

    def legacy_spots(self):
        return np.arange(0, len(self.values), 2)

    # Sturdy mode, which reading tries last, finds nothing in a blank 64x64 picture.
    sturdy_note = None
    size = (64, 64)

    def rgb(self):
        return np.full(self.size, 128, dtype=np.uint8)


@pytest.mark.parametrize("size", [1, 50, 150, "limit"])
def test_round_trip(size, fast_kdf):
    carrier = FakeCarrier()
    message = os.urandom(core.safe_capacity(carrier) if size == "limit" else size)
    result = core.hide(carrier, message, PASS, params=fast_kdf)
    assert result.values_changed == carrier.changed.sum()
    assert core.reveal(carrier, PASS, params=fast_kdf) == message


def test_changes_go_to_the_cheapest_spots(fast_kdf):
    rng = np.random.default_rng(1)
    cheap = rng.random(100_000) < 0.1
    carrier = FakeCarrier(costs=np.where(cheap, 1.0, 1000.0))
    core.hide(carrier, os.urandom(150), PASS, params=fast_kdf)
    assert carrier.changed.any()
    assert cheap[carrier.changed].all()


def test_reading_never_needs_the_costs(fast_kdf):
    carrier = FakeCarrier()
    core.hide(carrier, MESSAGE, PASS, params=fast_kdf)
    carrier.costs = None  # calling it would fail
    assert core.reveal(carrier, PASS, params=fast_kdf) == MESSAGE


def test_hiding_works_even_if_the_cheapest_spots_leave_blocks_empty(fast_kdf, monkeypatch):
    """Looking at too few candidates leaves some blocks without any; hiding then looks at all."""
    monkeypatch.setattr(core, "_CANDIDATES_PER_CELL", 0.001)
    carrier = FakeCarrier()
    core.hide(carrier, MESSAGE, PASS, params=fast_kdf)
    assert core.reveal(carrier, PASS, params=fast_kdf) == MESSAGE


def test_wrong_passphrase_and_untouched_carrier_find_nothing(fast_kdf):
    carrier = FakeCarrier()
    with pytest.raises(NotFoundError):
        core.reveal(carrier, PASS, params=fast_kdf)
    core.hide(carrier, MESSAGE, PASS, params=fast_kdf)
    with pytest.raises(NotFoundError):
        core.reveal(carrier, "wrong passphrase", params=fast_kdf)


def test_regions_are_part_of_the_format():
    assert core.prefix_region(1 << 20) == core.Region(start=0, blocks=304, width=431)
    assert core.payload_region(1 << 20, 1000) == core.Region(start=131_072, blocks=1000, width=917)
    region = core.Region(start=10, blocks=2, width=40)
    positions = np.array([9, 10, 41, 42, 49, 50, 89, 90])
    assert region.cells(positions).tolist() == [-1, 0, 31, 0, 7, 32 + 0, 32 + 7, -1]


def test_capacity_is_limited_by_safety_and_by_room():
    assert core.safe_capacity(FakeCarrier(100_000)) == 2000 // 8 - 54
    assert core.safe_capacity(FakeCarrier(9_000)) == 0  # too small for the salt and header


def test_too_big_a_message_is_refused(fast_kdf):
    carrier = FakeCarrier()
    with pytest.raises(CapacityError, match="too big"):
        core.hide(carrier, os.urandom(core.safe_capacity(carrier) + 1), PASS, params=fast_kdf)
