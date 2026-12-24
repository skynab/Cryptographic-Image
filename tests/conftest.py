import pytest

from stego.crypto import KdfParams


@pytest.fixture
def fast_kdf():
    """Cheap Argon2 settings so tests that derive many keys stay quick."""
    return KdfParams(time_cost=1, memory_cost_kib=1024, parallelism=1)
