import numpy as np
import pytest

from stego import costs


# --- HILL (PNG pixels) -----------------------------------------------------------------------


def test_hill_makes_noisy_areas_cheap_and_smooth_areas_expensive():
    rng = np.random.default_rng(0)
    channel = np.full((64, 128), 120.0)
    channel[:, 64:] += rng.normal(0, 20, (64, 64))
    cost = costs.hill(np.clip(channel, 0, 255).astype(np.uint8))
    assert cost.shape == (64, 128) and cost.dtype == np.float32
    assert np.median(cost[:, :48]) > 100 * np.median(cost[:, 80:])


def test_hill_counts_smooth_gradients_as_smooth():
    """The high-pass filter ignores steady slopes, so a gradient costs as much as a flat area."""
    gradient = np.tile(np.arange(100, dtype=np.uint8), (40, 1))
    np.testing.assert_allclose(costs.hill(gradient), costs.hill(np.full((40, 100), 7, np.uint8)))


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (5, 40)])
def test_hill_works_on_tiny_images(shape):
    cost = costs.hill(np.random.default_rng(1).integers(0, 256, shape).astype(np.uint8))
    assert cost.shape == shape and np.isfinite(cost).all() and (cost > 0).all()


def test_box_mean():
    values = np.random.default_rng(2).random((9, 13))
    for size in (3, 15):
        padded = np.pad(values, size // 2, mode="symmetric")
        expected = [[padded[i : i + size, j : j + size].mean() for j in range(13)] for i in range(9)]
        np.testing.assert_allclose(costs._box_mean(values, size), expected)


# --- UERD (JPEG coefficients) ----------------------------------------------------------------


def blocks_with_energy(energies, rows=3, columns=3):
    """Blocks whose only AC value (position 1) is ``energy``; the rest of each block is zero."""
    blocks = np.zeros((rows, columns, 8, 8), dtype=np.int16)
    blocks[..., 0, 0] = 50  # DC values never count
    blocks[..., 0, 1] = np.asarray(energies).reshape(rows, columns)
    return blocks


def test_uerd_cost_is_the_step_over_the_local_energy():
    quantization = np.arange(1, 65).reshape(8, 8)
    blocks = blocks_with_energy([0, 0, 0, 0, 4, 0, 0, 0, 0])
    cost = costs.uerd(blocks, quantization)
    assert cost.shape == (9, 63) and cost.dtype == np.float32
    middle = 4 * 2  # its value 4 times its step 2
    np.testing.assert_allclose(cost[4], quantization.reshape(64)[1:] / middle, rtol=1e-6)
    np.testing.assert_allclose(cost[0], quantization.reshape(64)[1:] / (0.25 * middle), rtol=1e-6)


def test_uerd_busy_blocks_are_cheaper():
    quantization = np.full((8, 8), 4)
    cost = costs.uerd(blocks_with_energy([1, 1, 1, 1, 9, 1, 1, 1, 1]), quantization)
    assert cost[4].max() < cost[[0, 2, 6, 8]].min()


def test_uerd_flat_areas_are_expensive_but_finite():
    quantization = np.full((8, 8), 4)
    cost = costs.uerd(blocks_with_energy([0] * 9), quantization)
    assert np.isfinite(cost).all()
    busy = costs.uerd(blocks_with_energy([20] * 9), quantization)
    assert cost.min() > 1000 * busy.max()
