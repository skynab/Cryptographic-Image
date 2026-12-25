"""How noticeable a change of one would be at each spot: the costs the trellis code minimizes.

Only the sender computes costs, from the original image. The receiver never needs them, so they can
use anything in the image, and may change from one version of the tool to the next without making
existing images unreadable.

Both are established methods from steganography research, chosen because they are simple, fast
and hold up well against modern detectors:

- PNG pixels: HILL (Li, Wang, Huang and Ni, 2014). A high-pass filter measures how much each pixel
  differs from what its neighbors predict. Where that is large (texture, noise, edges), changes
  are cheap. The costs are then spread out over a 15x15 area so that changes cluster in whole
  textured regions rather than on single noisy pixels.
- JPEG coefficients: UERD (Guo, Ni, Su, Tang and Shi, 2015). A block's energy is the sum of its
  AC values weighted by their quantization steps. Changing a coefficient costs its quantization
  step (the size of the change in the picture) divided by the energy of its block and, weighted
  by a quarter, its eight neighbors. Busy blocks are cheap; smooth blocks are expensive, and a
  smooth block surrounded by smooth blocks almost never changes.
"""

from __future__ import annotations

import numpy as np

# A floor on how busy a spot counts as. Flat areas would otherwise cost infinitely much; with it,
# they cost so much more than anywhere else that they are only changed if nothing else is left.
_FLAT_PIXELS = 1e-4
_FLAT_BLOCKS = 1e-2

_HIGH_PASS = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float64)


def hill(channel: np.ndarray) -> np.ndarray:
    """Costs for changing each value of one color channel, (height, width) -> float32."""
    height, width = channel.shape
    padded = np.pad(channel.astype(np.float64), 1, mode="symmetric")
    residual = sum(
        _HIGH_PASS[i, j] * padded[i : i + height, j : j + width] for i in range(3) for j in range(3)
    )
    busy = _box_mean(np.abs(residual), 3)
    return _box_mean(1.0 / np.maximum(busy, _FLAT_PIXELS), 15).astype(np.float32)


def uerd(blocks: np.ndarray, quantization: np.ndarray) -> np.ndarray:
    """Costs for changing each AC coefficient of one channel by one.

    ``blocks`` is (rows, columns, 8, 8) quantized coefficients and ``quantization`` the channel's
    (8, 8) table. Returns (rows * columns, 63) float32 costs, AC values in the order they follow DC.
    """
    rows, columns = blocks.shape[:2]
    steps = quantization.reshape(64).astype(np.float64)
    magnitudes = np.abs(blocks.reshape(rows, columns, 64).astype(np.float64))
    energy = (magnitudes[..., 1:] * steps[1:]).sum(axis=2)
    padded = np.pad(energy, 1)
    around = sum(
        padded[i : i + rows, j : j + columns] for i in range(3) for j in range(3) if (i, j) != (1, 1)
    )
    local = np.maximum(energy + 0.25 * around, _FLAT_BLOCKS)
    return (steps[None, 1:] / local.reshape(-1, 1)).astype(np.float32)


def _box_mean(values: np.ndarray, size: int) -> np.ndarray:
    """The mean over a size x size square around each value, mirroring the image at its edges."""
    half = size // 2
    padded = np.pad(values, half, mode="symmetric")
    sums = np.cumsum(np.pad(padded, ((1, 0), (0, 0))), axis=0)
    sums = sums[size:] - sums[:-size]
    sums = np.cumsum(np.pad(sums, ((0, 0), (1, 0))), axis=1)
    return (sums[:, size:] - sums[:, :-size]) / (size * size)
