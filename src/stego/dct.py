"""The 8x8 discrete cosine transform JPEG uses, for working with brightness in its units.

A JPEG stores each 8x8 block of pixels (minus 128) as 64 DCT values, each divided by its step in
the quantization table and rounded. The value times its step is the block's actual DCT value,
whatever the file's quality; ``to_blocks`` gives the same numbers from pixels.
"""

from __future__ import annotations

import numpy as np

_k, _n = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
MATRIX = np.sqrt(np.where(_k == 0, 1.0, 2.0) / 8) * np.cos((2 * _n + 1) * _k * np.pi / 16)
"""Row k is frequency k: a block's DCT values are MATRIX @ pixels @ MATRIX.T (orthonormal)."""


def to_pixels(blocks: np.ndarray) -> np.ndarray:
    """(rows, columns, 8, 8) DCT values -> (rows * 8, columns * 8) pixels, minus 128, in the
    values' precision (float32 halves the memory a large photo needs)."""
    rows, columns = blocks.shape[:2]
    matrix = MATRIX.astype(blocks.dtype)
    pixels = matrix.T @ blocks @ matrix
    return pixels.swapaxes(1, 2).reshape(rows * 8, columns * 8)


def to_blocks(pixels: np.ndarray) -> np.ndarray:
    """(rows * 8, columns * 8) pixels, minus 128 -> (rows, columns, 8, 8) DCT values."""
    rows, columns = pixels.shape[0] // 8, pixels.shape[1] // 8
    blocks = pixels[: rows * 8, : columns * 8].reshape(rows, 8, columns, 8).swapaxes(1, 2)
    matrix = MATRIX.astype(blocks.dtype)
    return matrix @ blocks @ matrix.T


def basis(rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """The 8x8 pixel pattern of DCT value (row, column), for each pair: (n, 8, 8)."""
    return MATRIX[rows][:, :, None] * MATRIX[columns][:, None, :]


LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)
"""How JPEG weighs red, green and blue into brightness (ITU-R BT.601, as JFIF uses it)."""


def luma_of(pixels: np.ndarray, *, color: bool) -> np.ndarray:
    """The brightness of decoded pixels as float32: from (..., 3) red, green and blue values, or
    grayscale values as they are."""
    if not color:
        return pixels.astype(np.float32)
    luma = pixels[..., 0].astype(np.float32) * LUMA_WEIGHTS[0]
    luma += pixels[..., 1].astype(np.float32) * LUMA_WEIGHTS[1]
    luma += pixels[..., 2].astype(np.float32) * LUMA_WEIGHTS[2]
    return luma
