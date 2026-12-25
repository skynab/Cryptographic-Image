"""Generated test images."""

import numpy as np
from PIL import Image


def photo_like(mode: str = "RGB", size: tuple[int, int] = (320, 240), seed: int = 0) -> Image.Image:
    """Smooth gradients plus a little sensor-like noise, roughly how a photo behaves."""
    rng = np.random.default_rng(seed)
    width, height = size
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack([x * 255 / width, y * 255 / height, (x + y) * 127 / (width + height) + 64], axis=-1)
    rgb = np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(rgb).convert(mode)


def natural_like(size: tuple[int, int] = (1024, 768), seed: int = 0) -> Image.Image:
    """Texture at several scales (strongest at coarse scales, as in real scenes) plus sensor noise.

    Closer to real photo statistics than ``photo_like``: detectors that assume natural images (such
    as sample pairs analysis) read close to zero on it when nothing is hidden.
    """
    rng = np.random.default_rng(seed)
    width, height = size
    image = np.zeros((height, width, 3))
    for scale, weight in [(512, 60), (128, 35), (32, 20), (8, 10), (2, 5)]:
        small = rng.normal(0, 1, (max(2, height // scale), max(2, width // scale), 3)).astype(np.float32)
        layer = np.stack(
            [np.array(Image.fromarray(small[..., c], mode="F").resize((width, height), Image.BICUBIC)) for c in range(3)],
            axis=-1,
        )
        image += weight * layer / layer.std()
    image = 128 + image * (55 / image.std()) + rng.normal(0, 2.0, image.shape)
    return Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))


def camera_like(size: tuple[int, int] = (640, 480), seed: int = 0) -> Image.Image:
    """``natural_like`` made at twice the size and shrunk, which smooths its finest detail as a
    camera's lens and processing do. Saved as a JPEG, it scores like a real photo on calibration
    (``stego.detect``); ``natural_like`` itself scores far outside that range."""
    width, height = size
    return natural_like(size=(2 * width, 2 * height), seed=seed).resize(size, Image.LANCZOS)


def quiet_left_busy_right(size: tuple[int, int] = (320, 240), seed: int = 0) -> Image.Image:
    """Mid-gray with faint noise on the left half and strong texture on the right half."""
    rng = np.random.default_rng(seed)
    width, height = size
    noise = rng.normal(0, 1, (height, width, 3))
    noise[:, : width // 2] *= 2
    noise[:, width // 2 :] *= 25
    return Image.fromarray(np.clip(128 + noise, 0, 255).astype(np.uint8))


def with_transparent_left_half(image: Image.Image) -> Image.Image:
    """RGBA copy whose left half is fully transparent and right half half-transparent."""
    rgba = np.array(image.convert("RGBA"))
    half = rgba.shape[1] // 2
    rgba[:, :half, 3] = 0
    rgba[:, half:, 3] = 128
    return Image.fromarray(rgba)
