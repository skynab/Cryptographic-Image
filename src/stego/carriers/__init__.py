"""Image formats a message can be hidden in.

A carrier numbers the spots in an image that can carry hidden bits (0..spot_count-1): every
value that may change by one. It reports each spot's lowest bit and what changing it would cost,
changes chosen spots by one, and saves the result. Which spots change, and how the bits are coded,
is decided elsewhere (``stego.core``), so every carrier works the same way from the outside.

``usable_count`` is the measure the safe size limit is based on. ``legacy_spots`` gives the spots
hiding layout 1 used, so images made with it can still be read (``stego.legacy``).

Sturdy mode (``stego.sturdy``) works on the picture as decoded instead: ``rgb`` gives it,
``luma_blocks`` the brightness of some of its 8x8 blocks, and ``change_luma`` changes the
brightness's DCT values. Sturdy layout 2 (``stego.shrinking``) adds a smooth change to the
brightness of the whole picture (``add_luma``), and tries more than one: ``checkpoint`` and
``restore`` take a change back, and ``changed_since`` counts the values a change touched.

For sturdy mode, an image can be shrunk as it is opened (``open_carrier(path, fit=...)``), since many
apps shrink large photos, which erases a sturdy message. ``shrunk_from`` then gives its size before.
"""

from __future__ import annotations

import io
import warnings
from os import PathLike
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from stego.carriers.jpeg import JpegCarrier
from stego.carriers.png import PngCarrier
from stego.errors import UnsupportedImageError


class Carrier(Protocol):
    kind: str  # shown to the user, e.g. "PNG"
    extensions: tuple[str, ...]  # file extensions a result may be saved with, preferred first
    safe_rate: float  # hidden bits per usable value, at most
    warnings: list[str]  # things the user should know about this image before using it
    sturdy_note: str | None  # why sturdy mode can't be used with this image, if it can't
    shrunk_from: tuple[int, int] | None  # (width, height) before ``open_carrier`` shrank it

    @property
    def size(self) -> tuple[int, int]:
        """(height, width) in pixels."""
        ...

    @property
    def usable_count(self) -> int: ...

    @property
    def spot_count(self) -> int: ...

    def lsbs(self) -> np.ndarray:
        """Every spot's lowest bit, as uint8 (0 or 1)."""
        ...

    def costs(self) -> np.ndarray:
        """What changing each spot by one would cost (float32, higher is more noticeable)."""
        ...

    def change(self, spots: np.ndarray, rng: np.random.Generator) -> int:
        """Change each of the given (different) spots by one, which flips its lowest bit."""
        ...

    def legacy_spots(self) -> np.ndarray:
        """The spots hiding layout 1 used, in its order, as spot numbers."""
        ...

    def luma_steps(self) -> np.ndarray | None:
        """The smallest change of each brightness DCT value (8, 8), or None if any change can
        be made, up to rounding."""
        ...

    def luma_blocks(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """The decoded brightness of the given 8x8 blocks, (n, 8, 8) float32."""
        ...

    def change_luma(
        self,
        rows: np.ndarray,
        columns: np.ndarray,
        us: np.ndarray,
        vs: np.ndarray,
        deltas: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Change brightness DCT value (us, vs) of 8x8 block (rows, columns) by about ``deltas``.
        Returns which of them changed, as booleans."""
        ...

    def rgb(self) -> np.ndarray:
        """The picture as it would be decoded now: (height, width, 3) or (height, width) uint8."""
        ...

    def add_luma(self, change: np.ndarray, rng: np.random.Generator) -> None:
        """Add ``change`` (height, width), float32, to the picture's brightness, about: the colors
        stay as they were."""
        ...

    def checkpoint(self) -> object:
        """The carrier's values as they are now, for ``restore`` and ``changed_since``."""
        ...

    def restore(self, checkpoint: object) -> None: ...

    def changed_since(self, checkpoint: object) -> int:
        """How many stored values differ from the checkpoint's."""
        ...

    def save(self, path: str | PathLike) -> None: ...


MIN_FIT = 256  # shrinking to less than this many pixels leaves too little room for sturdy mode
_LATITUDE, _LONGITUDE = 2, 4  # EXIF GPS tags
_LOCATION_NOTE = (
    "This image's details include the GPS location where it was taken. The result keeps them, so anyone "
    "who gets it can see the place. If that matters, remove the location from the image before hiding "
    "(in Windows: right-click the file, Properties, Details, Remove Properties and Personal Information)."
)
_SHRUNK_QUALITY = 95  # well above what sturdy mode needs (``stego.sturdy``)
# Modes the carriers accept. Others aren't shrunk, so the carrier can say why it refuses them.
_SHRINKABLE = {"JPEG": {"L", "RGB"}, "PNG": {"L", "LA", "RGB", "RGBA"}}


def open_carrier(path: str | PathLike, *, fit: int | None = None) -> Carrier:
    """The image at ``path`` as a carrier. With ``fit``, a larger image is first shrunk so its
    longer side is at most ``fit`` pixels (``_shrunk``); the result will be that size too."""
    if fit is not None and fit < MIN_FIT:
        raise ValueError(f"Images can be shrunk to {MIN_FIT} pixels at the least.")
    data = Path(path).read_bytes()
    image = _open(data, path)
    with image:
        shrunk = _shrunk(image, fit) if fit is not None else None
        if shrunk is None:
            carrier = _carrier(data, image)
            carrier.shrunk_from = None
            return carrier
        before = ImageOps.exif_transpose(image).size
    with _open(shrunk, path) as image:
        carrier = _carrier(shrunk, image)
    carrier.shrunk_from = before
    return carrier


def _open(data: bytes, path: str | PathLike) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise UnsupportedImageError(f"{path} isn't an image this tool can read.") from None
    except Image.DecompressionBombError:
        raise UnsupportedImageError(f"{path} is too large to open safely.") from None


def _carrier(data: bytes, image: Image.Image) -> Carrier:
    carrier = _carrier_for(data, image)
    if _has_location(image):
        carrier.warnings.append(_LOCATION_NOTE)
    return carrier


def _has_location(image: Image.Image) -> bool:
    """Whether the image's metadata (EXIF or XMP) says where it was taken. Cameras without a fix may
    write empty or zero coordinates, which don't count."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Pillow warns about damaged metadata
            gps = image.getexif().get_ifd(ExifTags.IFD.GPSInfo)
        if any(value > 0 for tag in (_LATITUDE, _LONGITUDE) for value in gps.get(tag, ())):
            return True
    except Exception:  # damaged metadata, which Pillow reports in many ways, is no reason to refuse
        pass
    for name in ("xmp", "XML:com.adobe.xmp"):
        xmp = image.info.get(name, b"")
        if b"GPSLatitude" in (xmp.encode("utf-8", "replace") if isinstance(xmp, str) else xmp):
            return True
    return False


def _carrier_for(data: bytes, image: Image.Image) -> Carrier:
    if image.format == "PNG":
        return PngCarrier(data, image)
    # MPO is what Pillow calls a JPEG with more images after the main one (MPF), such as the
    # preview image many cameras add. The main image is an ordinary JPEG.
    if image.format in ("JPEG", "MPO"):
        return JpegCarrier(data, image)
    raise UnsupportedImageError(f"{image.format} images aren't supported. Use a JPEG or PNG.")


def _shrunk(image: Image.Image, fit: int) -> bytes | None:
    """The image shrunk so its longer side is at most ``fit`` pixels, as a new file in its own
    format, or None if it is small enough already (or of a kind the carriers refuse anyway).

    It is turned upright first, as its orientation tag says: apps that shrink photos do that too,
    and the tag isn't kept. Nor is any other metadata (camera, date, location, preview images)
    except the color profile: the new file is a new picture, made by resizing (Lanczos) and saving
    it again, a JPEG at quality 95 and a PNG losslessly.
    """
    kind = "JPEG" if image.format in ("JPEG", "MPO") else image.format
    if image.mode not in _SHRINKABLE.get(kind, ()):
        return None
    if kind == "PNG" and ("transparency" in image.info or getattr(image, "is_animated", False)):
        return None
    upright = ImageOps.exif_transpose(image)
    width, height = upright.size
    if max(width, height) <= fit:
        return None
    scale = fit / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = upright.resize(size, Image.Resampling.LANCZOS)
    encoded = io.BytesIO()
    profile = image.info.get("icc_profile")
    extra = {"icc_profile": profile} if profile else {}
    if kind == "JPEG":
        resized.save(encoded, format="JPEG", quality=_SHRUNK_QUALITY, **extra)
    else:
        resized.save(encoded, format="PNG", **extra)
    return encoded.getvalue()
