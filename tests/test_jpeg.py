import os

import jpeglib
import numpy as np
import pytest
from PIL import Image, ImageCms

from images import photo_like, quiet_left_busy_right
from stego import core
from stego.carriers import open_carrier
from stego.carriers.jpeg import JpegCarrier, _header, _huffman_tables
from stego.errors import DecryptionError, UnsupportedImageError

PASS = "correct horse battery staple"


def photo(mode="RGB", size=(640, 480)):
    """Big enough that the 2% safe limit leaves room for the test messages."""
    return photo_like(mode, size)


MESSAGE = "Meet at the café at 9. Bring the blue notebook.".encode()


def save_jpeg(image, tmp_path, name="cover.jpg", **options):
    options.setdefault("quality", 90)
    path = tmp_path / name
    image.save(path, **options)
    return path


def hide_to_file(cover, tmp_path, message, kdf, name="out.jpg"):
    carrier = open_carrier(cover)
    result = core.hide(carrier, message, PASS, params=kdf)
    out = tmp_path / name
    carrier.save(out)
    return out, result


def coefficients(path):
    jpeg = jpeglib.read_dct(str(path))
    return np.concatenate([c.reshape(-1) for c in (jpeg.Y, jpeg.Cb, jpeg.Cr) if c is not None]).astype(np.int32), jpeg.qt


def layout(path):
    return [marker for marker, _ in _header(path.read_bytes())[0]]


def decoded(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB")).astype(np.float64)


# --- Round trips -----------------------------------------------------------------------------

KINDS = {
    "4:2:0 q90": dict(image=photo()),
    "4:4:4 q95": dict(image=photo(), quality=95, subsampling=0),
    # Lower quality rounds more values to zero, leaving fewer spots, so this one needs a bigger image.
    "4:2:2 q75": dict(image=photo(size=(1024, 768)), quality=75, subsampling=1),
    "grayscale": dict(image=photo("L")),
    "odd size": dict(image=photo(size=(667, 501))),
    "optimized": dict(image=photo(), optimize=True),
    "progressive": dict(image=photo(), progressive=True),
}


@pytest.mark.parametrize("kind", KINDS.values(), ids=KINDS.keys())
def test_round_trip(kind, tmp_path, fast_kdf):
    options = dict(kind)
    cover = save_jpeg(options.pop("image"), tmp_path, **options)
    out, _ = hide_to_file(cover, tmp_path, MESSAGE, fast_kdf)
    assert core.reveal(open_carrier(out), PASS, params=fast_kdf) == MESSAGE


# --- What changes ----------------------------------------------------------------------------


def test_only_nonzero_ac_values_change_and_only_by_one_step(tmp_path, fast_kdf):
    cover = save_jpeg(photo(), tmp_path)
    out, result = hide_to_file(cover, tmp_path, os.urandom(120), fast_kdf)
    before, qt_before = coefficients(cover)
    after, qt_after = coefficients(out)

    np.testing.assert_array_equal(qt_after, qt_before)
    changed = np.flatnonzero(after != before)
    assert len(changed) == result.values_changed > 0
    assert np.all(changed % 64 != 0), "a DC value changed"
    old, new = before[changed], after[changed]
    assert np.all(old != 0), "a zero became non-zero"
    assert np.all(new != 0), "a non-zero became zero"
    assert np.all(np.sign(new) == np.sign(old))
    ones = np.abs(old) == 1
    assert np.all(np.abs(new[ones]) == 2)
    assert np.all(np.abs(new[~ones]) == np.abs(old[~ones]) - 1)
    # Matrix embedding: each change carries several bits (plain embedding manages about 2).
    assert 8 * result.hidden_bytes / result.values_changed > 4


def test_only_busy_blocks_change(tmp_path, fast_kdf):
    cover = save_jpeg(quiet_left_busy_right(size=(640, 480)), tmp_path)
    out, _ = hide_to_file(cover, tmp_path, os.urandom(150), fast_kdf)
    _, cols = np.nonzero(np.any(decoded(out) != decoded(cover), axis=2))
    assert len(cols) > 0
    # Each changed block changes only its own 8x8 pixels (plus at most a pixel of color blur).
    assert cols.min() >= 320 - 2, "a block in the quiet half changed"


def test_receiver_finds_the_same_spots_after_embedding(tmp_path, fast_kdf):
    cover = save_jpeg(photo(), tmp_path)
    out, _ = hide_to_file(cover, tmp_path, os.urandom(150), fast_kdf)
    np.testing.assert_array_equal(open_carrier(out)._spots, open_carrier(cover)._spots)


def test_spots_are_the_busiest_blocks_holding_half_the_usable_values(tmp_path):
    cover = save_jpeg(photo(), tmp_path)
    blocks = coefficients(cover)[0].reshape(-1, 64)
    busyness = np.count_nonzero(blocks[:, 1:], axis=1)
    carrier = open_carrier(cover)
    chosen = np.unique(carrier._spots // 64)
    assert busyness[chosen].min() >= busyness[np.setdiff1d(np.arange(len(blocks)), chosen)].max()
    assert 0.5 <= carrier.slot_count / carrier.usable_count < 0.65


def test_the_picture_barely_changes(tmp_path, fast_kdf):
    cover = save_jpeg(photo(), tmp_path)
    out, _ = hide_to_file(cover, tmp_path, MESSAGE, fast_kdf)
    mse = np.mean((decoded(out) - decoded(cover)) ** 2)
    assert 10 * np.log10(255**2 / mse) > 50  # PSNR in dB; above ~50 looks identical


def test_capacity_counts_nonzero_ac_values(tmp_path):
    cover = save_jpeg(photo(), tmp_path)
    values, _ = coefficients(cover)
    blocks = values.reshape(-1, 64)
    carrier = open_carrier(cover)
    assert isinstance(carrier, JpegCarrier)
    assert carrier.usable_count == np.count_nonzero(blocks[:, 1:])
    assert core.safe_capacity(carrier) == int(carrier.usable_count * 0.02) // 8 - 54


# --- File structure --------------------------------------------------------------------------


def test_metadata_is_kept_exactly(tmp_path, fast_kdf):
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    exif = Image.Exif()
    exif[0x010F] = "TestCam"  # camera make
    exif[0x0112] = 6  # orientation: rotated
    cover = save_jpeg(photo(), tmp_path, exif=exif.tobytes(), icc_profile=icc, comment=b"holiday")
    out, _ = hide_to_file(cover, tmp_path, MESSAGE, fast_kdf)

    with Image.open(cover) as a, Image.open(out) as b:
        assert b.info["exif"] == a.info["exif"]
        assert b.info["icc_profile"] == icc
        assert b.info["comment"] == b"holiday"
    assert layout(out) == layout(cover)  # same segments in the same order: no second JFIF header


def test_file_without_jfif_header_doesnt_gain_one(tmp_path, fast_kdf):
    data = save_jpeg(photo(), tmp_path).read_bytes()
    app0_end = 4 + int.from_bytes(data[4:6], "big")
    cover = tmp_path / "camera.jpg"
    cover.write_bytes(data[:2] + data[app0_end:])  # like many camera files: EXIF but no JFIF
    assert 0xE0 not in layout(cover)

    out, _ = hide_to_file(cover, tmp_path, MESSAGE, fast_kdf)
    assert 0xE0 not in layout(out)
    assert core.reveal(open_carrier(out), PASS, params=fast_kdf) == MESSAGE


def test_standard_huffman_tables_stay_standard(tmp_path, fast_kdf):
    cover = save_jpeg(photo(), tmp_path)
    out, _ = hide_to_file(cover, tmp_path, MESSAGE, fast_kdf)
    assert _huffman_tables(out.read_bytes()) == _huffman_tables(cover.read_bytes())


def test_optimized_huffman_tables_stay_optimized(tmp_path, fast_kdf):
    standard = save_jpeg(photo(), tmp_path, name="standard.jpg")
    cover = save_jpeg(photo(), tmp_path, optimize=True)
    out, _ = hide_to_file(cover, tmp_path, MESSAGE, fast_kdf)
    assert _huffman_tables(out.read_bytes()) != _huffman_tables(standard.read_bytes())
    assert abs(out.stat().st_size - cover.stat().st_size) < 0.01 * cover.stat().st_size


def test_progressive_jpeg_gets_a_warning(tmp_path):
    progressive = open_carrier(save_jpeg(photo(), tmp_path, progressive=True))
    baseline = open_carrier(save_jpeg(photo(), tmp_path, name="baseline.jpg"))
    assert "progressive" in " ".join(progressive.warnings)
    assert baseline.warnings == []


# --- Reading back and refusals ---------------------------------------------------------------


def test_wrong_passphrase_finds_nothing(tmp_path, fast_kdf):
    out, _ = hide_to_file(save_jpeg(photo(), tmp_path), tmp_path, MESSAGE, fast_kdf)
    with pytest.raises(DecryptionError, match="No hidden message found"):
        core.reveal(open_carrier(out), "wrong passphrase", params=fast_kdf)


def test_untouched_jpeg_finds_nothing(tmp_path, fast_kdf):
    with pytest.raises(DecryptionError, match="No hidden message found"):
        core.reveal(open_carrier(save_jpeg(photo(), tmp_path)), PASS, params=fast_kdf)


def test_cmyk_jpeg_is_refused(tmp_path):
    cover = save_jpeg(photo().convert("CMYK"), tmp_path)
    with pytest.raises(UnsupportedImageError, match="CMYK"):
        open_carrier(cover)
