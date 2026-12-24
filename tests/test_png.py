import os

import numpy as np
import pytest
from PIL import Image, ImageCms

from images import photo_like, quiet_left_busy_right, with_transparent_left_half
from stego import core
from stego.carriers import open_carrier
from stego.errors import CapacityError, DecryptionError, UnsupportedImageError

PASS = "correct horse battery staple"
MESSAGE = "Meet at the café at 9. Bring the blue notebook.".encode()


def save(image, tmp_path, name="cover.png", **options):
    path = tmp_path / name
    image.save(path, **options)
    return path


def hide_to_file(cover_path, tmp_path, message, kdf, passphrase=PASS):
    carrier = open_carrier(cover_path)
    result = core.hide(carrier, message, passphrase, params=kdf)
    out = tmp_path / "out.png"
    carrier.save(out)
    return out, result


def pixels(path):
    with Image.open(path) as image:
        return image.mode, np.array(image).astype(np.int16)


# --- Round trips -----------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "LA"])
def test_round_trip_through_files(mode, tmp_path, fast_kdf):
    cover = save(photo_like(mode), tmp_path)
    out, _ = hide_to_file(cover, tmp_path, MESSAGE, fast_kdf)
    assert core.reveal(open_carrier(out), PASS, params=fast_kdf) == MESSAGE


def test_round_trip_with_transparent_areas(tmp_path, fast_kdf):
    cover = save(with_transparent_left_half(photo_like()), tmp_path)
    out, _ = hide_to_file(cover, tmp_path, MESSAGE, fast_kdf)
    assert core.reveal(open_carrier(out), PASS, params=fast_kdf) == MESSAGE


# --- What changes in the image ---------------------------------------------------------------


def test_values_change_by_at_most_one_and_only_where_needed(tmp_path, fast_kdf):
    cover = save(photo_like(), tmp_path)
    out, result = hide_to_file(cover, tmp_path, MESSAGE, fast_kdf)
    before_mode, before = pixels(cover)
    after_mode, after = pixels(out)

    assert (after_mode, after.shape) == (before_mode, before.shape)
    diff = after - before
    assert np.abs(diff).max() == 1
    assert np.count_nonzero(diff) == result.values_changed
    # Matrix embedding: each change carries several bits (plain embedding manages about 2).
    assert 8 * result.hidden_bytes / result.values_changed > 4


def test_only_busy_white_squares_change(tmp_path, fast_kdf):
    cover = save(quiet_left_busy_right(), tmp_path)
    out, _ = hide_to_file(cover, tmp_path, os.urandom(150), fast_kdf)
    _, before = pixels(cover)
    _, after = pixels(out)

    rows, cols = np.nonzero(np.any(after != before, axis=2))
    assert len(rows) > 0
    assert np.all((rows + cols) % 2 == 0), "a black square changed"
    width = before.shape[1]
    assert cols.min() >= width // 2 - 1, "a pixel in the quiet half changed"


def test_receiver_finds_the_same_spots_after_embedding(tmp_path, fast_kdf):
    cover = save(photo_like(), tmp_path)
    out, _ = hide_to_file(cover, tmp_path, os.urandom(150), fast_kdf)
    np.testing.assert_array_equal(open_carrier(out)._used, open_carrier(cover)._used)


def test_alpha_and_fully_transparent_pixels_are_untouched(tmp_path, fast_kdf):
    cover = save(with_transparent_left_half(photo_like()), tmp_path)
    out, _ = hide_to_file(cover, tmp_path, os.urandom(200), fast_kdf)
    _, before = pixels(cover)
    _, after = pixels(out)

    np.testing.assert_array_equal(after[..., 3], before[..., 3])
    transparent = before[..., 3] == 0
    np.testing.assert_array_equal(after[transparent], before[transparent])
    assert np.any(after[~transparent] != before[~transparent])


@pytest.mark.parametrize("value", [0, 255])
def test_values_at_the_ends_of_the_range_stay_in_range(value, tmp_path, fast_kdf):
    cover = save(Image.new("RGB", (200, 200), (value,) * 3), tmp_path)
    out, _ = hide_to_file(cover, tmp_path, MESSAGE, fast_kdf)
    _, after = pixels(out)
    assert set(np.unique(after)) == ({0, 1} if value == 0 else {254, 255})
    assert core.reveal(open_carrier(out), PASS, params=fast_kdf) == MESSAGE


def test_metadata_is_kept(tmp_path, fast_kdf):
    from PIL.PngImagePlugin import PngInfo

    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    text = PngInfo()
    text.add_text("Description", "Holiday photo")
    cover = save(photo_like(), tmp_path, icc_profile=icc, dpi=(300, 300), pnginfo=text)
    out, _ = hide_to_file(cover, tmp_path, MESSAGE, fast_kdf)

    with Image.open(out) as image:
        assert image.info["icc_profile"] == icc
        assert tuple(round(d) for d in image.info["dpi"]) == (300, 300)
        assert image.text["Description"] == "Holiday photo"


# --- Reading back ----------------------------------------------------------------------------


def test_wrong_passphrase_finds_nothing(tmp_path, fast_kdf):
    out, _ = hide_to_file(save(photo_like(), tmp_path), tmp_path, MESSAGE, fast_kdf)
    with pytest.raises(DecryptionError, match="No hidden message found"):
        core.reveal(open_carrier(out), "wrong passphrase", params=fast_kdf)


def test_untouched_image_finds_nothing(tmp_path, fast_kdf):
    with pytest.raises(DecryptionError, match="No hidden message found"):
        core.reveal(open_carrier(save(photo_like(), tmp_path)), PASS, params=fast_kdf)


def test_reveal_reads_only_the_spots_it_needs(tmp_path, fast_kdf, monkeypatch):
    out, result = hide_to_file(save(photo_like(), tmp_path), tmp_path, MESSAGE, fast_kdf)

    def spots_read(passphrase):
        carrier = open_carrier(out)
        sizes = []
        original = carrier.read_bits
        monkeypatch.setattr(carrier, "read_bits", lambda spots: sizes.append(len(spots)) or original(spots))
        try:
            core.reveal(carrier, passphrase, params=fast_kdf)
        except DecryptionError:
            pass
        return sum(sizes)

    layout = core._Layout(open_carrier(out).slot_count)
    prefix = layout.next_region(8 * core.PREFIX_SIZE)
    payload = layout.next_region(8 * (result.hidden_bytes - core.PREFIX_SIZE))
    assert spots_read("wrong passphrase") == prefix.stop  # stops after the salt and header
    assert spots_read(PASS) == payload.stop


# --- Size limits -----------------------------------------------------------------------------


def test_safe_capacity_is_exact(tmp_path, fast_kdf):
    carrier = open_carrier(save(photo_like(), tmp_path))
    limit = core.safe_capacity(carrier)
    assert limit > 0
    core.check_fits(carrier, os.urandom(limit))  # random bytes don't compress
    with pytest.raises(CapacityError, match="too big"):
        core.check_fits(carrier, os.urandom(limit + 1))


def test_hide_refuses_a_message_that_is_too_big(tmp_path, fast_kdf):
    carrier = open_carrier(save(photo_like(size=(40, 30)), tmp_path))
    with pytest.raises(CapacityError):
        core.hide(carrier, os.urandom(1000), PASS, params=fast_kdf)


def test_compressible_text_beyond_the_limit_still_fits(tmp_path):
    carrier = open_carrier(save(photo_like(), tmp_path))
    core.check_fits(carrier, b"all work and no play. " * (core.safe_capacity(carrier) // 5))


# --- Images that can't be used ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("image", "problem"),
    [
        (photo_like().convert("P"), "color palette"),
        (photo_like().convert("1"), "Black-and-white"),
        (Image.new("I;16", (50, 50)), "16-bit"),
    ],
    ids=["palette", "1-bit", "16-bit"],
)
def test_unsupported_png_modes_are_refused(image, problem, tmp_path):
    with pytest.raises(UnsupportedImageError, match=problem):
        open_carrier(save(image, tmp_path))


def test_png_with_a_transparent_color_is_refused(tmp_path):
    cover = save(photo_like("L"), tmp_path, transparency=0)
    with pytest.raises(UnsupportedImageError, match="transparent"):
        open_carrier(cover)


def test_other_image_formats_are_refused(tmp_path):
    with pytest.raises(UnsupportedImageError, match="GIF images aren't supported"):
        open_carrier(save(photo_like(), tmp_path, name="cover.gif"))


def test_non_image_file_is_refused(tmp_path):
    path = tmp_path / "notes.png"
    path.write_text("not really an image")
    with pytest.raises(UnsupportedImageError, match="isn't an image"):
        open_carrier(path)
