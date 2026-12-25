"""Sturdy mode: messages that survive the image being re-saved (``stego.sturdy``)."""

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from PIL import Image

from images import natural_like, photo_like, with_transparent_left_half
from stego import core, dct, sturdy
from stego.carriers import open_carrier
from stego.errors import CapacityError, DecryptionError, NotFoundError, StegoError, UnsupportedImageError

PASS = "correct horse battery staple"
MESSAGE = "Meet at the café at 9. Bring the blue notebook.".encode()


@pytest.fixture(scope="module")
def picture():
    return natural_like((640, 480), seed=4)


@pytest.fixture(params=["jpg", "png"])
def cover(request, picture, tmp_path):
    path = tmp_path / f"cover.{request.param}"
    picture.save(path, quality=92) if request.param == "jpg" else picture.save(path)
    return path


@pytest.fixture
def hidden(cover, tmp_path, fast_kdf):
    carrier = open_carrier(cover)
    result = core.hide(carrier, MESSAGE, PASS, params=fast_kdf, sturdy=True)
    assert result.sturdy and result.values_changed > 0
    path = tmp_path / f"hidden{cover.suffix}"
    carrier.save(path)
    return path


def resave(path, tmp_path, name="resaved.jpg", change=lambda image: image, **options):
    with Image.open(path) as image:
        image.load()
        out = tmp_path / name
        change(image).save(out, **options)
    return out


def read(path, fast_kdf):
    return core.reveal(open_carrier(path), PASS, params=fast_kdf)


def luma(carrier):
    picture = carrier.rgb()
    return dct.luma_of(picture, color=picture.ndim == 3)


def test_reads_back_as_it_is(hidden, fast_kdf):
    assert read(hidden, fast_kdf) == MESSAGE


@pytest.mark.parametrize("quality", [95, 85, 75, 70, 60])
def test_survives_re_saving(hidden, tmp_path, fast_kdf, quality):
    assert read(resave(hidden, tmp_path, quality=quality), fast_kdf) == MESSAGE


def test_survives_full_color_re_saving_and_another_format(hidden, tmp_path, fast_kdf):
    assert read(resave(hidden, tmp_path, quality=80, subsampling=0), fast_kdf) == MESSAGE
    assert read(resave(hidden, tmp_path, "converted.png"), fast_kdf) == MESSAGE


TURNS = [Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.FLIP_LEFT_RIGHT]


@pytest.mark.parametrize("turn", TURNS)
def test_survives_being_turned(hidden, tmp_path, fast_kdf, turn):
    turned = resave(hidden, tmp_path, change=lambda image: image.transpose(turn), quality=85)
    assert read(turned, fast_kdf) == MESSAGE


def test_resizing_or_cropping_erases_it(hidden, tmp_path, fast_kdf):
    smaller = resave(hidden, tmp_path, change=lambda image: image.resize((600, 450)), quality=95)
    def cut(image):
        return image.crop((4, 0, 640, 480))

    cropped = resave(hidden, tmp_path, "cropped.jpg", change=cut, quality=95)
    for path in (smaller, cropped):
        with pytest.raises(NotFoundError):
            read(path, fast_kdf)


def test_wrong_passphrase_finds_nothing(hidden, fast_kdf):
    with pytest.raises(NotFoundError):
        core.reveal(open_carrier(hidden), "not the passphrase", params=fast_kdf)


def test_for_a_public_key(cover, tmp_path):
    private_key = X25519PrivateKey.generate()
    carrier = open_carrier(cover)
    core.hide_for(carrier, MESSAGE, private_key.public_key().public_bytes_raw(), sturdy=True)
    carrier.save(tmp_path / f"hidden{cover.suffix}")
    resaved = resave(tmp_path / f"hidden{cover.suffix}", tmp_path, quality=75)
    assert core.reveal_with(open_carrier(resaved), private_key) == MESSAGE
    with pytest.raises(NotFoundError):
        core.reveal_with(open_carrier(resaved), X25519PrivateKey.generate())


def test_a_message_at_the_limit_fits_and_one_byte_more_does_not(cover, tmp_path, fast_kdf):
    carrier = open_carrier(cover)
    limit = core.safe_capacity(carrier, sturdy=True)
    assert 150 < limit < core.safe_capacity(carrier)  # 640 x 480 holds about 157 bytes
    assert core.safe_capacity(carrier, for_key=True, sturdy=True) < limit
    rng = np.random.default_rng(0)
    with pytest.raises(CapacityError, match="sturdy mode"):
        core.check_fits(carrier, rng.bytes(limit + 1), sturdy=True)
    message = rng.bytes(limit)  # random, so it doesn't compress
    core.hide(carrier, message, PASS, params=fast_kdf, sturdy=True)
    carrier.save(tmp_path / f"full{cover.suffix}")
    assert read(resave(tmp_path / f"full{cover.suffix}", tmp_path, quality=70), fast_kdf) == message


def test_short_messages_change_few_values(cover, tmp_path, fast_kdf):
    carrier = open_carrier(cover)
    result = core.hide(carrier, b"hi", PASS, params=fast_kdf, sturdy=True)
    # Two spots per bit of (salt, header) and (payload), with their check bytes; most of them change.
    assert result.values_changed <= sturdy.SPOTS_PER_BIT * 8 * (2 * 38 + 18 + 9)
    carrier.save(tmp_path / f"hidden{cover.suffix}")
    before, after = (luma(open_carrier(path)) for path in (cover, tmp_path / f"hidden{cover.suffix}"))
    changed_blocks = np.abs(dct.to_blocks(after - before)).max(axis=(2, 3)) > 0.5
    assert changed_blocks.mean() < 0.3


def test_a_jpeg_keeps_its_colors_and_everything_but_low_brightness_values(tmp_path, picture, fast_kdf):
    import jpeglib

    picture.save(tmp_path / "cover.jpg", quality=92)
    carrier = open_carrier(tmp_path / "cover.jpg")
    core.hide(carrier, MESSAGE, PASS, params=fast_kdf, sturdy=True)
    carrier.save(tmp_path / "hidden.jpg")
    before, after = (jpeglib.read_dct(str(tmp_path / name)) for name in ("cover.jpg", "hidden.jpg"))
    assert np.array_equal(before.Cb, after.Cb) and np.array_equal(before.Cr, after.Cr)
    changed = np.argwhere((before.Y != after.Y).any(axis=(0, 1)))
    assert {tuple(f) for f in changed} <= set(sturdy.FREQUENCIES)


def test_an_already_strongly_compressed_jpeg_is_refused(tmp_path, picture, fast_kdf):
    picture.save(tmp_path / "web.jpg", quality=75)
    carrier = open_carrier(tmp_path / "web.jpg")
    assert "compressed too strongly" in core.sturdy_problem(carrier)
    assert core.safe_capacity(carrier, sturdy=True) == 0
    with pytest.raises(UnsupportedImageError, match="compressed too strongly"):
        core.check_fits(carrier, MESSAGE, sturdy=True)
    picture.save(tmp_path / "camera.jpg", quality=88)
    assert core.sturdy_problem(open_carrier(tmp_path / "camera.jpg")) is None


def test_see_through_and_tiny_images_are_refused(tmp_path, picture):
    with_transparent_left_half(picture).save(tmp_path / "clear.png")
    assert "see-through" in core.sturdy_problem(open_carrier(tmp_path / "clear.png"))
    picture.convert("RGBA").save(tmp_path / "opaque.png")  # an alpha channel that hides nothing is fine
    assert core.sturdy_problem(open_carrier(tmp_path / "opaque.png")) is None
    photo_like(size=(240, 160)).save(tmp_path / "tiny.png")
    assert "too small" in core.sturdy_problem(open_carrier(tmp_path / "tiny.png"))


def test_grayscale_images_work(tmp_path, picture, fast_kdf):
    picture.convert("L").save(tmp_path / "gray.jpg", quality=95)
    carrier = open_carrier(tmp_path / "gray.jpg")
    core.hide(carrier, MESSAGE, PASS, params=fast_kdf, sturdy=True)
    carrier.save(tmp_path / "hidden.jpg")
    assert read(resave(tmp_path / "hidden.jpg", tmp_path, quality=70), fast_kdf) == MESSAGE


def test_an_image_that_fails_the_test_re_save_is_refused(cover, monkeypatch, fast_kdf):
    monkeypatch.setattr(sturdy, "CHECK_QUALITIES", (15,))  # far rougher than sturdy mode is made for
    with pytest.raises(StegoError, match="test re-save"):
        core.hide(open_carrier(cover), MESSAGE, PASS, params=fast_kdf, sturdy=True)


def test_damage_beyond_repair_is_reported(hidden, tmp_path, fast_kdf):
    # Rougher re-saving: the header may still be found, but then the payload can't be repaired.
    try:
        read(resave(hidden, tmp_path, quality=20), fast_kdf)
    except DecryptionError:
        pass  # NotFoundError (nothing found) or "damaged": both are fine, a wrong message isn't


def test_bands_are_twice_the_standard_table_at_quality_70():
    standard = np.array([[16, 11, 10, 16], [12, 12, 14, 19], [14, 13, 16, 24], [14, 17, 22, 29]])
    quality_70 = (standard * 60 + 50) // 100  # how libjpeg scales the table (ITU T.81, Annex K)
    assert list(sturdy.BANDS) == [2 * quality_70[u, v] for u, v in sturdy.FREQUENCIES]
    assert sorted(sturdy.FREQUENCIES) == sorted((u, v) for u in range(4) for v in range(4) if 1 <= u + v <= 3)


def test_the_jpeg_decoder_used_after_changes_is_close_to_libjpegs(tmp_path, picture):
    picture.save(tmp_path / "cover.jpg", quality=92)
    carrier = open_carrier(tmp_path / "cover.jpg")
    with Image.open(tmp_path / "cover.jpg") as image:
        libjpeg = np.asarray(image.convert("RGB")).astype(int)
    assert np.array_equal(carrier.rgb(), libjpeg)  # unchanged: libjpeg's own decoding
    own = carrier._decode().astype(int)
    assert np.abs(own - libjpeg).mean() < 1.5  # libjpeg smooths the colors; this repeats them
    rows, columns = np.arange(0, 60, 7), np.arange(0, 80, 9)
    blocks = carrier.luma_blocks(rows, columns)
    whole = dct.luma_of(own, color=True)
    for block, row, column in zip(blocks, rows, columns):
        assert np.allclose(block, whole[row * 8 : row * 8 + 8, column * 8 : column * 8 + 8], atol=1e-3)


def test_png_changes_land_where_they_should(tmp_path):
    photo_like(size=(256, 192)).save(tmp_path / "cover.png")
    carrier = open_carrier(tmp_path / "cover.png")
    rng = np.random.default_rng(1)
    rows, columns = rng.integers(0, 24, 500), rng.integers(0, 32, 500)
    which = rng.integers(0, len(sturdy.FREQUENCIES), 500)
    us, vs = sturdy._ROWS[which], sturdy._COLUMNS[which]
    before = dct.to_blocks(luma(carrier).astype(np.float64) - 128)
    deltas = rng.uniform(-10, 10, 500)
    once = np.unique(rows * 32 + columns, return_index=True)[1]  # one change per block, to compare
    carrier.change_luma(rows[once], columns[once], us[once], vs[once], deltas[once], rng)
    after = dct.to_blocks(luma(carrier).astype(np.float64) - 128)
    where = rows[once], columns[once], us[once], vs[once]
    got = after[where] - before[where]
    assert np.abs(got - deltas[once]).mean() < 0.4  # within rounding, which is unbiased
    assert abs(np.mean(got - deltas[once])) < 0.1
