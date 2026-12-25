"""Shrinking an image before hiding a sturdy message in it (``open_carrier(path, fit=...)``)."""

import pytest
from PIL import Image

from images import natural_like, photo_like
from stego import core, notes
from stego.carriers import open_carrier
from stego.cli import main
from stego.errors import StegoError, UnsupportedImageError

PASS = "correct horse battery staple"
PROFILE = b"a color profile, copied as it is"


@pytest.fixture(scope="module")
def picture():
    return natural_like((2000, 1500), seed=5)


def exif(**tags):
    data = Image.Exif()
    for tag, value in tags.items():
        data[{"orientation": 0x0112, "make": 0x010F}[tag]] = value
    return data.tobytes()


def test_a_larger_jpeg_is_shrunk_to_fit(tmp_path, picture):
    picture.save(tmp_path / "photo.jpg", quality=95, exif=exif(make="Camera"), icc_profile=PROFILE)
    carrier = open_carrier(tmp_path / "photo.jpg", fit=1600)
    assert carrier.kind == "JPEG" and carrier.size == (1200, 1600)
    assert carrier.shrunk_from == (2000, 1500)
    assert notes.shrink_summary(carrier) == "Shrank the image from 2,000 × 1,500 to 1,600 × 1,200 pixels."
    carrier.save(tmp_path / "out.jpg")
    with Image.open(tmp_path / "out.jpg") as image:
        assert image.size == (1600, 1200)
        assert image.info.get("icc_profile") == PROFILE  # the colors stay right
        assert "exif" not in image.info  # the camera's details don't come along
        assert "progressive" not in image.info
    assert not carrier.warnings


def test_an_image_that_fits_already_is_left_as_it_is(tmp_path, picture):
    picture.save(tmp_path / "photo.jpg", quality=95)
    carrier = open_carrier(tmp_path / "photo.jpg", fit=2000)
    assert carrier.shrunk_from is None and carrier.size == (1500, 2000)
    assert carrier._original == (tmp_path / "photo.jpg").read_bytes()
    assert notes.shrink_summary(carrier) is None


def test_a_photo_is_turned_upright_as_its_orientation_tag_says(tmp_path, picture):
    picture.save(tmp_path / "sideways.jpg", quality=95, exif=exif(orientation=6))  # shown turned by 90°
    carrier = open_carrier(tmp_path / "sideways.jpg", fit=1000)
    assert carrier.shrunk_from == (1500, 2000)  # its size as shown
    assert carrier.size == (1000, 750)
    carrier.save(tmp_path / "out.jpg")
    with Image.open(tmp_path / "out.jpg") as image:
        assert image.size == (750, 1000) and image.getexif().get(0x0112) is None


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_a_png_stays_a_png_of_the_same_kind(tmp_path, picture, mode):
    picture.convert(mode).save(tmp_path / "picture.png", icc_profile=PROFILE)
    carrier = open_carrier(tmp_path / "picture.png", fit=1000)
    assert carrier.kind == "PNG" and carrier.mode == mode and carrier.size == (750, 1000)
    carrier.save(tmp_path / "out.png")
    with Image.open(tmp_path / "out.png") as image:
        assert image.mode == mode and image.info.get("icc_profile") == PROFILE


def test_images_the_tool_refuses_are_refused_as_before(tmp_path):
    photo_like(size=(800, 600)).convert("P").save(tmp_path / "palette.png")
    with pytest.raises(UnsupportedImageError, match="color palette"):
        open_carrier(tmp_path / "palette.png", fit=400)


def test_too_small_a_size_is_refused(tmp_path, picture):
    picture.save(tmp_path / "photo.jpg")
    with pytest.raises(ValueError):
        open_carrier(tmp_path / "photo.jpg", fit=100)
    for typed in ["100", "big", "", "12.5"]:
        with pytest.raises(StegoError, match="at least 256"):
            notes.parse_fit(typed)
    assert notes.parse_fit(" 1,600 ") == 1600


def test_a_shrunk_sturdy_message_survives_re_saving(tmp_path, picture, fast_kdf):
    picture.save(tmp_path / "photo.jpg", quality=95)
    carrier = open_carrier(tmp_path / "photo.jpg", fit=1024)
    core.hide(carrier, b"Meet at nine.", PASS, params=fast_kdf, sturdy=True)
    carrier.save(tmp_path / "out.jpg")
    with Image.open(tmp_path / "out.jpg") as image:
        assert image.size == (1024, 768)
        image.save(tmp_path / "resaved.jpg", quality=75)
    assert core.reveal(open_carrier(tmp_path / "resaved.jpg"), PASS, params=fast_kdf) == b"Meet at nine."


# --- Command line ----------------------------------------------------------------------------


def test_embed_with_fit(tmp_path, picture, monkeypatch, capsys):
    picture.save(tmp_path / "photo.jpg", quality=95)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": PASS)
    out = tmp_path / "out.jpg"
    command = ["embed", str(tmp_path / "photo.jpg"), "-o", str(out), "-m", "hi", "--sturdy", "--fit", "1024"]
    assert main(command) == 0
    assert "Shrank the image from 2,000 × 1,500 to 1,024 × 768 pixels." in capsys.readouterr().out
    with Image.open(out) as image:
        assert image.size == (1024, 768)


def test_fit_needs_sturdy_mode_and_a_usable_size(tmp_path, picture, capsys):
    picture.save(tmp_path / "photo.jpg", quality=95)
    out = str(tmp_path / "out.jpg")
    assert main(["embed", str(tmp_path / "photo.jpg"), "-o", out, "-m", "hi", "--fit", "1024"]) == 1
    assert "--fit is for sturdy mode" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["embed", str(tmp_path / "photo.jpg"), "-o", out, "-m", "hi", "--sturdy", "--fit", "50"])
    assert "at least 256" in capsys.readouterr().err


def test_capacity_with_fit(tmp_path, picture, capsys):
    picture.save(tmp_path / "photo.jpg", quality=95)
    assert main(["capacity", str(tmp_path / "photo.jpg"), "--fit", "1024"]) == 0
    output = capsys.readouterr().out
    assert output.startswith("Shrank the image from 2,000 × 1,500 to 1,024 × 768 pixels. As shrunk:")
    assert "which survives re-saving, up to 508 bytes" in output  # unshrunk it holds 2,122
