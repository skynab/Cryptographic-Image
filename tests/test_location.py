"""The warning that an image's details say where it was taken, which hiding keeps."""

import pytest
from PIL import Image

from images import natural_like
from stego import core
from stego.carriers import open_carrier
from stego.cli import main
from stego.crypto import KdfParams

FAST = KdfParams(time_cost=1, memory_cost_kib=1024, parallelism=1)
PLACE = {1: "N", 2: (38.0, 32.0, 5.0), 3: "W", 4: (28.0, 37.0, 32.0)}
XMP = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><a exif:GPSLatitude="38,32.1N"/></x:xmpmeta>'


def photo(path, gps=None, **extra):
    exif = Image.Exif()
    exif[271] = "Camera"
    if gps is not None:
        exif[0x8825] = gps
    image = natural_like(size=(640, 480))
    image.save(path, exif=exif, **({"quality": 92} if path.suffix == ".jpg" else {}), **extra)
    return path


def warned(path, **options):
    return any("GPS location" in warning for warning in open_carrier(path, **options).warnings)


@pytest.mark.parametrize("name", ["photo.jpg", "photo.png"])
def test_a_location_is_warned_about_and_kept(tmp_path, name):
    path = photo(tmp_path / name, PLACE)
    assert warned(path)
    carrier = open_carrier(path)
    core.hide(carrier, b"hi", "p", params=FAST)
    carrier.save(tmp_path / f"out-{name}")
    with Image.open(path) as before, Image.open(tmp_path / f"out-{name}") as after:
        assert after.info["exif"] == before.info["exif"]


@pytest.mark.parametrize("gps", [None, {}, {29: "2026:12:26"}, {2: (0.0, 0.0, 0.0), 4: (0.0, 0.0, 0.0)}])
def test_no_warning_without_coordinates(tmp_path, gps):
    assert not warned(photo(tmp_path / "photo.jpg", gps))


def test_a_location_in_xmp_counts(tmp_path):
    assert warned(photo(tmp_path / "photo.jpg", xmp=XMP))


@pytest.mark.filterwarnings("ignore:Corrupt EXIF")  # Pillow's, on opening it
def test_damaged_details_are_no_reason_to_refuse(tmp_path):
    path = tmp_path / "photo.jpg"
    natural_like(size=(640, 480)).save(path, quality=92, exif=b"Exif\x00\x00II*\x00\xff\xff\xff\x7fjunk")
    assert not warned(path)


def test_no_warning_when_shrinking_drops_the_details(tmp_path):
    path = photo(tmp_path / "photo.jpg", PLACE)
    assert not warned(path, fit=320)
    assert warned(path, fit=1600)  # small enough already, so it keeps them


def test_the_command_line_warns(tmp_path, capsys):
    assert main(["capacity", str(photo(tmp_path / "photo.jpg", PLACE))]) == 0
    assert "GPS location" in capsys.readouterr().out
