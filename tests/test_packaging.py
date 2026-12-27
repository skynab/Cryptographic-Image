"""The standalone programs' build (packaging/stego.spec) relies on details of its libraries."""

import sys
from pathlib import Path

import jpeglib

SPEC = Path(__file__).resolve().parents[1] / "packaging" / "stego.spec"
LIBRARY = "cjpeglib_6b.pyd" if sys.platform == "win32" else "cjpeglib_6b.abi3.so"


def test_the_spec_bundles_the_libjpeg_build_jpeglib_uses():
    # jpeglib loads its libjpeg build by file name at run time; the spec bundles only this one.
    assert jpeglib.version.get() == "6b"
    assert f'"{LIBRARY}"' in SPEC.read_text(encoding="utf-8")


def test_that_build_is_where_the_spec_looks():
    assert (Path(jpeglib.__file__).parent / "cjpeglib" / LIBRARY).is_file()


def test_the_icons_are_there_and_the_ico_has_every_size():
    from PIL import Image

    root = SPEC.parents[1]
    with Image.open(root / "src" / "stego" / "icon.png") as icon:
        assert icon.size == (256, 256) and icon.mode == "RGBA"
    with Image.open(root / "packaging" / "stego.ico") as ico:
        assert {16, 24, 32, 48, 256} <= {width for width, _ in ico.info["sizes"]}
