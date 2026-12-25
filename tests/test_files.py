"""The files the tool writes: structure kept like the original's, nothing added, safe saving."""

import struct
import zlib

import numpy as np
import pytest
from PIL import Image, ImageCms
from PIL.PngImagePlugin import PngInfo

from images import photo_like
from stego import core
from stego.carriers import jpeg as jpeg_module
from stego.carriers import open_carrier
from stego.carriers import png as png_module
from stego.carriers.jpeg import _header
from stego.carriers.png import _chunk, _chunks
from stego.errors import UnsupportedImageError

PASS = "correct horse battery staple"
MESSAGE = b"meet at the usual place"


def hide_and_save(cover, out, kdf):
    carrier = open_carrier(cover)
    core.hide(carrier, MESSAGE, PASS, params=kdf)
    carrier.save(out)
    return carrier


def png_layout(path):
    return [(kind, len(chunk) - 12) for kind, chunk in _chunks(path.read_bytes())]


def rechunk_idat(path, piece):
    """Rewrite a PNG with its image data split into ``piece``-byte chunks, as libpng does (8 KB)."""
    chunks = _chunks(path.read_bytes())
    stream = b"".join(chunk[8:-4] for kind, chunk in chunks if kind == b"IDAT")
    parts = [b"\x89PNG\r\n\x1a\n"]
    for kind, chunk in chunks:
        if kind == b"IDAT":
            if stream:
                parts += [_chunk(b"IDAT", stream[i : i + piece]) for i in range(0, len(stream), piece)]
                stream = b""
        else:
            parts.append(chunk)
    path.write_bytes(b"".join(parts))


# --- PNG -------------------------------------------------------------------------------------


@pytest.fixture
def png_with_many_chunks(tmp_path):
    info = PngInfo()
    info.add(b"gAMA", struct.pack(">I", 45455))
    info.add(b"cHRM", struct.pack(">8I", 31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000))
    info.add(b"tIME", struct.pack(">HBBBBB", 2026, 6, 1, 12, 0, 0))
    info.add(b"bKGD", struct.pack(">HHH", 255, 255, 255))
    info.add_text("Author", "someone")
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    path = tmp_path / "cover.png"
    photo_like(size=(400, 300)).save(path, pnginfo=info, dpi=(72, 72), icc_profile=icc)
    rechunk_idat(path, 8192)
    return path


def test_png_keeps_every_chunk_in_order(png_with_many_chunks, tmp_path, fast_kdf):
    out = tmp_path / "out.png"
    hide_and_save(png_with_many_chunks, out, fast_kdf)
    before = _chunks(png_with_many_chunks.read_bytes())
    after = _chunks(out.read_bytes())

    assert [kind for kind, _ in after if kind != b"IDAT"] == [kind for kind, _ in before if kind != b"IDAT"]
    for (kind, old), (_, new) in zip(
        [c for c in before if c[0] != b"IDAT"], [c for c in after if c[0] != b"IDAT"]
    ):
        assert new == old, f"{kind} changed"
    data_sizes = [len(chunk) - 12 for kind, chunk in after if kind == b"IDAT"]
    assert set(data_sizes[:-1]) == {8192}  # image data cut into pieces the size of the original's
    assert core.reveal(open_carrier(out), PASS, params=fast_kdf) == MESSAGE


def test_interlaced_png_gets_a_warning(tmp_path):
    # A 1x1 image's interlaced and plain image data are identical, so flipping the flag is enough.
    path = tmp_path / "tiny.png"
    Image.new("RGB", (1, 1), (10, 20, 30)).save(path)
    chunks = _chunks(path.read_bytes())
    header = bytearray(chunks[0][1][8:-4])
    header[12] = 1
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", bytes(header)) + b"".join(c for _, c in chunks[1:]))

    assert "interlaced" in " ".join(open_carrier(path).warnings)


def test_animated_png_is_refused(tmp_path):
    path = tmp_path / "animated.png"
    photo_like(size=(64, 64)).save(path, save_all=True, append_images=[photo_like(size=(64, 64), seed=1)])
    with pytest.raises(UnsupportedImageError, match="Animated"):
        open_carrier(path)


def test_cut_off_png_is_refused(tmp_path):
    path = tmp_path / "cover.png"
    photo_like().save(path)
    path.write_bytes(path.read_bytes()[:-2000])
    with pytest.raises(UnsupportedImageError, match="cut off"):
        open_carrier(path)


# --- JPEG ------------------------------------------------------------------------------------


def test_jpeg_with_restart_markers_gets_a_warning(tmp_path):
    with_restarts = tmp_path / "restarts.jpg"
    photo_like(size=(640, 480)).save(with_restarts, quality=90, restart_marker_blocks=16)
    plain = tmp_path / "plain.jpg"
    photo_like(size=(640, 480)).save(plain, quality=90)

    assert "restart markers" in " ".join(open_carrier(with_restarts).warnings)
    assert open_carrier(plain).warnings == []


def test_cut_off_jpeg_is_refused(tmp_path):
    path = tmp_path / "cover.jpg"
    photo_like(size=(640, 480)).save(path, quality=90)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    with pytest.raises(UnsupportedImageError, match="cut off"):
        open_carrier(path)


# --- Both ------------------------------------------------------------------------------------


@pytest.fixture(params=["png", "jpg"])
def cover(request, tmp_path):
    path = tmp_path / f"cover.{request.param}"
    options = {"quality": 90} if request.param == "jpg" else {}
    photo_like(size=(640, 480)).save(path, **options)
    return path


def test_nothing_points_to_the_tool(cover, tmp_path, fast_kdf):
    out = tmp_path / f"out{cover.suffix}"
    hide_and_save(cover, out, fast_kdf)
    if cover.suffix == ".png":
        assert [k for k, _ in png_layout(out) if k != b"IDAT"] == [k for k, _ in png_layout(cover) if k != b"IDAT"]
    else:
        assert [m for m, _ in _header(out.read_bytes())[0]] == [m for m, _ in _header(cover.read_bytes())[0]]
    original, result = cover.read_bytes().lower(), out.read_bytes().lower()
    for word in [b"stego", b"python", b"pillow", b"jpeglib", b"libjpeg", b"numpy"]:
        assert result.count(word) == original.count(word), word


def test_saving_leaves_no_temporary_files(cover, tmp_path, fast_kdf):
    out = tmp_path / f"out{cover.suffix}"
    hide_and_save(cover, out, fast_kdf)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([cover.name, out.name])


def test_a_failed_save_leaves_the_existing_file_alone(cover, tmp_path, fast_kdf, monkeypatch):
    out = tmp_path / f"out{cover.suffix}"
    out.write_bytes(b"precious")
    carrier = open_carrier(cover)
    core.hide(carrier, MESSAGE, PASS, params=fast_kdf)

    def fail(*args):
        raise RuntimeError("disk full")

    monkeypatch.setattr(png_module, "_with_original_chunks", fail)
    monkeypatch.setattr(jpeg_module, "_with_metadata_from", fail)
    with pytest.raises(RuntimeError):
        carrier.save(out)
    assert out.read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([cover.name, out.name])


def test_overwriting_the_cover_itself_works(cover, fast_kdf):
    hide_and_save(cover, cover, fast_kdf)
    assert core.reveal(open_carrier(cover), PASS, params=fast_kdf) == MESSAGE
