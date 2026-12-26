"""The shrinking tool's parts (tools/survive_shrinking.py): hiding at a reference size, and reading
back what app pipelines made of it."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from images import camera_like

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import survive_shrinking as tool  # noqa: E402


def test_reference_size_keeps_the_shape_and_never_enlarges():
    assert tool.reference_size(4032, 3024, 640) == (640, 480)
    assert tool.reference_size(3024, 4032, 640) == (480, 640)
    assert tool.reference_size(981, 1472, 640) == (427, 640)
    assert tool.reference_size(500, 300, 640) == (500, 300)


def test_capacity_counts_the_error_correction():
    assert tool.capacity(0) == 0
    assert tool.capacity(8 * 76) == 0  # just the salt and header, protected
    assert 0 < tool.capacity(3000) < 3000 // 8 - 76


@pytest.fixture(scope="module")
def hidden():
    rgb = np.asarray(camera_like(size=(1600, 1200), seed=4))
    marker = tool.Marker(rgb, tool.Settings(size=640))
    marked, row = marker.hide()
    return rgb, marker, marked, row


def test_hiding_reaches_the_lattice_and_changes_little(hidden):
    rgb, marker, marked, row = hidden
    assert marker.units == 160 * 120 // 8  # the pixels of a copy a quarter of 640, 8 per bit
    assert row["left_over"] < 0.2  # of half a step: every bit as wanted, with room to spare
    assert row["psnr"] > 35
    assert row["flat_change"] < row["largest_change"]
    luma = tool.shrink(tool.brightness(marked), marker.ref)
    assert np.array_equal(marker.read_bits(marker.coefficients(luma))[: marker.used], marker.bits[: marker.used])


def test_reading_after_an_app_shrinks_and_re_saves(hidden):
    rgb, marker, marked, _ = hidden
    with Image.open(io.BytesIO(_png(rgb))) as original:
        original.load()
        data = tool.saved(marked, original)
    for name, pipeline in tool.pipelines(1600, 1200, 640):
        if name in ("lanczos 877 q70", "box 1024 q70", "turned, box 877 q70", "draft 640 q70"):
            result = marker.read(pipeline(data))
            assert result["wrong_bits"] < 0.02, name
            assert result["codeword_use"] is not None and result["codeword_use"] < 1, name


def test_reading_tries_a_pixel_either_way():
    # 1600 x 1195 makes a 160 x 120 copy (119.5 rounds up), but an app's 642 x 479 makes 160 x 119
    # (119.4): reading has to try the height a pixel larger than the shape it received gives.
    rgb = np.asarray(camera_like(size=(1600, 1195), seed=4))
    marker = tool.Marker(rgb, tool.Settings(size=640))
    assert marker.ref == (160, 120)
    marked, _ = marker.hide()
    result = marker.read(np.asarray(Image.fromarray(marked).resize((642, 479), Image.BICUBIC)))
    assert result["neighbour"] == [0, 1]
    assert result["wrong_bits"] < 0.02


def test_block_values_work_too():
    rgb = np.asarray(camera_like(size=(1600, 1200), seed=4))
    marker = tool.Marker(rgb, tool.Settings(size=640, domain="dct", step=80, weighting=0))
    assert marker.units == (480 // 8) * (640 // 8) * 5 // 8
    marked, row = marker.hide()
    assert row["left_over"] < 0.2
    assert marker.read(marked)["wrong_bits"] == 0


def test_an_untouched_photo_reads_as_noise():
    rgb = np.asarray(camera_like(size=(1600, 1200), seed=5))
    marker = tool.Marker(rgb, tool.Settings(size=640))
    assert 0.4 < marker.read(rgb)["wrong_bits"] < 0.6


def _png(rgb: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "PNG")
    return out.getvalue()
