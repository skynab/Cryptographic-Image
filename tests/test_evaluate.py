"""The evaluation tool's detectors must actually detect crude hiding, or its reports mean nothing."""

import sys
from pathlib import Path

import numpy as np
import pytest

from images import natural_like

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import evaluate  # noqa: E402
from stego import core  # noqa: E402
from stego.carriers import open_carrier  # noqa: E402


@pytest.fixture(scope="module")
def pixels():
    return np.array(natural_like(size=(512, 384), seed=3))


def overwrite_lowest_bits(pixels, share, rng):
    flat = pixels.copy().reshape(-1)
    where = rng.choice(flat.size, int(share * flat.size), replace=False)
    flat[where] = (flat[where] & 0xFE) | rng.integers(0, 2, where.size).astype(np.uint8)
    return flat.reshape(pixels.shape)


def test_spa_estimates_the_overwritten_share(pixels):
    rng = np.random.default_rng(0)
    assert abs(evaluate.spa(pixels)) < 0.03
    assert abs(evaluate.spa(overwrite_lowest_bits(pixels, 0.2, rng)) - 0.2) < 0.04


def test_calibration_rises_when_jpeg_values_change(tmp_path):
    rng = np.random.default_rng(0)
    cover = tmp_path / "cover.jpg"
    natural_like(size=(512, 384), seed=3).save(cover, quality=85)
    changed = tmp_path / "changed.jpg"
    count = evaluate.open_carrier(cover).usable_count
    evaluate.jpeg_crude(cover, changed, int(0.2 * count), rng)  # about 10% of values change
    before = evaluate.calibration(cover, tmp_path / "scratch.jpg")
    after = evaluate.calibration(changed, tmp_path / "scratch.jpg")
    assert after - before > 0.03


def test_quality_scores_of_identical_images(pixels):
    assert evaluate.psnr(pixels, pixels) == float("inf")
    assert evaluate.ssim(pixels, pixels) == pytest.approx(1.0)
    assert evaluate.ssim(pixels, overwrite_lowest_bits(pixels, 0.5, np.random.default_rng(0))) < 1.0


def test_report_runs(tmp_path, capsys):
    cover = tmp_path / "cover.png"
    natural_like(size=(320, 240), seed=4).save(cover)
    evaluate.evaluate(cover, tmp_path, np.random.default_rng(0))
    report = capsys.readouterr().out
    assert "this tool" in report and "control: LSB overwrite" in report


@pytest.mark.parametrize("suffix", [".png", ".jpg"])
def test_layout_1_comparison_makes_images_the_tool_still_reads(suffix, tmp_path):
    """Also tests reading layout 1 on more images than the two saved samples."""
    cover = tmp_path / f"cover{suffix}"
    natural_like(size=(400, 300), seed=5).save(cover, **({"quality": 85} if suffix == ".jpg" else {}))
    out = tmp_path / f"out{suffix}"
    message = b"made the old way"
    evaluate.hide_with_layout_1(cover, out, message, np.random.default_rng(0))
    assert core.reveal(open_carrier(out), evaluate.PASSPHRASE, params=evaluate.FAST_KDF) == message


def test_band_alignment_notices_sturdy_mode_at_its_limit(tmp_path):
    cover = tmp_path / "cover.jpg"
    natural_like(size=(640, 480), seed=3).save(cover, quality=92)
    limit = core.safe_capacity(open_carrier(cover), sturdy=True)
    evaluate.hide_sturdy(cover, tmp_path / "out.jpg", np.random.default_rng(0).bytes(limit))
    assert evaluate.alignment_z(cover, evaluate.band_alignment(cover)) == 0
    assert evaluate.alignment_z(tmp_path / "out.jpg", evaluate.band_alignment(cover)) > 3
