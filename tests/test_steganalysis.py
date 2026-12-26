"""The modern detector's parts (tools/steganalysis.py): features and the ensemble classifier."""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

from images import camera_like, natural_like

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import steganalysis  # noqa: E402
from stego.carriers import open_carrier  # noqa: E402


def test_spam_features():
    pixels = np.array(natural_like(size=(256, 192), seed=1))
    features = steganalysis.spam(pixels)
    assert features.shape == (steganalysis.SPAM_SIZE,) == (686,)
    # Each block of 7 is a probability distribution (of the next difference, given two before).
    sums = features.reshape(2, 7, 7, 7).sum(axis=3)
    assert np.allclose(sums[sums > 0], 1)
    # Mirroring swaps directions the features average together, so changes nothing.
    assert np.allclose(steganalysis.spam(pixels[:, ::-1]), features)


def test_dctr_features(tmp_path):
    camera_like(size=(256, 192), seed=1).save(tmp_path / "a.jpg", quality=90)
    carrier = open_carrier(tmp_path / "a.jpg")
    features = steganalysis.dctr(carrier.luma_coefficients(), carrier.luma_steps(), 90)
    assert features.shape == (steganalysis.DCTR_SIZE,) == (8000,)
    assert np.allclose(features.reshape(1600, 5).sum(axis=1), 1)  # 64 patterns x 25 groups of positions
    changed = carrier.luma_coefficients().copy()
    changed[..., 0, 1] += np.random.default_rng(0).integers(-1, 2, changed.shape[:2]).astype(np.int16)
    assert not np.allclose(steganalysis.dctr(changed, carrier.luma_steps(), 90), features)


def test_dctr_step():
    assert steganalysis.dctr_step(75) == 4.0
    assert steganalysis.dctr_step(95) == pytest.approx(0.8)


def test_detection_error():
    assert steganalysis.detection_error(np.array([0.1, 0.2]), np.array([0.8, 0.9])) == 0
    assert steganalysis.detection_error(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0.5


def test_ensemble_tells_apart_what_differs_and_not_what_doesnt():
    rng = np.random.default_rng(0)
    cover = rng.normal(0, 1, (300, 50))
    stego = cover + rng.normal(0, 0.1, cover.shape)
    stego[:, :5] += 2.0  # a shift in a few features: the best possible P_E is about 0.013
    errors = steganalysis.split_error(cover, stego, splits=2)
    assert max(errors) < 0.1
    same = rng.normal(0, 1, cover.shape)
    errors = steganalysis.split_error(cover, same, splits=2)
    assert min(errors) > 0.35


def test_spam_and_the_ensemble_catch_heavy_plus_minus_one_changes():
    """The whole chain on small pictures: +-1 changes at every second value are easy to catch."""
    rng = np.random.default_rng(0)
    covers, stegos = [], []
    for seed in range(60):
        pixels = np.array(natural_like(size=(128, 128), seed=seed))[..., 0]
        covers.append(steganalysis.spam(pixels))
        flat = pixels.astype(np.int16).ravel().copy()
        where = rng.random(flat.size) < 0.5
        flat[where] += rng.choice([-1, 1], where.sum()).astype(np.int16)
        stegos.append(steganalysis.spam(np.clip(flat, 0, 255).reshape(pixels.shape)))
    errors = steganalysis.split_error(np.array(covers), np.array(stegos), splits=2)
    assert max(errors) < 0.2


def test_dctr_is_quick_enough_for_512_pixel_crops(tmp_path):
    camera_like(size=(512, 512), seed=2).save(tmp_path / "crop.jpg", quality=90)
    carrier = open_carrier(tmp_path / "crop.jpg")
    started = time.perf_counter()
    steganalysis.dctr(carrier.luma_coefficients(), carrier.luma_steps(), 90)
    assert time.perf_counter() - started < 5


def test_modern_detector_makes_every_version_of_a_photo(tmp_path):
    import modern_detector

    natural_like(size=(512, 512), seed=3).resize((256, 256)).convert("L").save(tmp_path / "photo.pgm")
    covers = tmp_path / "covers"
    covers.mkdir()
    index, features = modern_detector._one_photo((0, str(tmp_path / "photo.pgm"), str(covers), (90,)))
    assert index == 0
    for kind, size, names in (("PNG", 686, modern_detector.variants("PNG")), ("JPEG 90", 8000, modern_detector.variants("JPEG"))):
        assert features[f"{kind} cover"].shape == (size,)
        for name in names:
            assert features[f"{kind} {name}"].shape == (size,)
            assert not np.array_equal(features[f"{kind} {name}"], features[f"{kind} cover"]), (kind, name)
    assert features["PNG tool 0.02 rate"][0] == pytest.approx(0.02, abs=0.002)
