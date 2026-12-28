"""The detection tests (``stego.detect``), and this tool against them.

The tests must catch crude hiding and leave untouched photo-like images alone, or their verdicts mean
nothing. And this tool's results must pass them: a later change that makes the tool easier to catch
fails here (``test_this_tool_passes``).

Pictures are ``camera_like`` (see tests/images.py): plain ``natural_like`` JPEGs score far outside
the range of real photos on calibration, with nothing hidden. Their colors are spread smoothly, so
the chi-square attack can't judge them as PNGs (it can once lowest bits are overwritten).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from images import camera_like, natural_like

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import evaluate  # noqa: E402  (its crude hiding methods are the controls)
from stego import core, detect  # noqa: E402
from stego.carriers import open_carrier  # noqa: E402
from stego.detect import Verdict  # noqa: E402

PASSPHRASE = "detection passphrase"


@pytest.fixture(scope="module")
def covers(tmp_path_factory):
    folder = tmp_path_factory.mktemp("covers")
    # Calibration scores this one near the middle of the normal range (-0.2 points), so a result's
    # verdict doesn't depend on run-to-run luck.
    picture = camera_like(size=(640, 480), seed=5)
    paths = {"PNG": folder / "cover.png", "JPEG": folder / "cover.jpg"}
    picture.save(paths["PNG"])
    picture.save(paths["JPEG"], quality=85)
    return paths


def findings(path):
    """Each test's finding for the image at ``path``, by test."""
    return {finding.test: finding for finding in detect.check(open_carrier(path))}


def verdicts(path):
    return {test: finding.verdict for test, finding in findings(path).items()}


SPA, RS, CHI_PIXELS = detect.SAMPLE_PAIRS, detect.RS_ANALYSIS, detect.CHI_SQUARE_PIXELS
CALIBRATION, CHI_JPEG = detect.CALIBRATION, detect.CHI_SQUARE_COEFFICIENTS
BAND_PNG, BAND_JPEG = detect.BAND_ALIGNMENT_PIXELS, detect.BAND_ALIGNMENT_COEFFICIENTS


def overwrite_lowest_bits(pixels, share, rng):
    flat = pixels.copy().reshape(-1)
    where = rng.choice(flat.size, int(share * flat.size), replace=False)
    flat[where] = (flat[where] & 0xFE) | rng.integers(0, 2, where.size).astype(np.uint8)
    return flat.reshape(pixels.shape)


# --- The scores ------------------------------------------------------------------------------


def test_spa_estimates_the_overwritten_share():
    pixels = np.array(natural_like(size=(512, 384), seed=3))
    rng = np.random.default_rng(0)
    assert abs(detect.spa(pixels)) < 0.03
    assert abs(detect.spa(overwrite_lowest_bits(pixels, 0.2, rng)) - 0.2) < 0.04


def test_spa_leaves_out_pure_black_and_white():
    """Values 0, 1, 254 and 255 don't count, so changing which of them a pixel has changes nothing."""
    pixels = np.array(camera_like(size=(320, 240), seed=1))
    pixels[:100, :100] = 255
    pixels[-60:, -60:] = 0
    changed = pixels.copy()
    changed[:100, :100] = np.random.default_rng(0).integers(254, 256, (100, 100, 3))
    changed[-60:, -60:] = 1
    assert detect.spa(changed) == detect.spa(pixels)


def test_rs_estimates_the_overwritten_share():
    pixels = np.array(natural_like(size=(512, 384), seed=3))
    rng = np.random.default_rng(0)
    assert abs(detect.rs(pixels)) < 0.03
    assert abs(detect.rs(overwrite_lowest_bits(pixels, 0.2, rng)) - 0.2) < 0.04


def test_rs_leaves_out_pure_black_and_white():
    pixels = np.array(camera_like(size=(320, 240), seed=1))
    pixels[:100, :100] = 255
    changed = pixels.copy()
    changed[:100, :100] = np.random.default_rng(0).integers(254, 256, (100, 100, 3))
    assert detect.rs(changed) == detect.rs(pixels)


def test_chi_square_tells_overwritten_bits_everywhere_or_from_the_top(tmp_path):
    # A JPEG decoded, as many PNGs are: its values are uneven enough for the test to tell.
    natural_like(size=(640, 480), seed=3).save(tmp_path / "decoded.jpg", quality=85)
    with Image.open(tmp_path / "decoded.jpg") as image:
        pixels = np.array(image)
    rng = np.random.default_rng(0)
    assert detect.chi_square_pixels(pixels) < 0.01
    assert detect.chi_square_pixels(overwrite_lowest_bits(pixels, 1.0, rng)) > 0.99
    top = pixels.copy()
    top[:48] = overwrite_lowest_bits(pixels[:48], 1.0, rng)  # the top 10%
    assert detect.chi_square_pixels(top) > 0.99
    assert detect.chi_square_pixels(overwrite_lowest_bits(pixels, 0.05, rng)) < 0.01  # spread out: missed


def test_chi_square_doesnt_judge_smoothly_spread_values():
    """In smooth pictures neighboring values are about as common as each other anyway, so pairs
    alike prove nothing; the shifted pairs show it."""
    assert detect.chi_square_pixels(np.array(camera_like(size=(640, 480), seed=5))) is None


def test_chi_square_on_jpeg_values(covers, tmp_path):
    rng = np.random.default_rng(0)
    assert detect.chi_square_coefficients(open_carrier(covers["JPEG"])) < 0.01
    out = tmp_path / "out.jpg"
    evaluate.jsteg(covers["JPEG"], out, 10**9, rng)  # every value other than 0 and 1
    assert detect.chi_square_coefficients(open_carrier(out)) > 0.9


def test_ale_falls_when_values_change_by_one():
    pixels = np.array(camera_like(size=(640, 480), seed=3))
    assert detect.ale(pixels) < 1.5  # smooth: only counting noise
    spiky = pixels // 3 * 3  # every third value: a histogram with high peaks
    changed = overwrite_lowest_bits(spiky, 0.0, np.random.default_rng(0))
    flat = changed.astype(np.int16).reshape(-1)
    where = np.random.default_rng(1).choice(flat.size, flat.size // 2, replace=False)
    flat[where] += np.random.default_rng(2).choice([-1, 1], where.size).astype(np.int16)
    smoothed = np.clip(flat, 0, 255).astype(np.uint8).reshape(pixels.shape)
    assert detect.ale(smoothed) < detect.ale(spiky) / 2


def test_calibration_rises_when_jpeg_values_change(covers, tmp_path):
    changed = tmp_path / "changed.jpg"
    count = open_carrier(covers["JPEG"]).usable_count
    evaluate.jpeg_crude(covers["JPEG"], changed, int(0.2 * count), np.random.default_rng(0))  # ~10% change
    assert detect.calibration(open_carrier(changed)) - detect.calibration(open_carrier(covers["JPEG"])) > 0.03


def test_recompression_dip_tells_a_resaved_jpeg(covers, tmp_path):
    once = tmp_path / "once.jpg"
    camera_like(size=(640, 480), seed=3).save(once, quality=75)
    twice = tmp_path / "twice.jpg"
    with Image.open(once) as image:
        image.save(twice, quality=90)  # re-saved at full size, as an app might
    assert detect.recompression_dip(open_carrier(once)) < 0.1
    assert detect.recompression_dip(open_carrier(covers["JPEG"])) < 0.1
    assert detect.recompression_dip(open_carrier(twice)) > 0.5


def test_histogram_gaps_tell_stretched_contrast():
    pixels = np.array(camera_like(size=(640, 480), seed=3))
    stretched = np.clip(np.rint(pixels * 1.2 - 25), 0, 255).astype(np.uint8)  # every 6th value missing
    assert detect.histogram_gaps(pixels) == 0
    assert detect.histogram_gaps(stretched) > 0.1


def test_scores_of_a_result_in_memory_are_those_of_the_saved_file(covers, tmp_path, fast_kdf):
    """So a result can be checked before it is saved."""
    for kind, cover in covers.items():
        carrier = open_carrier(cover)
        message = np.random.default_rng(0).bytes(core.safe_capacity(carrier))  # some change luma
        core.hide(carrier, message, PASSPHRASE, params=fast_kdf)
        in_memory = [finding.score for finding in detect.check(carrier)]
        out = tmp_path / f"out{cover.suffix}"
        carrier.save(out)
        assert in_memory == [finding.score for finding in detect.check(open_carrier(out))], kind
        assert in_memory != [finding.score for finding in detect.check(open_carrier(cover))], kind


# --- Verdicts --------------------------------------------------------------------------------


def test_verdicts_follow_the_ranges():
    two_sided = detect.CALIBRATION
    assert two_sided.verdict(0.0) is Verdict.NORMAL
    assert two_sided.verdict(two_sided.untouched[1] + 0.001) is Verdict.UNUSUAL
    assert two_sided.verdict(two_sided.untouched[0] - 0.001) is Verdict.UNUSUAL
    assert two_sided.verdict(two_sided.strong) is Verdict.STRONG
    one_sided = detect.SAMPLE_PAIRS
    assert one_sided.untouched[0] is None
    assert one_sided.verdict(-0.5) is Verdict.NORMAL  # far below zero is no sign of overwritten bits


def test_check_says_how_far_along_it_is(covers):
    for cover in covers.values():
        shares = []
        detect.check(open_carrier(cover), shares.append)
        assert shares == sorted(shares) and 0 < shares[0] < 1 and shares[-1] == 1.0
        assert len(shares) == len(detect.tests_for(open_carrier(cover)))


def test_each_image_gets_the_tests_for_its_format(covers):
    assert list(findings(covers["PNG"])) == [SPA, RS, CHI_PIXELS, BAND_PNG]
    assert list(findings(covers["JPEG"])) == [CALIBRATION, CHI_JPEG, BAND_JPEG]


@pytest.mark.parametrize("quality", [90, 75])
def test_untouched_images_are_normal(quality, tmp_path):
    for seed in (3, 5):
        picture = camera_like(size=(640, 480), seed=seed)
        png, jpg = tmp_path / f"{seed}.png", tmp_path / f"{seed}.jpg"
        picture.save(png)
        picture.save(jpg, quality=quality)
        expected = {SPA: Verdict.NORMAL, RS: Verdict.NORMAL, CHI_PIXELS: Verdict.CANT_JUDGE, BAND_PNG: Verdict.NORMAL}
        assert verdicts(png) == expected, seed
        # Sturdy mode can't be used on a JPEG at quality 75, nor can the test for it judge one.
        band = Verdict.NORMAL if quality > 80 else Verdict.CANT_JUDGE
        assert verdicts(jpg) == {CALIBRATION: Verdict.NORMAL, CHI_JPEG: Verdict.NORMAL, BAND_JPEG: band}, seed


def test_images_that_throw_a_test_off_are_not_judged(tmp_path):
    picture = camera_like(size=(640, 480), seed=3)
    picture.save(tmp_path / "once.jpg", quality=75)
    with Image.open(tmp_path / "once.jpg") as image:
        image.save(tmp_path / "resaved.jpg", quality=90)
    resaved = findings(tmp_path / "resaved.jpg")
    assert resaved[CALIBRATION].verdict is Verdict.CANT_JUDGE and "re-saved" in resaved[CALIBRATION].reason
    assert resaved[CALIBRATION].score is None
    assert resaved[CHI_JPEG].verdict is Verdict.NORMAL  # re-saving doesn't throw this one off

    stretched = np.clip(np.rint(np.array(picture) * 1.2 - 25), 0, 255).astype(np.uint8)
    Image.fromarray(stretched).save(tmp_path / "stretched.png")
    found = verdicts(tmp_path / "stretched.png")
    assert found[SPA] is found[RS] is Verdict.CANT_JUDGE

    small = camera_like(size=(96, 72), seed=3)
    small.save(tmp_path / "small.png")
    small.save(tmp_path / "small.jpg", quality=90)
    assert set(verdicts(tmp_path / "small.png").values()) == {Verdict.CANT_JUDGE}
    assert verdicts(tmp_path / "small.jpg")[CALIBRATION] is Verdict.CANT_JUDGE


def test_crude_hiding_is_caught(covers, tmp_path):
    rng = np.random.default_rng(0)
    values = open_carrier(covers["PNG"]).usable_count
    out = tmp_path / "out.png"
    evaluate.png_crude(covers["PNG"], out, int(0.3 * values), rng, overwrite=True)
    found = verdicts(out)
    assert found[SPA] is found[RS] is Verdict.STRONG
    evaluate.png_from_top(covers["PNG"], out, int(0.2 * values), rng)
    assert verdicts(out)[CHI_PIXELS] is Verdict.STRONG

    out = tmp_path / "out.jpg"
    evaluate.jpeg_crude(covers["JPEG"], out, int(0.4 * open_carrier(covers["JPEG"]).usable_count), rng)  # ~20%
    assert verdicts(out)[CALIBRATION] is Verdict.UNUSUAL  # in a picture this small; strong in a larger one:
    large = tmp_path / "large.jpg"
    camera_like(size=(1600, 1200), seed=8).save(large, quality=85)
    assert verdicts(large)[CALIBRATION] is Verdict.NORMAL
    evaluate.jpeg_crude(large, out, int(0.4 * open_carrier(large).usable_count), rng)
    assert verdicts(out)[CALIBRATION] is Verdict.STRONG
    evaluate.jsteg(covers["JPEG"], out, 10**9, rng)
    assert verdicts(out)[CHI_JPEG] is Verdict.STRONG
    eligible = sum(int(((p != 0) & (p != 1)).sum()) for p in open_carrier(covers["JPEG"]).coefficient_planes())
    evaluate.jsteg(covers["JPEG"], out, eligible // 5, rng, from_top=True)
    assert verdicts(out)[CHI_JPEG] is Verdict.STRONG


# --- This tool -------------------------------------------------------------------------------

# How far this tool's result at the safe limit may move each score from the original's. At this
# image size (640 x 480) the run-to-run spread of the shift is about 0.1 points for SPA and RS, 0.3%
# for HCF and 0.9 points for calibration (12 runs each); the bounds are about 5 times that.
#  - SPA and RS: overwriting the same number of lowest bits moves them by 1.4 to 2.4 points, so the
#    bound catches a change that starts overwriting bits.
#  - HCF and calibration: at this size even plain +-1 changes of the same number of bits stay within
#    their bounds (they stand out from this tool only in large photos; see PLAN.md), so these
#    bounds catch only gross changes, such as many more values being changed.
LARGEST_SHIFT = {"spa": 0.01, "rs": 0.01, "hcf": 0.015, "calibration": 0.045}


def scores(path):
    carrier = open_carrier(path)
    if carrier.kind == "JPEG":
        return {"calibration": detect.calibration(carrier)}
    pixels = carrier.rgb()
    return {"spa": detect.spa(pixels), "rs": detect.rs(pixels), "hcf": detect.hcf(pixels)}


@pytest.mark.parametrize("kind", ["PNG", "JPEG"])
def test_this_tool_passes(kind, covers, tmp_path, fast_kdf):
    cover = covers[kind]
    carrier = open_carrier(cover)
    core.hide(carrier, np.random.default_rng(0).bytes(core.safe_capacity(carrier)), PASSPHRASE, params=fast_kdf)
    out = tmp_path / f"out{cover.suffix}"
    carrier.save(out)
    assert verdicts(out) == verdicts(cover)
    assert set(verdicts(cover).values()) <= {Verdict.NORMAL, Verdict.CANT_JUDGE}

    before, after = scores(cover), scores(out)
    for name, bound in LARGEST_SHIFT.items():
        if name in before:
            shift = after[name] / before[name] - 1 if name == "hcf" else after[name] - before[name]
            assert abs(shift) < bound, (name, shift)


def test_the_spa_and_rs_bounds_catch_overwritten_bits(covers, tmp_path):
    """The control for ``test_this_tool_passes``: the same number of bits, overwritten."""
    cover = covers["PNG"]
    bits = 8 * core.safe_capacity(open_carrier(cover))
    out = tmp_path / "out.png"
    evaluate.png_crude(cover, out, bits, np.random.default_rng(0), overwrite=True)
    before, after = scores(cover), scores(out)
    for name in ("spa", "rs"):
        assert after[name] - before[name] > LARGEST_SHIFT[name], name


# --- Checking a result against its original (``detect.checked``) ----------------------------


def overwrite_carrier_bits(carrier, share, rng):
    """Crude hiding straight into a PNG carrier: lowest bits of a share of its color values overwritten."""
    values = carrier._pixels[:, : carrier._colors]
    flat = values.reshape(-1).copy()
    where = rng.choice(flat.size, int(share * flat.size), replace=False)
    flat[where] = (flat[where] & 0xFE) | rng.integers(0, 2, where.size).astype(np.uint8)
    carrier._pixels[:, : carrier._colors] = flat.reshape(values.shape)


@pytest.mark.parametrize("kind", ["PNG", "JPEG"])
def test_checked_tests_the_original_and_the_result(kind, covers, tmp_path, fast_kdf):
    cover = covers[kind]
    carrier = open_carrier(cover)
    message = np.random.default_rng(0).bytes(core.safe_capacity(carrier))
    result, changes = detect.checked(carrier, lambda report: core.hide(carrier, message, PASSPHRASE, params=fast_kdf, progress=report))
    assert result.values_changed > 0
    # The original was tested as it was, though hiding changed the carrier meanwhile.
    assert [change.before for change in changes] == detect.check(open_carrier(cover))
    out = tmp_path / f"out{cover.suffix}"
    carrier.save(out)
    assert [change.after for change in changes] == detect.check(open_carrier(out))
    assert not any(change.notable for change in changes)  # this tool, at its limit


def test_checked_notices_crude_hiding(covers):
    carrier = open_carrier(covers["PNG"])
    _, changes = detect.checked(carrier, lambda report: overwrite_carrier_bits(carrier, 0.3, np.random.default_rng(0)))
    spa = next(change for change in changes if change.test is SPA)
    assert spa.notable and spa.after.verdict is Verdict.STRONG and spa.shift > 0.2


def test_checked_says_how_far_along_it_is(covers, fast_kdf):
    carrier = open_carrier(covers["JPEG"])
    shares = []
    detect.checked(carrier, lambda report: core.hide(carrier, b"hi", PASSPHRASE, params=fast_kdf, progress=report), shares.append)
    assert shares == sorted(shares) and shares[-1] == 1.0
    assert any(share <= detect._HIDING for share in shares) and any(detect._HIDING < share < 1 for share in shares)


def test_checked_passes_on_a_failure_to_hide(covers):
    def fail(report):
        raise core.CapacityError("too big")

    with pytest.raises(core.CapacityError):
        detect.checked(open_carrier(covers["PNG"]), fail)


def test_a_change_is_notable_when_the_verdict_changes():
    near = detect.Finding(CALIBRATION, 0.039)
    over = detect.Finding(CALIBRATION, 0.041)
    assert detect.Change(near, over).notable  # moved little, but out of the range
    assert not detect.Change(near, detect.Finding(CALIBRATION, 0.03)).notable
    resaved = detect.Finding(CALIBRATION, None, "looks re-saved")
    assert detect.Change(near, resaved).notable and detect.Change(near, resaved).shift is None


# --- Band alignment: a test that knows this tool's sturdy mode -------------------------------


@pytest.mark.parametrize("kind", ["PNG", "JPEG"])
def test_band_alignment_tells_sturdy_mode(kind, covers, tmp_path, fast_kdf):
    cover = covers[kind]
    test = BAND_PNG if kind == "PNG" else BAND_JPEG
    assert findings(cover)[test].verdict is Verdict.NORMAL
    rng = np.random.default_rng(0)
    out = tmp_path / f"out{cover.suffix}"
    carrier = open_carrier(cover)
    core.hide(carrier, rng.bytes(core.safe_capacity(carrier)), PASSPHRASE, params=fast_kdf)
    carrier.save(out)
    assert findings(out)[test].verdict is Verdict.NORMAL  # normal mode leaves no such mark
    carrier = open_carrier(cover)
    core.hide(carrier, rng.bytes(core.safe_capacity(carrier, sturdy=True)), PASSPHRASE, params=fast_kdf, sturdy=True)
    carrier.save(out)
    assert findings(out)[test].verdict is Verdict.STRONG


def test_band_alignment_doesnt_judge_pictures_on_steps_of_their_own(tmp_path):
    picture = camera_like(size=(640, 480), seed=5)
    picture.save(tmp_path / "q75.jpg", quality=75)
    assert findings(tmp_path / "q75.jpg")[BAND_JPEG].reason == detect.COARSE
    with Image.open(tmp_path / "q75.jpg") as image:
        image.save(tmp_path / "resaved.jpg", quality=90)
        image.save(tmp_path / "decoded.png")
    assert findings(tmp_path / "resaved.jpg")[BAND_JPEG].reason == detect.RESAVED
    assert findings(tmp_path / "decoded.png")[BAND_PNG].reason == detect.DECODED


# --- Notes on the file -------------------------------------------------------------------------


def test_file_notes_on_a_jpeg(tmp_path):
    picture = camera_like(size=(320, 240), seed=1)
    picture.save(tmp_path / "plain.jpg", quality=85)
    notes = detect.file_notes(open_carrier(tmp_path / "plain.jpg"))
    assert "Its compression tables are libjpeg's standard ones at quality 85" in notes[0]
    assert "Its metadata names no camera." in notes

    exif = Image.Exif()
    exif[271], exif[272], exif[305] = "Canon", "Canon EOS R5", "Firmware 1.0"
    picture.save(tmp_path / "camera.jpg", quality=85, exif=exif)
    data = (tmp_path / "camera.jpg").read_bytes()
    (tmp_path / "camera.jpg").write_bytes(data + b"appended")
    notes = detect.file_notes(open_carrier(tmp_path / "camera.jpg"))
    assert "Its metadata names a camera: Canon EOS R5." in notes
    assert "Its metadata gives the software that last saved it as \u201cFirmware 1.0\u201d." in notes
    assert "8 bytes follow the end of the picture, where some hiding tools put their data." in notes


def test_jpeg_tables_of_its_own_are_told_apart():
    own = [detect._STANDARD_LUMA + 1, detect._STANDARD_CHROMA]
    assert detect.standard_quality(own) is None
    assert detect.standard_quality([detect._libjpeg_table(detect._STANDARD_LUMA, 92)]) == 92


def test_file_notes_tell_pngs_compressed_as_pillow_does(covers, tmp_path, fast_kdf):
    pillow = "compressed exactly as Pillow"
    assert any(pillow in note for note in detect.file_notes(open_carrier(covers["PNG"])))
    picture = camera_like(size=(640, 480), seed=5)
    picture.save(tmp_path / "other.png", compress_level=9)
    assert not any(pillow in note for note in detect.file_notes(open_carrier(tmp_path / "other.png")))
    carrier = open_carrier(tmp_path / "other.png")  # this tool's result, whatever the original's encoder
    core.hide(carrier, b"hello", PASSPHRASE, params=fast_kdf)
    carrier.save(tmp_path / "result.png")
    assert any(pillow in note for note in detect.file_notes(open_carrier(tmp_path / "result.png")))

    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("Software", "Snipping Tool")
    picture.save(tmp_path / "shot.png", pnginfo=info, compress_level=1)
    assert detect.file_notes(open_carrier(tmp_path / "shot.png")) == [
        "Its metadata gives the software that made it as \u201cSnipping Tool\u201d."
    ]


# --- Calibration on small pictures ---


@pytest.mark.parametrize(
    "size, reach", [((384, 480), 0.15), ((640, 480), 0.11), ((1600, 1200), 0.05), ((2400, 1800), 0.04)]
)
def test_calibrations_range_is_wider_for_small_pictures(tmp_path, size, reach):
    path = tmp_path / "picture.jpg"
    Image.new("RGB", size).save(path)
    scale = CALIBRATION.widened(open_carrier(path))
    assert CALIBRATION.range(scale) == pytest.approx((-reach, reach))
    assert CALIBRATION.verdict(reach - 0.001, scale) is Verdict.NORMAL
    assert CALIBRATION.verdict(-reach - 0.001, scale) is Verdict.UNUSUAL
    assert CALIBRATION.verdict(2 * reach + 0.001, scale) is Verdict.STRONG
    assert BAND_JPEG.widened(open_carrier(path)) == 1  # the others don't depend on the size


def test_small_untouched_pictures_arent_flagged_by_calibration(tmp_path):
    # At quality 75, since at 90 these computer-made pictures score up to -6 points even whole.
    photo = camera_like(size=(1600, 1200), seed=8)
    old = 0
    for number in range(8):
        x, y = 140 * number, 90 * number
        path = tmp_path / f"{number}.jpg"
        photo.crop((x, y, x + 384, y + 480)).save(path, quality=75)
        finding = findings(path)[CALIBRATION]
        assert finding.verdict is Verdict.NORMAL, finding
        old += CALIBRATION.verdict(finding.score) is not Verdict.NORMAL
    assert old  # the range for large photos would have flagged some


def test_a_picture_too_small_for_calibration_isnt_judged(tmp_path):
    camera_like(size=(384, 384), seed=6).save(tmp_path / "small.jpg", quality=90)
    finding = findings(tmp_path / "small.jpg")[CALIBRATION]
    assert finding.verdict is Verdict.CANT_JUDGE and finding.reason == detect.SMALL
