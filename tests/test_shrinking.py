"""Sturdy layout 2: messages that survive the image being shrunk as well as re-saved
(``stego.shrinking``)."""

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from PIL import Image

from images import camera_like, with_transparent_left_half
from stego import core, dct, shrinking
from stego.carriers import open_carrier
from stego.errors import CapacityError, DecryptionError, NotFoundError, StegoError, UnsupportedImageError

PASS = "correct horse battery staple"
MESSAGE = "Meet at the café at 9. Bring the blue notebook.".encode()
FILTERS = [Image.LANCZOS, Image.BICUBIC, Image.BILINEAR, Image.BOX]


@pytest.fixture(scope="module")
def picture():
    return camera_like((1000, 750), seed=4)


@pytest.fixture(params=["jpg", "png"])
def cover(request, picture, tmp_path):
    path = tmp_path / f"cover.{request.param}"
    picture.save(path, quality=92) if request.param == "jpg" else picture.save(path)
    return path


@pytest.fixture
def hidden(cover, tmp_path, fast_kdf):
    carrier = open_carrier(cover)
    result = core.hide(carrier, MESSAGE, PASS, params=fast_kdf, survives=640, rng=np.random.default_rng(1))
    assert result.sturdy and result.survives == 640 and result.step in shrinking.STEPS
    assert result.values_changed > 0
    path = tmp_path / f"hidden{cover.suffix}"
    carrier.save(path)
    return path


def passed_on(path, tmp_path, change, name="passed_on.jpg", **options):
    """``path`` as an app might pass it on: ``change``d, then saved (as a JPEG at quality 70)."""
    with Image.open(path) as image:
        image.load()
        out = tmp_path / name
        change(image.convert("RGB")).save(out, **({"quality": 70} | options))
    return out


def shrunk(longest, how=Image.LANCZOS):
    def change(image):
        scale = longest / max(image.size)
        return image.resize((round(image.width * scale), round(image.height * scale)), how)

    return change


def read(path, fast_kdf):
    return core.reveal(open_carrier(path), PASS, params=fast_kdf)


def test_reads_back_as_it_is(hidden, fast_kdf):
    assert read(hidden, fast_kdf) == MESSAGE


@pytest.mark.parametrize("how", FILTERS)
@pytest.mark.parametrize("longest", [640, 877])
def test_survives_shrinking_and_re_saving(hidden, tmp_path, fast_kdf, how, longest):
    assert read(passed_on(hidden, tmp_path, shrunk(longest, how)), fast_kdf) == MESSAGE


def test_survives_re_saving_without_shrinking(hidden, tmp_path, fast_kdf):
    assert read(passed_on(hidden, tmp_path, lambda image: image, quality=60), fast_kdf) == MESSAGE


def test_survives_being_forwarded(hidden, tmp_path, fast_kdf):
    once = passed_on(hidden, tmp_path, shrunk(800, Image.BICUBIC), "once.jpg", quality=80)
    assert read(passed_on(once, tmp_path, shrunk(640, Image.BILINEAR), "twice.jpg"), fast_kdf) == MESSAGE


@pytest.mark.parametrize("turn", [Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270, Image.FLIP_LEFT_RIGHT])
def test_survives_being_turned_and_shrunk(hidden, tmp_path, fast_kdf, turn):
    path = passed_on(hidden, tmp_path, lambda image: shrunk(700, Image.BOX)(image.transpose(turn)))
    assert read(path, fast_kdf) == MESSAGE


def test_survives_an_app_rounding_the_other_way(tmp_path, fast_kdf):
    # 1000 x 747 makes a 160 x 120 copy (119.52 rounds up); an app's 642 x 479 makes 160 x 119
    # (119.38), so reading has to try the shorter side a pixel larger.
    cover = tmp_path / "cover.png"
    camera_like((1000, 747), seed=5).save(cover)
    carrier = open_carrier(cover)
    core.hide(carrier, MESSAGE, PASS, params=fast_kdf, survives=640)
    carrier.save(tmp_path / "hidden.png")
    path = passed_on(tmp_path / "hidden.png", tmp_path, lambda image: image.resize((642, 479), Image.BICUBIC))
    assert shrinking.copy_size(1000, 747, 640) == (160, 120)
    assert shrinking.copy_size(642, 479, 640) == (160, 119)
    assert read(path, fast_kdf) == MESSAGE


def test_shrinking_below_the_size_picked_erases_it(hidden, tmp_path, fast_kdf):
    with pytest.raises((NotFoundError, StegoError)):
        read(passed_on(hidden, tmp_path, shrunk(400, Image.BOX)), fast_kdf)


def test_a_larger_size_survives_shrinking_to_it(tmp_path, fast_kdf):
    cover = tmp_path / "cover.jpg"
    camera_like((1600, 1200), seed=6).save(cover, quality=92)
    carrier = open_carrier(cover)
    core.hide(carrier, MESSAGE, PASS, params=fast_kdf, survives=1280)
    carrier.save(tmp_path / "hidden.jpg")
    assert read(passed_on(tmp_path / "hidden.jpg", tmp_path, shrunk(1280, Image.BOX)), fast_kdf) == MESSAGE


def test_wrong_passphrase_finds_nothing(hidden, fast_kdf):
    with pytest.raises(NotFoundError):
        core.reveal(open_carrier(hidden), "not the passphrase", params=fast_kdf)


def test_an_untouched_image_hides_nothing(cover, fast_kdf):
    with pytest.raises(NotFoundError):
        read(cover, fast_kdf)


def test_for_a_public_key(cover, tmp_path):
    private_key = X25519PrivateKey.generate()
    public = private_key.public_key().public_bytes_raw()
    carrier = open_carrier(cover)
    core.hide_for(carrier, MESSAGE, public, survives=640)
    carrier.save(tmp_path / "hidden.jpg")
    path = passed_on(tmp_path / "hidden.jpg", tmp_path, shrunk(700, Image.BILINEAR))
    assert core.reveal_with(open_carrier(path), private_key) == MESSAGE
    with pytest.raises(NotFoundError):
        core.reveal_with(open_carrier(path), X25519PrivateKey.generate())


def test_a_message_at_the_limit_fits_and_one_byte_more_does_not(cover, tmp_path, fast_kdf):
    limit = core.safe_capacity(open_carrier(cover), survives=640)
    assert limit == shrinking.capacity(open_carrier(cover), 640) > 50
    rng = np.random.default_rng(2)
    # Random bytes don't compress, so the message is exactly this size after compression.
    message = rng.bytes(limit - 1)  # one byte of compression overhead
    with pytest.raises(CapacityError):
        core.check_fits(open_carrier(cover), rng.bytes(limit + 8), survives=640)
    carrier = open_carrier(cover)
    try:
        core.hide(carrier, message, PASS, params=fast_kdf, survives=640)
    except CapacityError as error:  # the photo needed a stronger change, which holds less
        assert "stronger change" in str(error)
        return
    carrier.save(tmp_path / "full.png")
    assert read(tmp_path / "full.png", fast_kdf) == message


def test_short_messages_change_less(cover, fast_kdf):
    def change(message):
        # In brightness: after a change, a JPEG is decoded by this tool, whose colors differ from
        # libjpeg's by a little (``JpegCarrier.rgb``), but its brightness doesn't.
        carrier = open_carrier(cover)
        before = dct.luma_of(carrier.rgb(), color=True)
        core.hide(carrier, message, PASS, params=fast_kdf, survives=640, rng=np.random.default_rng(3))
        return ((dct.luma_of(carrier.rgb(), color=True) - before) ** 2).mean()

    limit = core.safe_capacity(open_carrier(cover), survives=640)
    # The change adds up with the bits hidden: a short message uses about a third as many (the
    # salt and header take 76 bytes either way).
    assert change(b"hi") < 0.6 * change(np.random.default_rng(4).bytes(limit - 1))


def test_the_step_grows_until_the_check_passes(cover, monkeypatch, fast_kdf):
    tried = []
    real = shrinking._passes_check

    def fails_at_first(picture, layout, step, *args):
        tried.append(step)
        return step >= 24 and real(picture, layout, step, *args)

    monkeypatch.setattr(shrinking, "_passes_check", fails_at_first)
    carrier = open_carrier(cover)
    result = core.hide(carrier, b"short", PASS, params=fast_kdf, survives=640)
    assert tried == [16, 20, 24] and result.step == 24
    # The reader tries each step; what failed was taken back.
    assert core.reveal(carrier, PASS, params=fast_kdf) == b"short"


def test_an_image_that_fails_every_check_is_refused_unchanged(cover, monkeypatch, fast_kdf):
    monkeypatch.setattr(shrinking, "_passes_check", lambda *args: False)
    carrier = open_carrier(cover)
    before = carrier.rgb()
    with pytest.raises(StegoError, match="test of what apps do"):
        core.hide(carrier, b"short", PASS, params=fast_kdf, survives=640)
    assert np.array_equal(carrier.rgb(), before)


def test_a_message_too_big_for_the_step_needed_is_refused_with_that_steps_limit(cover, monkeypatch, fast_kdf):
    tried = []

    def passes_from_24(picture, layout, step, *args):
        tried.append(step)
        return step >= 24

    monkeypatch.setattr(shrinking, "_passes_check", passes_from_24)
    carrier = open_carrier(cover)
    limit = core.safe_capacity(carrier, survives=640)
    at_24 = shrinking._limit(160 * 120, 24, core.PREFIX_SIZE, 16)
    before = carrier.rgb()
    with pytest.raises(CapacityError, match=f"limit is {at_24:,} bytes"):
        core.hide(carrier, np.random.default_rng(5).bytes(limit - 1), PASS, params=fast_kdf, survives=640)
    # Steps 20 and 24 were tried with as much of the message as fits them, and taken back.
    assert tried == [16, 20, 24] and 0 < at_24 < limit
    assert np.array_equal(carrier.rgb(), before)


def test_images_smaller_than_the_size_and_see_through_ones_are_refused(tmp_path, picture):
    picture.save(tmp_path / "small.png")
    assert "smaller than 1,280" in core.sturdy_problem(open_carrier(tmp_path / "small.png"), 1280)
    assert core.safe_capacity(open_carrier(tmp_path / "small.png"), survives=1280) == 0
    with pytest.raises(UnsupportedImageError):
        core.check_fits(open_carrier(tmp_path / "small.png"), b"hi", survives=1280)
    with_transparent_left_half(picture).save(tmp_path / "clear.png")
    assert "see-through" in core.sturdy_problem(open_carrier(tmp_path / "clear.png"), 640)
    with pytest.raises(ValueError):
        shrinking.problem(open_carrier(tmp_path / "small.png"), 800)


def test_grayscale_images_work(tmp_path, picture, fast_kdf):
    picture.convert("L").save(tmp_path / "gray.jpg", quality=92)
    carrier = open_carrier(tmp_path / "gray.jpg")
    core.hide(carrier, MESSAGE, PASS, params=fast_kdf, survives=640)
    carrier.save(tmp_path / "hidden.jpg")
    assert read(passed_on(tmp_path / "hidden.jpg", tmp_path, shrunk(700, Image.BOX)), fast_kdf) == MESSAGE


def test_a_jpeg_keeps_its_color_values(tmp_path, picture, fast_kdf):
    picture.save(tmp_path / "cover.jpg", quality=92)
    carrier = open_carrier(tmp_path / "cover.jpg")
    before = [plane.copy() for plane in carrier.coefficient_planes()]
    core.hide(carrier, MESSAGE, PASS, params=fast_kdf, survives=640)
    after = carrier.coefficient_planes()
    assert not np.array_equal(after[0], before[0])
    assert all(np.array_equal(a, b) for a, b in zip(after[1:], before[1:]))
    # Mostly the coarse values change: the change is smooth.
    changed = after[0] != before[0]
    assert changed[..., :2, :2].mean() > 10 * changed[..., 4:, 4:].mean()


@pytest.mark.parametrize("kind", ["jpg", "png"])
def test_carriers_add_a_brightness_change_and_take_it_back(tmp_path, picture, kind):
    path = tmp_path / f"cover.{kind}"
    picture.save(path, quality=92) if kind == "jpg" else picture.save(path)
    carrier = open_carrier(path)
    before = carrier.rgb().astype(np.float64)
    saved = carrier.checkpoint()
    height, width = carrier.size
    change = np.zeros((height, width), dtype=np.float32)
    change[: height // 2] = 6.0
    carrier.add_luma(change, np.random.default_rng(0))
    shifted = carrier.rgb().astype(np.float64) - before
    top, bottom = shifted[50 : height // 2 - 50], shifted[height // 2 + 50 :]
    assert abs(top.mean() - 6) < 0.5 and abs(bottom.mean()) < 0.2
    assert carrier.changed_since(saved) > 0
    carrier.restore(saved)
    assert carrier.changed_since(saved) == 0
    assert np.array_equal(carrier.rgb(), before.astype(np.uint8))


def test_candidates_are_the_shape_and_a_pixel_either_way_only_when_rounding_could_differ():
    assert shrinking._candidates(1600, 1200, 640) == [(160, 120)]
    assert shrinking._candidates(1200, 1600, 640) == [(120, 160)]
    assert shrinking._candidates(642, 479, 640) == [(160, 119), (160, 120)]
    assert shrinking.copy_size(4032, 3024, 1280) == (320, 240)


def test_survives_decoding_at_a_reduced_size_when_the_width_doesnt_divide(tmp_path, fast_kdf):
    # Decoded at a quarter, 2,566 pixels come out as 642 whose content fills 641.5: once shrunk on,
    # the picture is stretched by part of a pixel, which reading allows for.
    cover = tmp_path / "cover.jpg"
    camera_like((2566, 1925), seed=7).save(cover, quality=92)
    carrier = open_carrier(cover)
    core.hide(carrier, MESSAGE, PASS, params=fast_kdf, survives=640)
    carrier.save(tmp_path / "hidden.jpg")
    with Image.open(tmp_path / "hidden.jpg") as image:
        image.draft("RGB", (640, 480))
        assert image.size == (642, 482)
        decoded = image.convert("RGB")
    decoded.resize((640, 480), Image.BICUBIC).save(tmp_path / "app.jpg", quality=70)
    assert read(tmp_path / "app.jpg", fast_kdf) == MESSAGE


@pytest.mark.parametrize("number", range(8))
def test_trims_land_on_the_edges_that_were_the_senders_right_and_bottom(number):
    # Mark the sender's right column and bottom row, turn the picture as an app might, and check
    # the box trims the received picture on the edges the marks ended up on.
    sender = np.zeros((6, 10))
    sender[:, -1] += 1
    sender[-1, :] += 2
    turn = shrinking._TURNS[number]
    received = next(r for r in _all_turns(sender) if np.array_equal(turn(r), sender))
    left, top, right, bottom = shrinking._box(received.shape, number, 1.0, 0.5)
    height, width = received.shape
    edges = {"left": received[:, 0], "right": received[:, -1], "top": received[0], "bottom": received[-1]}
    trims = {"left": left, "top": top, "right": width - right, "bottom": height - bottom}
    for name, values in edges.items():
        if np.all(values % 2 == 1):  # the sender's right column
            assert trims[name] == 1.0
        elif np.all(values >= 2):  # the sender's bottom row
            assert trims[name] == 0.5
        else:
            assert trims[name] == 0


def _all_turns(picture):
    for mirrored in (picture, picture[:, ::-1]):
        for quarter_turns in range(4):
            yield np.rot90(mirrored, quarter_turns)


def test_reading_goes_on_past_a_damaged_read(hidden):
    # A wrong but decodable read (as when the picture was found in a way that left it too damaged)
    # doesn't end the search: a later way may read it whole.
    calls = []

    def open_message(read):
        calls.append(1)
        if len(calls) == 1:
            raise DecryptionError("damaged")
        return b"read"

    assert shrinking.reveal(open_carrier(hidden), b"k" * 32, core.PREFIX_SIZE, open_message) == b"read"
    assert len(calls) == 2
