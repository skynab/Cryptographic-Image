"""The commands, run the way a user would (with the real Argon2 settings)."""

import getpass
import io
import os
import sys

import numpy as np
import pytest

from PIL import Image

from images import camera_like, natural_like, photo_like
from stego.cli import main

PASS = "correct horse battery staple"


@pytest.fixture
def cover(tmp_path):
    path = tmp_path / "cover.png"
    photo_like(size=(200, 150)).save(path)
    return path


@pytest.fixture
def type_passphrases(monkeypatch):
    """Answer the hidden passphrase prompts with the given strings, in order."""
    answers = []

    def fake_getpass(prompt=""):
        if not answers:
            raise AssertionError(f"Unexpected passphrase prompt: {prompt!r}")
        return answers.pop(0)

    monkeypatch.setattr(getpass, "getpass", fake_getpass)

    def set_answers(*values):
        answers[:] = values
        return answers

    return set_answers


def test_embed_then_extract(cover, tmp_path, type_passphrases, capsys):
    out = tmp_path / "out.png"
    type_passphrases(PASS, PASS)
    assert main(["embed", str(cover), "-o", str(out), "-m", "Meet at the café at 9."]) == 0
    assert "Hid 23 bytes" in capsys.readouterr().out

    type_passphrases(PASS)
    assert main(["extract", str(out)]) == 0
    assert capsys.readouterr().out == "Meet at the café at 9.\n"


def test_capacity(cover, capsys):
    assert main(["capacity", str(cover)]) == 0
    output = capsys.readouterr().out
    assert "90,000 usable values" in output  # 200 x 150 pixels x 3 colors
    assert "up to 171 bytes" in output  # 90,000 x 2% = 1,800 bits = 225 bytes, minus 54 overhead


def test_message_file_and_output_file(cover, tmp_path, type_passphrases):
    data = os.urandom(150)  # not text
    (tmp_path / "secret.bin").write_bytes(data)
    out = tmp_path / "out.png"
    type_passphrases(PASS, PASS)
    assert main(["embed", str(cover), "-o", str(out), "-f", str(tmp_path / "secret.bin")]) == 0

    type_passphrases(PASS)
    assert main(["extract", str(out), "-o", str(tmp_path / "recovered.bin")]) == 0
    assert (tmp_path / "recovered.bin").read_bytes() == data


def test_binary_message_needs_an_output_file(cover, tmp_path, type_passphrases, capsys):
    (tmp_path / "secret.bin").write_bytes(b"\xff\xfe\x00 not utf-8")
    out = tmp_path / "out.png"
    type_passphrases(PASS, PASS)
    main(["embed", str(cover), "-o", str(out), "-f", str(tmp_path / "secret.bin")])

    type_passphrases(PASS)
    assert main(["extract", str(out)]) == 1
    assert "isn't plain text" in capsys.readouterr().err


def test_wrong_passphrase(cover, tmp_path, type_passphrases, capsys):
    out = tmp_path / "out.png"
    type_passphrases(PASS, PASS)
    main(["embed", str(cover), "-o", str(out), "-m", "hello"])

    type_passphrases("not the passphrase")
    assert main(["extract", str(out)]) == 1
    assert "No hidden message found, or the passphrase is wrong." in capsys.readouterr().err


def test_mismatched_passphrases_write_nothing(cover, tmp_path, type_passphrases, capsys):
    out = tmp_path / "out.png"
    type_passphrases(PASS, PASS + "x")
    assert main(["embed", str(cover), "-o", str(out), "-m", "hello"]) == 1
    assert "don't match" in capsys.readouterr().err
    assert not out.exists()


def test_existing_output_needs_force(cover, tmp_path, type_passphrases, capsys):
    out = tmp_path / "out.png"
    out.write_bytes(b"already here")
    assert main(["embed", str(cover), "-o", str(out), "-m", "hello"]) == 1
    assert "already exists" in capsys.readouterr().err
    assert out.read_bytes() == b"already here"

    type_passphrases(PASS, PASS)
    assert main(["embed", str(cover), "-o", str(out), "-m", "hello", "--force"]) == 0


def test_output_must_stay_png(cover, tmp_path, capsys):
    assert main(["embed", str(cover), "-o", str(tmp_path / "out.jpg"), "-m", "hello"]) == 1
    assert "Save the result as a .png file" in capsys.readouterr().err


def test_problems_are_reported_before_asking_for_a_passphrase(cover, tmp_path, type_passphrases, capsys):
    type_passphrases()  # any prompt fails the test
    assert main(["embed", str(cover), "-o", str(tmp_path / "out.png"), "-f", str(cover)]) == 1
    assert "too big" in capsys.readouterr().err
    assert main(["embed", str(cover), "-o", str(tmp_path / "out.png"), "-m", ""]) == 1
    assert "empty" in capsys.readouterr().err


@pytest.mark.parametrize("extension", [".jpg", ".jpeg", ".JPG"])
def test_jpeg_embed_then_extract(extension, tmp_path, type_passphrases, capsys):
    cover = tmp_path / "cover.jpg"
    photo_like(size=(640, 480)).save(cover, quality=90)
    out = tmp_path / f"out{extension}"
    type_passphrases(PASS, PASS)
    assert main(["embed", str(cover), "-o", str(out), "-m", "hello from a JPEG"]) == 0

    type_passphrases(PASS)
    assert main(["extract", str(out)]) == 0
    assert capsys.readouterr().out.endswith("hello from a JPEG\n")


def test_jpeg_output_must_stay_jpeg(tmp_path, capsys):
    cover = tmp_path / "cover.jpg"
    photo_like().save(cover)
    assert main(["embed", str(cover), "-o", str(tmp_path / "out.png"), "-m", "hello"]) == 1
    assert "Save the result as a .jpg file" in capsys.readouterr().err


def test_progressive_note_comes_before_the_passphrase_prompt(tmp_path, monkeypatch, capsys):
    cover = tmp_path / "cover.jpg"
    photo_like(size=(640, 480)).save(cover, quality=90, progressive=True)

    def stop_at_prompt(prompt=""):
        assert "Note: This JPEG is progressive" in capsys.readouterr().out
        raise KeyboardInterrupt

    monkeypatch.setattr(getpass, "getpass", stop_at_prompt)
    assert main(["embed", str(cover), "-o", str(tmp_path / "out.jpg"), "-m", "hello"]) == 130


def test_ctrl_c_cancels_cleanly(cover, tmp_path, monkeypatch, capsys):
    def press_ctrl_c(prompt=""):
        raise KeyboardInterrupt

    monkeypatch.setattr(getpass, "getpass", press_ctrl_c)
    out = tmp_path / "out.png"
    assert main(["embed", str(cover), "-o", str(out), "-m", "hello"]) == 130
    assert "Cancelled" in capsys.readouterr().err
    assert not out.exists()


class FakeTerminal(io.StringIO):
    def isatty(self):
        return True


def test_message_typed_at_the_prompt(cover, tmp_path, type_passphrases, monkeypatch, capsys):
    """Keeps the message out of the shell's history, unlike -m."""
    monkeypatch.setattr(sys, "stdin", FakeTerminal("a private message\n"))
    out = tmp_path / "out.png"
    type_passphrases(PASS, PASS)
    assert main(["embed", str(cover), "-o", str(out)]) == 0
    assert "Type the message" in capsys.readouterr().out

    type_passphrases(PASS)
    assert main(["extract", str(out)]) == 0
    assert capsys.readouterr().out == "a private message\n"  # the Enter before Ctrl+Z isn't kept


def test_message_piped_in(cover, tmp_path, type_passphrases, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO("piped café\n".encode())))
    out = tmp_path / "out.png"
    type_passphrases(PASS, PASS)
    assert main(["embed", str(cover), "-o", str(out)]) == 0
    assert "Type the message" not in capsys.readouterr().out

    type_passphrases(PASS)
    main(["extract", str(out), "-o", str(tmp_path / "message.txt")])
    assert (tmp_path / "message.txt").read_bytes() == "piped café\n".encode()  # kept exactly


@pytest.mark.parametrize(("passphrase", "noted"), [("short", True), ("several random words", False)])
def test_short_passphrase_gets_a_note(passphrase, noted, cover, tmp_path, type_passphrases, capsys):
    type_passphrases(passphrase, passphrase)
    assert main(["embed", str(cover), "-o", str(tmp_path / "out.png"), "-m", "hello"]) == 0
    assert ("passphrase is short" in capsys.readouterr().out) == noted


def test_missing_file(tmp_path, capsys):
    assert main(["capacity", str(tmp_path / "nope.png")]) == 1
    error = capsys.readouterr().err
    assert "nope.png" in error and "No such file" in error


# --- Public-key mode -------------------------------------------------------------------------


@pytest.fixture
def key_file(tmp_path, type_passphrases, capsys):
    path = tmp_path / "private.key"
    type_passphrases(PASS, PASS)
    assert main(["keygen", "-o", str(path)]) == 0
    output = capsys.readouterr().out
    public = next(line for line in output.splitlines() if line.startswith("pub1"))
    return path, public


def test_keygen_saves_a_key_and_shows_the_public_key(key_file, capsys):
    path, public = key_file
    assert path.exists()
    assert main(["pubkey", str(path)]) == 0
    assert capsys.readouterr().out.strip() == public


def test_keygen_wont_overwrite_without_force(key_file, capsys):
    path, _ = key_file
    assert main(["keygen", "-o", str(path)]) == 1
    assert "already exists" in capsys.readouterr().err


@pytest.mark.parametrize("give", ["text", "file"])
def test_embed_for_a_public_key_then_extract_with_the_key_file(
    give, key_file, cover, tmp_path, type_passphrases, capsys
):
    path, public = key_file
    to = public if give == "text" else str(path)  # the private key file holds the public key too
    out = tmp_path / "out.png"
    type_passphrases()  # hiding for a key asks for no passphrase
    assert main(["embed", str(cover), "-o", str(out), "-m", "Meet at the café at 9.", "--to", to]) == 0
    assert "Hid 23 bytes" in capsys.readouterr().out

    type_passphrases(PASS)
    assert main(["extract", str(out), "--key", str(path)]) == 0
    assert capsys.readouterr().out == "Meet at the café at 9.\n"


def test_extract_with_the_wrong_key_file_passphrase(key_file, cover, tmp_path, type_passphrases, capsys):
    path, public = key_file
    out = tmp_path / "out.png"
    assert main(["embed", str(cover), "-o", str(out), "-m", "hello", "--to", public]) == 0
    type_passphrases("wrong passphrase")
    assert main(["extract", str(out), "--key", str(path)]) == 1
    assert "passphrase for this key file is wrong" in capsys.readouterr().err


def test_mistyped_public_key_is_reported_before_the_message_prompt(cover, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("never read"))
    bad = "pub1" + "a" * 58
    assert main(["embed", str(cover), "-o", str(tmp_path / "out.png"), "--to", bad]) == 1
    assert "mistyped or incomplete" in capsys.readouterr().err
    assert sys.stdin.read() == "never read"


def test_capacity_mentions_public_key_mode(cover, capsys):
    assert main(["capacity", str(cover)]) == 0
    assert "(155 when hiding it for a public key)" in capsys.readouterr().out


# --- Sturdy mode -----------------------------------------------------------------------------


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "photo.jpg"
    natural_like((640, 480), seed=4).save(path, quality=92)
    return path


def test_sturdy_embed_survives_re_saving_and_needs_no_option_to_read(photo, tmp_path, type_passphrases, capsys):
    out = tmp_path / "out.jpg"
    type_passphrases(PASS, PASS)
    assert main(["embed", str(photo), "-o", str(out), "-m", "Meet at the café at 9.", "--sturdy"]) == 0
    output = capsys.readouterr().out
    assert "Hid 23 bytes" in output and "in sturdy mode" in output
    assert "re-saved as a JPEG at quality 70 or more" in output

    with Image.open(out) as image:
        image.save(tmp_path / "resaved.jpg", quality=75)
    type_passphrases(PASS)
    assert main(["extract", str(tmp_path / "resaved.jpg")]) == 0
    assert capsys.readouterr().out == "Meet at the café at 9.\n"


def test_sturdy_embed_for_a_public_key(key_file, photo, tmp_path, type_passphrases, capsys):
    path, public = key_file
    out = tmp_path / "out.jpg"
    assert main(["embed", str(photo), "-o", str(out), "-m", "hello", "--to", public, "--sturdy"]) == 0
    with Image.open(out) as image:
        image.save(tmp_path / "resaved.jpg", quality=80)
    capsys.readouterr()
    type_passphrases(PASS)
    assert main(["extract", str(tmp_path / "resaved.jpg"), "--key", str(path)]) == 0
    assert capsys.readouterr().out == "hello\n"


def test_capacity_mentions_sturdy_mode(photo, cover, capsys):
    assert main(["capacity", str(photo)]) == 0
    assert "In sturdy mode (--sturdy), which survives re-saving, up to 157 bytes (136 for" in capsys.readouterr().out
    assert main(["capacity", str(cover)]) == 0  # 200 x 150 pixels: too few blocks
    assert "Sturdy mode (--sturdy) can't be used: This image is too small" in capsys.readouterr().out


def test_sturdy_problems_are_reported_before_asking_for_a_passphrase(tmp_path, type_passphrases, capsys):
    natural_like((640, 480)).save(tmp_path / "web.jpg", quality=70)
    type_passphrases()  # no prompt expected
    assert main(["embed", str(tmp_path / "web.jpg"), "-o", str(tmp_path / "out.jpg"), "-m", "hi", "--sturdy"]) == 1
    assert "compressed too strongly" in capsys.readouterr().err
    assert not (tmp_path / "out.jpg").exists()


def test_embed_that_survives_shrinking(tmp_path, type_passphrases, capsys):
    photo = tmp_path / "photo.jpg"
    camera_like((1000, 750), seed=3).save(photo, quality=92)
    out = tmp_path / "out.jpg"
    type_passphrases(PASS, PASS)
    assert main(["embed", str(photo), "-o", str(out), "-m", "Meet at the café at 9.", "--survives-shrinking", "640"]) == 0
    output = capsys.readouterr().out
    assert "in sturdy mode, to survive shrinking to 640 pixels" in output
    assert "shrunk to as small as 640 pixels" in output

    with Image.open(out) as image:
        image.resize((700, 525), Image.BILINEAR).save(tmp_path / "app.jpg", quality=70)
    type_passphrases(PASS)
    assert main(["extract", str(tmp_path / "app.jpg")]) == 0
    assert capsys.readouterr().out == "Meet at the café at 9.\n"


def test_capacity_lists_each_size_it_can_survive_shrinking_to(tmp_path, capsys):
    camera_like((1000, 750), seed=3).save(tmp_path / "photo.jpg", quality=92)
    assert main(["capacity", str(tmp_path / "photo.jpg")]) == 0
    output = capsys.readouterr().out
    assert "Surviving shrinking to 640 pixels too (--survives-shrinking 640), up to 133 bytes" in output
    assert "(--survives-shrinking 960), up to" in output
    assert "Surviving shrinking to 1,280 pixels (--survives-shrinking 1280) can't be used: This image is smaller" in output
    assert "fine texture" in output


def test_only_the_sizes_it_knows_can_be_picked(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["embed", "a.jpg", "-o", "b.jpg", "--survives-shrinking", "800"])
    error = capsys.readouterr().err
    assert "invalid choice" in error and "800" in error and "1280" in error


def test_any_message_can_be_redirected_to_a_file(cover, tmp_path, type_passphrases, monkeypatch, capsys):
    # A redirected stdout on Windows writes the old code page, which has no arrows, emoji or Chinese.
    message = "Arrow → party 🎉 中文"
    out = tmp_path / "out.png"
    type_passphrases(PASS, PASS)
    assert main(["embed", str(cover), "-o", str(out), "-m", message]) == 0
    capsys.readouterr()

    redirected = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="surrogateescape")
    monkeypatch.setattr(sys, "stdout", redirected)
    type_passphrases(PASS)
    assert main(["extract", str(out)]) == 0
    redirected.flush()
    assert redirected.buffer.getvalue().decode("utf-8").replace("\r\n", "\n") == message + "\n"


def test_check_reports_every_test_and_needs_no_passphrase(tmp_path, type_passphrases, capsys):
    type_passphrases()  # no prompt expected
    camera = tmp_path / "camera.jpg"
    natural_like((1280, 960), seed=5).resize((640, 480)).save(camera, quality=85)
    assert main(["check", str(camera)]) == 0
    output = capsys.readouterr().out
    assert f"{camera}: JPEG image" in output
    assert "  Calibration (stored JPEG values changed by one): " in output
    assert "  Chi-square attack (" in output
    assert "No test found anything outside the range of untouched photos." in output
    assert "  Band alignment (this tool's sturdy mode" in output
    assert "  About the file (" in output and "    Its metadata names no camera." in output
    assert output.rstrip().endswith("with nothing hidden.")  # what the results do and don't mean


def test_check_flags_crude_hiding(tmp_path, capsys):
    pixels = np.array(natural_like((640, 480), seed=3))
    pixels &= 0xFE  # every lowest bit overwritten, with zeros
    pixels |= np.random.default_rng(0).integers(0, 2, pixels.shape).astype(np.uint8)
    Image.fromarray(pixels).save(tmp_path / "crude.png")
    assert main(["check", str(tmp_path / "crude.png")]) == 0
    output = capsys.readouterr().out
    assert "Far outside that range. Looks like the lowest bits of many color values were overwritten." in output
    assert "3 of the 4 tests found strong signs of the hiding they look for." in output


def test_check_goes_on_after_an_image_it_cant_read(cover, tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("not an image")
    assert main(["check", str(tmp_path / "notes.txt"), str(cover)]) == 1
    captured = capsys.readouterr()
    assert "notes.txt isn't an image this tool can read" in captured.err
    assert f"{cover}: PNG image" in captured.out and not captured.out.startswith("\n")


def test_check_texts():
    from stego import detect, notes

    assert notes.untouched_text(detect.CALIBRATION) == "-4% to +4%"
    assert notes.untouched_text(detect.SAMPLE_PAIRS) == "up to +10%"
    small = detect.Finding(detect.CALIBRATION, -0.068, scale=3.75)
    assert notes.finding_details(small) == "-6.8%; untouched photos this small -15% to +15%. Normal."
    assert notes.untouched_text(detect.CHI_SQUARE_COEFFICIENTS) == "up to 0.01"
    assert notes.score_text(detect.SAMPLE_PAIRS, 0.0149) == "+1.5%"
    assert notes.score_text(detect.CHI_SQUARE_PIXELS, 0.991) == "0.99"
    found = detect.Finding(detect.CALIBRATION, 0.051)
    assert notes.finding_details(found) == "+5.1%; untouched photos -4% to +4%. Unusual: outside that range."
    assert notes.check_summary([found]) == "The test scored outside the range of untouched photos."
    normal = detect.Finding(detect.CHI_SQUARE_COEFFICIENTS, 0.0)
    assert notes.check_summary([found, normal]) == "1 of the 2 tests scored outside the range of untouched photos."


def test_embed_checks_the_result_before_saving(cover, tmp_path, type_passphrases, capsys):
    type_passphrases(PASS, PASS)
    assert main(["embed", str(cover), "-o", str(tmp_path / "out.png"), "-m", "hello"]) == 0
    output = capsys.readouterr().out
    assert "Checked before saving: the detection tests saw no notable change (the largest: " in output

    type_passphrases(PASS, PASS)
    assert main(["embed", str(cover), "-o", str(tmp_path / "out2.png"), "-m", "hello", "--no-check"]) == 0
    assert "detection tests" not in capsys.readouterr().out


def test_before_saving_texts():
    from stego import detect, notes

    cal = detect.CALIBRATION
    quiet = detect.Change(detect.Finding(cal, -0.007), detect.Finding(cal, -0.004))
    assert notes.result_check([quiet]) == (
        "Checked before saving: the detection tests saw no notable change (the largest: Calibration, +0.3 points)."
    )
    moved = detect.Change(detect.Finding(cal, -0.007), detect.Finding(cal, -0.157))
    assert notes.result_check([moved]) == (
        "Checked before saving: Calibration moved from -0.7% to -15.7%, now outside the range of untouched "
        "photos. A shorter message changes the image less."
    )
    lost = detect.Change(detect.Finding(cal, -0.007), detect.Finding(cal, None, detect.RESAVED))
    assert "Calibration can no longer judge the result: it looks re-saved after earlier compression." in (
        notes.result_check([lost])
    )
    neither = detect.Change(detect.Finding(cal, None, detect.SMALL), detect.Finding(cal, None, detect.SMALL))
    assert notes.result_check([neither]) == "Checked before saving: none of the detection tests could judge this image."
    reasons = {detect.FEW, detect.SMALL, detect.COMBED, detect.RESAVED, detect.SMOOTH}
    reasons |= {detect.COARSE, detect.DECODED, detect.NEAR_MIDDLES}
    assert set(detect.BRIEF) == reasons  # every reason a test gives has a brief form
