"""The commands, run the way a user would (with the real Argon2 settings)."""

import getpass
import os

import pytest

from images import photo_like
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
    with pytest.raises(KeyboardInterrupt):
        main(["embed", str(cover), "-o", str(tmp_path / "out.jpg"), "-m", "hello"])


def test_missing_file(tmp_path, capsys):
    assert main(["capacity", str(tmp_path / "nope.png")]) == 1
    error = capsys.readouterr().err
    assert "nope.png" in error and "No such file" in error
