"""The window, driven the way a person would: fill in the fields, press the buttons.

File dialogs are replaced by functions that return a chosen path. Skipped where no display is
available.
"""

import os
import time

import pytest

tk = pytest.importorskip("tkinter")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from images import camera_like, natural_like, photo_like  # noqa: E402
from stego import core, gui  # noqa: E402
from stego.carriers import open_carrier  # noqa: E402

PASS = "correct horse battery staple"
MESSAGE = "Meet at the café at 9.\nBring the blue notebook."


@pytest.fixture(scope="module")
def root():
    """One hidden window for all tests: starting Tk is slow, and repeating it can fail on Windows."""
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip("no display to open a window on")
    window.withdraw()
    yield window
    window.destroy()


@pytest.fixture
def app(root, fast_kdf):
    window = gui.App(root, params=fast_kdf)
    yield window
    finish(window)  # don't leave work running into the next test
    for child in root.winfo_children():
        child.destroy()


@pytest.fixture
def cover(tmp_path):
    path = tmp_path / "holiday.png"
    photo_like().save(path)
    return path


def choose(monkeypatch, path):
    """The next file dialog "chooses" ``path``."""
    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **_: str(path))
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **_: str(path))


def finish(app, timeout=30):
    """Let the window run until the background work is done."""
    deadline = time.monotonic() + timeout
    app.root.update()
    while app.busy:
        assert time.monotonic() < deadline, "the window never finished"
        app.root.update()
        time.sleep(0.01)
    app.root.update()


def fill_hide_page(app, monkeypatch, cover, message=MESSAGE, passphrase=PASS, repeat=PASS):
    page = app.hide_page
    choose(monkeypatch, cover)
    page.choose_cover()
    page.message.insert("1.0", message)
    page.passphrase.set(passphrase)
    page.repeat.set(repeat)
    return page


def status(page):
    return page.status.cget("text")


def test_hide_then_read(app, cover, tmp_path, monkeypatch, fast_kdf):
    page = fill_hide_page(app, monkeypatch, cover)
    assert "PNG image. It can safely hide up to" in page.cover_info.cget("text")

    out = tmp_path / "out.png"
    choose(monkeypatch, out)
    page.hide_button.invoke()
    finish(app)
    assert "Hid 48 bytes" in status(page) and "Delete the original" in status(page)
    assert page.passphrase.get() == page.repeat.get() == ""
    assert core.reveal(open_carrier(out), PASS, params=fast_kdf) == MESSAGE.encode()

    reader = app.read_page
    choose(monkeypatch, out)
    reader.choose_image()
    reader.passphrase.set(PASS)
    reader.read_button.invoke()
    finish(app)
    assert reader.message.get("1.0", "end-1c") == MESSAGE
    assert "Found a 48-byte message" in status(reader)
    assert reader.passphrase.get() == ""

    saved = tmp_path / "message.txt"
    choose(monkeypatch, saved)
    reader.save_button.invoke()
    assert saved.read_bytes() == MESSAGE.encode()


def test_problems_are_shown_before_asking_where_to_save(app, cover, monkeypatch):
    page = fill_hide_page(app, monkeypatch, cover, repeat="something else")
    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **_: pytest.fail("asked where to save"))
    page.hide_button.invoke()
    assert status(page) == "The two passphrases don't match."

    page.repeat.set(PASS)
    page.message.delete("1.0", "end")
    page.hide_button.invoke()
    assert status(page) == "The message is empty."


def test_message_size_is_counted_against_the_limit(app, cover, monkeypatch):
    page = fill_hide_page(app, monkeypatch, cover, message="x" * 10)
    page._update_size()
    limit = core.safe_capacity(open_carrier(cover))
    assert page.size.cget("text").endswith(f"of {limit:,} bytes")

    page.message.delete("1.0", "end")
    page.message.insert("1.0", os.urandom(800).hex())  # random, so it hardly compresses
    page._update_size()
    assert page.size.cget("text").endswith("too long")


def test_short_passphrase_gets_a_note(app):
    page = app.hide_page
    page.passphrase.set("short")
    assert "short" in page.passphrase_note.cget("text")
    page.passphrase.set("several random words here")
    assert page.passphrase_note.cget("text") == ""


def test_result_must_keep_the_format(app, cover, tmp_path, monkeypatch):
    page = fill_hide_page(app, monkeypatch, cover)
    choose(monkeypatch, tmp_path / "out.jpg")
    page.hide_button.invoke()
    assert "Save the result as a .png file" in status(page)
    assert not (tmp_path / "out.jpg").exists()


def test_wrong_passphrase_finds_nothing(app, cover, monkeypatch):
    reader = app.read_page
    choose(monkeypatch, cover)
    reader.choose_image()
    reader.passphrase.set("wrong passphrase")
    reader.read_button.invoke()
    finish(app)
    assert "No hidden message found" in status(reader)
    assert reader.save_button.instate(["disabled"])


def test_a_message_that_isnt_text_can_be_saved(app, cover, tmp_path, monkeypatch, fast_kdf):
    data = bytes(range(256))
    carrier = open_carrier(cover)
    core.hide(carrier, data, PASS, params=fast_kdf)
    carrier.save(cover)

    reader = app.read_page
    choose(monkeypatch, cover)
    reader.choose_image()
    reader.passphrase.set(PASS)
    reader.read_button.invoke()
    finish(app)
    assert "isn't plain text" in status(reader)
    assert reader.message.get("1.0", "end-1c") == ""

    saved = tmp_path / "message.bin"
    choose(monkeypatch, saved)
    reader.save_button.invoke()
    assert saved.read_bytes() == data


def test_found_message_cant_be_edited(app):
    reader = app.read_page
    reader._show(b"original")
    reader.message.focus_force()
    reader.message.event_generate("<Key>", keysym="x")
    reader.message.event_generate("<<Paste>>")
    assert reader.message.get("1.0", "end-1c") == "original"


def test_window_stays_open_while_hiding(app, cover, tmp_path, monkeypatch):
    page = fill_hide_page(app, monkeypatch, cover)
    choose(monkeypatch, tmp_path / "out.png")
    page.hide_button.invoke()
    assert app.busy
    app.close()
    assert "Please wait" in status(page)
    finish(app)
    assert "Hid" in status(page)


# --- Public-key mode -------------------------------------------------------------------------


def make_keys(app, monkeypatch, path):
    page = app.keys_page
    page.passphrase.set(PASS)
    page.repeat.set(PASS)
    choose(monkeypatch, path)
    page.make_button.invoke()
    finish(app)
    return page.public.get()


def test_make_keys_hide_for_them_and_read(app, cover, tmp_path, monkeypatch):
    key_file = tmp_path / "private.key"
    public = make_keys(app, monkeypatch, key_file)
    assert public.startswith("pub1") and key_file.exists()
    assert "Saved your private key" in status(app.keys_page)
    assert app.keys_page.passphrase.get() == ""

    page = fill_hide_page(app, monkeypatch, cover, passphrase="", repeat="")
    page.lock.set("key")
    page._lock_changed()
    page.recipient.set(public)
    out = tmp_path / "out.png"
    choose(monkeypatch, out)
    page.hide_button.invoke()
    finish(app)
    assert "Only the owner of the private key" in status(page)

    reader = app.read_page
    reader.image.set(str(out))
    reader.unlock.set("key")
    reader._unlock_changed()
    reader.key_file.set(str(key_file))
    reader.passphrase.set(PASS)
    reader.read_button.invoke()
    finish(app)
    assert reader.message.get("1.0", "end-1c") == MESSAGE


def test_choosing_a_lock_shows_the_matching_fields(app):
    page = app.hide_page
    assert page.passphrase_labels[0].winfo_manager() == "grid"
    page.lock.set("key")
    page._lock_changed()
    assert page.passphrase_labels[0].winfo_manager() == ""  # hidden
    assert all(widget.winfo_manager() == "grid" for widget in page._key_widgets)


def test_mistyped_public_key_is_reported(app, cover, monkeypatch):
    page = fill_hide_page(app, monkeypatch, cover)
    page.lock.set("key")
    page._lock_changed()
    page.recipient.set("pub1" + "a" * 58)
    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **_: pytest.fail("asked where to save"))
    page.hide_button.invoke()
    assert "mistyped or incomplete" in status(page)


def test_public_key_of_a_key_file_can_be_shown_and_copied(app, tmp_path, monkeypatch):
    key_file = tmp_path / "private.key"
    public = make_keys(app, monkeypatch, key_file)
    page = app.keys_page
    page.public.set("")
    choose(monkeypatch, key_file)
    page.show_button.invoke()
    assert page.public.get() == public
    page.copy_button.invoke()
    assert app.root.clipboard_get() == public


def test_a_location_in_the_photo_is_warned_about(app, tmp_path, monkeypatch):
    photo = tmp_path / "photo.jpg"
    exif = Image.Exif()
    exif[0x8825] = {1: "N", 2: (38.0, 32.0, 5.0), 3: "W", 4: (28.0, 37.0, 32.0)}
    natural_like((640, 480), seed=4).save(photo, quality=92, exif=exif)
    page = fill_hide_page(app, monkeypatch, photo)
    assert "Note: This image's details include the GPS location" in page.cover_info.cget("text")


def test_sturdy_mode_survives_re_saving(app, tmp_path, monkeypatch, fast_kdf):
    photo = tmp_path / "photo.jpg"
    natural_like((640, 480), seed=4).save(photo, quality=92)
    page = fill_hide_page(app, monkeypatch, photo)
    assert "It can safely hide up to" in page.cover_info.cget("text")
    assert all(widget.winfo_manager() == "" for widget in page._sturdy_widgets)  # explained once chosen
    page.sturdy_check.invoke()
    assert "In sturdy mode it can hide up to 157 bytes" in page.cover_info.cget("text")
    assert all(widget.winfo_manager() == "grid" for widget in page._sturdy_widgets)
    page._update_size()
    assert page.size.cget("text") == "48 of 157 bytes"

    out = tmp_path / "out.jpg"
    choose(monkeypatch, out)
    page.hide_button.invoke()
    finish(app)
    assert "in sturdy mode" in status(page) and "quality 70 or more" in status(page)
    with Image.open(out) as image:
        image.save(tmp_path / "resaved.jpg", quality=75)
    assert core.reveal(open_carrier(tmp_path / "resaved.jpg"), PASS, params=fast_kdf) == MESSAGE.encode()


def test_sturdy_mode_says_why_it_cant_be_used(app, cover, monkeypatch):
    page = fill_hide_page(app, monkeypatch, cover)  # 320 x 240: too small
    page.sturdy_check.invoke()
    assert "Sturdy mode can't be used: This image is too small" in page.cover_info.cget("text")
    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **_: pytest.fail("asked where to save"))
    page.hide_button.invoke()
    assert "too small" in status(page)


def test_sturdy_mode_can_shrink_the_image_first(app, tmp_path, monkeypatch, fast_kdf):
    photo = tmp_path / "photo.jpg"
    natural_like((2000, 1500), seed=5).save(photo, quality=95)
    page = fill_hide_page(app, monkeypatch, photo)
    page.sturdy_check.invoke()
    assert "up to 2,122 bytes" in page.cover_info.cget("text")
    page.fit.set("1024")
    page.shrink_check.invoke()
    shrinking = "up to 508 bytes. It will be shrunk from 2,000 × 1,500 to 1,024 × 768 pixels."
    assert shrinking in page.cover_info.cget("text")
    page.fit.set("tiny")
    page.refresh_cover()
    assert "at least 256" in page.cover_info.cget("text")
    page.fit.set("4000")
    page.refresh_cover()
    assert "no larger than 4,000 pixels already" in page.cover_info.cget("text")

    page.fit.set("1024")
    out = tmp_path / "out.jpg"
    choose(monkeypatch, out)
    page.hide_button.invoke()
    finish(app)
    assert status(page).startswith("Shrank the image from 2,000 × 1,500 to 1,024 × 768 pixels. Hid 48")
    with Image.open(out) as image:
        assert image.size == (1024, 768)
        image.save(tmp_path / "resaved.jpg", quality=75)
    assert core.reveal(open_carrier(tmp_path / "resaved.jpg"), PASS, params=fast_kdf) == MESSAGE.encode()

    page.sturdy_check.invoke()  # shrinking only happens in sturdy mode
    info = page.cover_info.cget("text")
    assert "It can safely hide up to" in info and "shrunk" not in info


def test_sturdy_mode_can_survive_shrinking(app, tmp_path, monkeypatch, fast_kdf):
    photo = tmp_path / "photo.jpg"
    camera_like((1600, 1200), seed=4).save(photo, quality=92)
    page = fill_hide_page(app, monkeypatch, photo)
    page.sturdy_check.invoke()
    assert page.survives.get() == "sturdy"  # survives re-saving, as before
    assert all(widget.winfo_manager() == "grid" for widget in page._shrink_widgets)
    page.survives.set("960")
    page._survives_changed()
    info = page.cover_info.cget("text")
    assert "Surviving shrinking to 960 pixels, it can hide up to 382 bytes" in info
    assert "fine texture" in info
    assert all(widget.winfo_manager() == "" for widget in page._shrink_widgets)  # the app shrinks it
    page._update_size()
    assert page.size.cget("text") == "48 of 382 bytes"

    out = tmp_path / "out.jpg"
    choose(monkeypatch, out)
    page.hide_button.invoke()
    finish(app, timeout=60)
    assert "to survive shrinking to 960 pixels" in status(page)
    assert "as small as 960 pixels" in status(page)
    with Image.open(out) as image:
        image.resize((1000, 750), Image.BOX).save(tmp_path / "app.jpg", quality=70)
    assert core.reveal(open_carrier(tmp_path / "app.jpg"), PASS, params=fast_kdf) == MESSAGE.encode()


def test_surviving_shrinking_says_when_the_photo_is_too_small(app, tmp_path, monkeypatch):
    photo = tmp_path / "photo.jpg"
    camera_like((1000, 750), seed=4).save(photo, quality=92)
    page = fill_hide_page(app, monkeypatch, photo)
    page.sturdy_check.invoke()
    page.survives.set("1280")
    page._survives_changed()
    assert "smaller than 1,280 pixels" in page.cover_info.cget("text")
    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **_: pytest.fail("asked where to save"))
    page.hide_button.invoke()
    assert "smaller than 1,280 pixels" in status(page)
    page.survives.set("960")
    page._survives_changed()
    assert "it can hide up to" in page.cover_info.cget("text")


def test_hiding_shows_how_far_along_it_is(app, cover, tmp_path, monkeypatch, fast_kdf):
    real_hide = core.hide

    def slow_hide(*args, progress, **options):
        progress(0.5)
        time.sleep(0.3)  # long enough for the window to show it
        return real_hide(*args, progress=progress, **options)

    monkeypatch.setattr(gui.core, "hide", slow_hide)
    page = fill_hide_page(app, monkeypatch, cover)
    seen, set_status = [], page.set_status

    def recording(text, **options):  # each status, with the bar's mode at the time
        seen.append((text, str(page.progress.cget("mode"))))
        set_status(text, **options)

    monkeypatch.setattr(page, "set_status", recording)
    choose(monkeypatch, tmp_path / "out.png")
    page.hide_button.invoke()
    finish(app)
    # Hiding fills the first 90% of the bar; checking the result with the detection tests, the rest.
    assert (f"Hiding the message… {round(50 * gui.detect._HIDING)}%", "determinate") in seen
    assert "Hid 48 bytes" in status(page)
    assert str(page.progress.cget("mode")) == "indeterminate"  # ready for work that can't measure itself


def test_the_window_has_its_own_icon(app):
    assert app._icon is not None and (app._icon.width(), app._icon.height()) == (256, 256)


# --- Looks ---------------------------------------------------------------------------------


def bar_kind(page):
    """What the status bar shows: None while hidden, else "Info", "Success" or "Critical"."""
    if page.status_bar.winfo_manager() != "grid":
        return None
    return str(page.status_bar.cget("style")).split(".")[0]


def test_the_status_bar_says_how_it_went(app, cover, tmp_path, monkeypatch):
    page = fill_hide_page(app, monkeypatch, cover, repeat="something else")
    assert bar_kind(page) is None  # nothing to say yet
    page.hide_button.invoke()
    assert bar_kind(page) == "Critical"
    assert str(page.status_icon.cget("image")[0]) == str(app.theme.icons["Critical"])

    page.repeat.set(PASS)
    choose(monkeypatch, tmp_path / "out.png")
    page.hide_button.invoke()
    assert bar_kind(page) == "Info"  # while working
    finish(app)
    assert bar_kind(page) == "Success" and "Hid 48 bytes" in status(page)

    page.set_status("")
    assert bar_kind(page) is None


def test_notes_take_no_room_until_they_have_something_to_say(app, cover, monkeypatch):
    page = app.hide_page
    assert page.cover_info.winfo_manager() == "" and page.size.winfo_manager() == ""
    fill_hide_page(app, monkeypatch, cover)
    page._update_size()
    assert page.cover_info.winfo_manager() == "grid" and page.size.winfo_manager() == "grid"
    page.passphrase.set("short")
    assert page.passphrase_note.winfo_manager() == "grid"
    page.lock.set("key")
    page._lock_changed()
    assert page.passphrase_note.winfo_manager() == ""  # hidden with its group, though it has text


def test_each_page_has_one_main_button_in_the_accent_color(app):
    main = {page: [b for b in page._buttons if str(b.cget("style")) == "Accent.TButton"] for page in app.pages}
    assert main == {
        app.hide_page: [app.hide_page.hide_button],
        app.read_page: [app.read_page.read_button],
        app.keys_page: [app.keys_page.make_button],
        app.check_page: [app.check_page.check_button],
    }


def test_the_look_is_made_once_per_window(app, root):
    assert gui.theme.apply(root) is app.theme
    assert app.theme.style.theme_use() == "stego"
    assert {"Card.border", "Entry.field", "Accent.Button.border"} <= set(app.theme.style.element_names())
    assert app.theme.px(16) == round(16 * root.winfo_fpixels("1i") / 96)


def test_field_labels_line_up_across_cards(app):
    widths = {int(card.grid_columnconfigure(0, "minsize")) for page in app.pages for card in page.cards}
    assert len(widths) == 1 and widths.pop() >= max(l.winfo_reqwidth() for l in app.hide_page.field_labels)


def labels(frame):
    return [child.cget("text") for child in frame.winfo_children()]


def test_check_an_image(app, tmp_path, monkeypatch):
    page = app.check_page
    assert labels(page.results) == ["The tests' results appear here."]
    image = tmp_path / "camera.jpg"
    natural_like((1280, 960), seed=5).resize((640, 480)).save(image, quality=85)
    choose(monkeypatch, image)
    page.choose_image()
    page.check_button.invoke()
    finish(app)
    shown = labels(page.results)
    assert shown[0] == "Calibration" and shown[1] == "Looks for stored JPEG values changed by one."
    assert shown[2].endswith("untouched photos this small -11% to +11%. Normal.")
    assert "Chi-square attack" in shown and "Band alignment" in shown
    assert gui.notes.FILE_NOTES in shown and "Its metadata names no camera." in shown
    assert status(page) == "No test found anything outside the range of untouched photos."
    assert str(page.status_bar.cget("style")) == "Info.InfoBar.TFrame"  # news, not "all clear"


def test_check_shows_what_stands_out(app, tmp_path, monkeypatch):
    pixels = np.array(natural_like((640, 480), seed=3))
    pixels = (pixels & 0xFE) | np.random.default_rng(0).integers(0, 2, pixels.shape).astype(np.uint8)
    image = tmp_path / "crude.png"
    Image.fromarray(pixels).save(image)
    page = app.check_page
    choose(monkeypatch, image)
    page.choose_image()
    page.check_button.invoke()
    finish(app)
    assert "found strong signs" in status(page)
    assert str(page.status_bar.cget("style")) == "Caution.InfoBar.TFrame"
    colored = [c for c in page.results.winfo_children() if str(c.cget("foreground")) == gui._ERROR]
    assert colored and colored[0].cget("text").startswith("+")  # SPA's estimate, far outside its range

    choose(monkeypatch, tmp_path / "another.png")
    page.choose_image()  # a new image clears the old results
    assert labels(page.results) == ["The tests' results appear here."] and status(page) == ""


def test_check_needs_an_image(app):
    app.check_page.check_button.invoke()
    assert status(app.check_page) == "Choose the image to check."


def test_hiding_checks_the_result_before_saving(app, cover, tmp_path, monkeypatch, fast_kdf):
    page = fill_hide_page(app, monkeypatch, cover)
    choose(monkeypatch, tmp_path / "out.png")
    page.hide_button.invoke()
    finish(app)
    assert "(0.0" in status(page) and "%). Checked before saving: the detection tests saw no notable change" in status(page)
    assert str(page.status_bar.cget("style")) == "Success.InfoBar.TFrame"

    real_hide = core.hide

    def crude_hide(carrier, *args, **options):  # hides properly, then overwrites lowest bits too
        result = real_hide(carrier, *args, **options)
        values = carrier._pixels[:, : carrier._colors]
        values[...] = (values & 0xFE) | np.random.default_rng(0).integers(0, 2, values.shape).astype(np.uint8)
        return result

    monkeypatch.setattr(gui.core, "hide", crude_hide)
    fill_hide_page(app, monkeypatch, cover)
    choose(monkeypatch, tmp_path / "crude.png")
    page.hide_button.invoke()
    finish(app)
    assert "now far outside the range of untouched photos" in status(page)
    assert str(page.status_bar.cget("style")) == "Caution.InfoBar.TFrame"
    assert (tmp_path / "crude.png").exists()  # reported, not refused


def on_screen(root, top):
    """Shows the test window with its top at ``top``, for a test of how it fits on the screen."""
    root.geometry(f"+0+{top}")
    root.deiconify()
    for _ in range(10):  # let Windows place it and Tk lay it out
        root.update()
        time.sleep(0.02)


def settle(root):
    for _ in range(10):
        root.update()
        time.sleep(0.02)


def in_view(page, widget):
    top, bottom = page.canvas.winfo_rooty(), page.canvas.winfo_rooty() + page.canvas.winfo_height()
    return top <= widget.winfo_rooty() and widget.winfo_rooty() + widget.winfo_height() <= bottom


def test_a_long_report_scrolls_instead_of_growing_past_the_screen(app, root):
    page = app.hide_page
    work_top, work_bottom = gui._work_area(root)
    try:
        on_screen(root, max(work_top, work_bottom - 800))
        assert not page.scrolls
        # Long enough to push the top field out of view with any system's fonts (Linux's are smaller).
        page.set_status("A long report. " * 120, success=True)
        settle(root)
        assert root.winfo_rooty() + root.winfo_height() <= work_bottom  # it stopped at the bottom
        assert page.scrolls and in_view(page, page.status_bar)  # and scrolled to the report

        first = page.canvas.yview()[0]
        page.field_labels[0].event_generate("<MouseWheel>", delta=120)  # up, over a card
        settle(root)
        assert page.canvas.yview()[0] < first and not page.see_status

        page.canvas.yview_moveto(1)
        settle(root)
        entry = page.cards[0].grid_slaves(row=0, column=1)[0]
        assert not in_view(page, entry)
        entry.event_generate("<<TraverseIn>>")  # as Tab does
        settle(root)
        assert in_view(page, entry)

        page.set_status("")
        settle(root)
        assert not page.scrolls  # it fits again
    finally:
        root.withdraw()


def test_starting_in_a_window_that_shows_already(root, fast_kdf, monkeypatch):
    # On Macs the window can be on the screen before it has been set up.
    errors = []
    monkeypatch.setattr(root, "report_callback_exception", lambda *error: errors.append(error[1]))
    try:
        on_screen(root, 0)
        app = gui.App(root, params=fast_kdf)
        settle(root)
        assert not errors
        assert app._room() is not None  # it knows how much room there is, once set up
    finally:
        root.withdraw()
        for child in root.winfo_children():
            child.destroy()


def test_the_layout_settles_however_text_wraps(app, root, monkeypatch):
    # Text wraps at the page's width. If the page's width followed the wrapped text back, text that
    # comes out wide on a narrow page and narrow on a wide one would never settle. On GitHub's Macs
    # the window hung in that rewrapping, before it opened.
    calls = []

    def contrary(page, card, width):
        calls.append(width)
        if len(calls) < 300:  # then give up, so that a failure ends
            for label, _ in page._wrapped.get(str(card), []):
                label.configure(wraplength=page.px(200 if width > page.px(700) else 900))

    monkeypatch.setattr(gui._Page, "_rewrap", contrary)
    try:
        app.notebook.select(app.keys_page.frame)  # it has long notes from the start
        root.minsize(app.theme.px(641), 1)  # a new width, so every card wraps its text again
        on_screen(root, 0)
        settle(root)
        assert 0 < len(calls) < 300
    finally:
        root.withdraw()


def test_a_page_grows_only_as_far_as_the_screen_has_room(app, monkeypatch):
    page = app.hide_page
    page.frame.update_idletasks()
    short = page.body.winfo_reqheight()
    monkeypatch.setattr(app, "_room", lambda: short + 10)  # 10 px above the bottom of the screen
    page.set_status("A long report. " * 60)
    page.frame.update_idletasks()
    app._fit()
    assert int(page.canvas.cget("height")) == short + 10 < page.body.winfo_reqheight()

    monkeypatch.setattr(app, "_room", lambda: short // 2)  # the window was moved down
    app._fit()
    assert int(page.canvas.cget("height")) == short + 10  # it isn't shrunk for that

    page.set_status("")
    page.frame.update_idletasks()
    app._fit()
    assert int(page.canvas.cget("height")) == short  # but fits its content again
