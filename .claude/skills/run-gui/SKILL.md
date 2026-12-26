---
name: run-gui
description: Launch and drive the Cryptographic Image window (stego-gui, a Tkinter app) on Windows, then check pictures of it. Use when asked to run, start, open, screenshot or try out the GUI, or to confirm a change to src/stego/gui.py works in the real window rather than only in tests.
---

# Run the Cryptographic Image window

The window is `src/stego/gui.py` (Tkinter): four tabs, **Hide a message**, **Read a message**,
**Keys** and **Check an image**. It runs from the project's own virtual environment, which has the package
installed in editable mode, so it always shows the code as it is in `src/` right now.

## 1. Check the environment

```powershell
.venv\Scripts\python -c "import stego; print(stego.__file__)"
```

It should print a path inside this repo's `src\stego`. If `.venv` is missing or the import
fails, set it up as the README says:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

## 2. Drive it (the normal way to check a change)

```powershell
.venv\Scripts\python .claude\skills\run-gui\drive_gui.py --out <scratchpad>\gui-run
```

Use a folder in your scratchpad for `--out` (without it, a new temp folder is made and its path
printed). The driver opens the real window (`gui.App`, built as `gui.main()` builds it), then:

| Step | What it does | Picture |
|---|---|---|
| window opened | title is "Cryptographic Image", window is shown | `1-start.png` |
| image chosen | picks a generated 1024×768 JPEG (`camera_like` in `tests/images.py`, quality 85) and checks the capacity note | |
| (filled in) | types a message and the passphrase twice | `2-hide-filled.png` |
| message hidden | presses **Hide and save as…**, waits, checks the status (including the detection tests' report from before saving) and the saved file | `3-hidden.png` |
| message read back | **Read a message** tab: same image and passphrase, compares the text | `4-read.png` |
| key pair made | **Keys** tab: makes a key pair, checks the `pub1…` key and the key file | `5-keys.png` |
| result checked | **Check an image** tab: checks the hidden result; every JPEG test must find nothing | `6-check.png` |
| crude hiding flagged | checks a PNG with every lowest bit overwritten; must find strong signs | `7-check-crude.png` |

It prints `ok`/`FAIL` per step and exits 1 if any fail. With the real Argon2 settings it takes
about 10 s; `--fast` uses cheap ones. `--keep-open` leaves the window open afterwards (run it in
the background then, and close the window or stop the process when done).

**Read the pictures** (`3-hidden.png`, `4-read.png`, `5-keys.png`, `6-check.png` at least). A step can pass
while the window looks wrong; a blank or black frame means it didn't draw.

How it works, so you can extend it for a change you're checking:

- Buttons are pressed with the widgets' own `invoke()`; fields are set through their variables
  (`hide_page.passphrase.set(...)`) or `Text.insert`. Useful handles: `app.hide_page`
  (`cover`, `message`, `passphrase`, `repeat`, `lock`, `recipient`, `sturdy`, `survives` ("sturdy" or "640"/"960"/"1280", then call `_survives_changed()`), `shrink`, `fit`,
  `hide_button`, `cover_info`, `size`), `app.read_page` (`image`, `unlock`, `key_file`,
  `passphrase`, `read_button`, `message`, `save_button`), `app.keys_page` (`passphrase`,
  `repeat`, `make_button`, `public`, `copy_button`, `show_button`), `app.check_page` (`image`,
  `check_button`, `results`: the frame holding each test's labels, `findings`), each page's
  `status` label (inside `status_bar`, hidden while empty; its style says `Info`, `Success`,
  `Caution` or `Critical`),
  each page's `cards`, and `app.notebook.select(page.frame)` to switch tabs. A page's widgets
  are on `page.body`, on a canvas (`page.canvas`) that scrolls when the page is taller than
  the screen has room for: `page.scrolls` says whether it does, `page.see(widget)` scrolls to
  a widget. A picture shows only the part in view.
- The look (colors, fonts, spacing, the pictures behind controls) is `src/stego/theme.py`;
  `app.theme` holds it. If a control draws only its corners, or the window takes seconds to
  draw, look at the picture sizes there: ttk stretches a picture by repeating its middle.
- Windows' file dialogs can't be driven, so `answer_dialogs_with(path)` makes the next Open or
  Save dialog return `path` (the same trick as `tests/test_gui.py`).
- `wait(app)` keeps the window running until background work (hiding, reading, making keys,
  checking) has finished.
- `capture(root, path)` saves a picture of this window only, with Windows' `PrintWindow`, so it
  works even when other windows cover it and never captures the rest of the screen. No desktop
  control (computer-use) access is needed.

## 3. Just open it for the person

```powershell
.venv\Scripts\python -m stego.gui
```

Run it in the background (it blocks until the window closes). `.venv\Scripts\stego-gui` does the
same without a console; there the window belongs to a `pythonw` process started by the
`stego-gui` launcher. The window can take 5 s or more to appear. To confirm it opened, and to find
its process id for closing it later:

```powershell
Get-Process | Where-Object MainWindowTitle -eq "Cryptographic Image" | Select-Object Id, ProcessName
```

Close only a window you started, by that id (`Stop-Process -Id <id>`); the launcher exits with it.

## The packaged program

`dist\stego-gui.exe` is a PyInstaller build and holds the code as it was when it was built, so
it doesn't show current changes. Rebuild it first (`.venv\Scripts\pyinstaller packaging\stego.spec`,
needs `pip install -e ".[build]"`); it takes a few seconds to start because it unpacks itself.

## Notes

- Windows only: the picture-taking uses `user32.PrintWindow`. The window itself is plain Tk.
- The window appears on screen at (80, 80) while the driver runs and closes by itself.
- The window refuses to close while work is running; the driver waits for that first.
- Everything the driver writes (the cover, `cover (2).jpg`, `private.key`, `crude.png`, pictures)
  goes into `--out`; the passphrase is a fixed test value.
- The cover is `camera_like` at quality 85 because plain `natural_like` JPEGs at high quality score
  far outside the calibration test's range with nothing hidden (they aren't photo-like enough).
