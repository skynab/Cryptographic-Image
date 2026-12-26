"""Open the real Cryptographic Image window and click through it: hide, read, make keys, check.

Each step is checked, and a picture of the window is saved after it. File dialogs are answered
by this script (it has no way to click in them); everything else goes through the window's own
widgets and buttons. Only this window is captured, never the rest of the screen.

    .venv\\Scripts\\python .claude\\skills\\run-gui\\drive_gui.py [--out DIR] [--fast] [--keep-open]

Prints one line per step and the folder holding the pictures; exits 1 if a step fails.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import tempfile
import time
import tkinter as tk
from ctypes import wintypes
from pathlib import Path

import numpy as np
import stego
from PIL import Image
from stego import gui
from stego.carriers import open_carrier
from stego.crypto import DEFAULT_KDF, KdfParams

TESTS = Path(stego.__file__).resolve().parents[2] / "tests"
sys.path.insert(0, str(TESTS))
from images import camera_like, natural_like  # noqa: E402  (the tests' generated photos)

PASS = "correct horse battery staple"
MESSAGE = "Meet at the café at 9.\nBring the blue notebook."


# --- Pictures of the window (Windows only: PrintWindow draws it even when it is covered) ---

class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


def _win32():
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    handle = ctypes.c_void_p
    user32.GetWindowDC.argtypes, user32.GetWindowDC.restype = [handle], handle
    user32.ReleaseDC.argtypes = [handle, handle]
    user32.GetWindowRect.argtypes = [handle, ctypes.POINTER(wintypes.RECT)]
    user32.PrintWindow.argtypes = [handle, handle, wintypes.UINT]
    gdi32.CreateCompatibleDC.argtypes, gdi32.CreateCompatibleDC.restype = [handle], handle
    gdi32.CreateCompatibleBitmap.argtypes = [handle, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = handle
    gdi32.SelectObject.argtypes, gdi32.SelectObject.restype = [handle, handle], handle
    gdi32.GetDIBits.argtypes = [handle, handle, wintypes.UINT, wintypes.UINT, ctypes.c_void_p,
                                ctypes.c_void_p, wintypes.UINT]
    gdi32.DeleteObject.argtypes = [handle]
    gdi32.DeleteDC.argtypes = [handle]
    return user32, gdi32


def capture(root: tk.Tk, path: Path) -> Path:
    for _ in range(5):  # let Tk finish drawing
        root.update()
        time.sleep(0.05)
    user32, gdi32 = _win32()
    hwnd = int(root.wm_frame(), 16)  # the outer window, with its title bar
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    width, height = rect.right - rect.left, rect.bottom - rect.top
    window_dc = user32.GetWindowDC(hwnd)
    memory_dc = gdi32.CreateCompatibleDC(window_dc)
    bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
    gdi32.SelectObject(memory_dc, bitmap)
    try:
        if not user32.PrintWindow(hwnd, memory_dc, 2):  # PW_RENDERFULLCONTENT
            raise RuntimeError("PrintWindow failed")
        header = _BitmapInfoHeader(biSize=ctypes.sizeof(_BitmapInfoHeader), biWidth=width,
                                   biHeight=-height, biPlanes=1, biBitCount=32, biCompression=0)
        pixels = ctypes.create_string_buffer(width * height * 4)
        gdi32.GetDIBits(memory_dc, bitmap, 0, height, pixels, ctypes.byref(header), 0)
        Image.frombuffer("RGB", (width, height), pixels, "raw", "BGRX", 0, 1).save(path)
    finally:
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memory_dc)
        user32.ReleaseDC(hwnd, window_dc)
    return path


# --- Driving ---

def answer_dialogs_with(path: Path) -> None:
    """The next Open or Save dialog "chooses" ``path``."""
    gui.filedialog.askopenfilename = lambda **_: str(path)
    gui.filedialog.asksaveasfilename = lambda **_: str(path)


def wait(app: gui.App, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    app.root.update()
    while app.busy:
        if time.monotonic() > deadline:
            raise TimeoutError("the window was still busy after %d s" % timeout)
        app.root.update()
        time.sleep(0.02)
    app.root.update()


def status(page) -> str:
    return page.status.cget("text")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="folder for the pictures and files (default: a new temp folder)")
    parser.add_argument("--fast", action="store_true", help="cheap Argon2 settings instead of the real ones")
    parser.add_argument("--keep-open", action="store_true", help="leave the window open at the end")
    args = parser.parse_args()
    if sys.platform != "win32":
        sys.exit("This driver captures the window with Windows' PrintWindow; run it on Windows.")
    out = args.out or Path(tempfile.mkdtemp(prefix="stego-gui-run-"))
    out.mkdir(parents=True, exist_ok=True)
    params = KdfParams(time_cost=1, memory_cost_kib=1024, parallelism=1) if args.fast else DEFAULT_KDF

    gui._sharp_on_high_dpi()  # as gui.main() does
    root = tk.Tk()
    app = gui.App(root, params=params)
    root.geometry("+80+80")
    failures: list[str] = []

    def step(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))
        if not ok:
            failures.append(name)

    started = time.monotonic()
    capture(root, out / "1-start.png")
    step("window opened", root.title() == "Cryptographic Image" and root.winfo_viewable() == 1)

    # Hide a message in a generated JPEG (camera-like, so the check below judges it as a photo).
    cover = out / "cover.jpg"
    camera_like(size=(1024, 768)).save(cover, quality=85)
    hide = app.hide_page
    answer_dialogs_with(cover)
    hide.choose_cover()
    info = hide.cover_info.cget("text")
    step("image chosen", "can safely hide up to" in info, info)
    hide.message.insert("1.0", MESSAGE)
    hide.passphrase.set(PASS)
    hide.repeat.set(PASS)
    capture(root, out / "2-hide-filled.png")
    result = out / "cover (2).jpg"
    answer_dialogs_with(result)
    hide.hide_button.invoke()
    wait(app)
    capture(root, out / "3-hidden.png")
    checked = "Checked before saving:" in status(hide)  # the detection tests ran before saving
    step("message hidden", status(hide).startswith("Hid ") and checked and result.exists(), status(hide))

    # Read it back.
    app.notebook.select(app.read_page.frame)
    read = app.read_page
    answer_dialogs_with(result)
    read.choose_image()
    read.passphrase.set(PASS)
    read.read_button.invoke()
    wait(app)
    capture(root, out / "4-read.png")
    found = read.message.get("1.0", "end-1c")
    step("message read back", found == MESSAGE, f"{found!r} / {status(read)}")

    # Make a key pair.
    app.notebook.select(app.keys_page.frame)
    keys_page = app.keys_page
    keys_page.passphrase.set(PASS)
    keys_page.repeat.set(PASS)
    key_file = out / "private.key"
    answer_dialogs_with(key_file)
    keys_page.make_button.invoke()
    wait(app)
    capture(root, out / "5-keys.png")
    public = keys_page.public.get()
    step("key pair made", public.startswith("pub1") and key_file.exists(), status(keys_page))

    # Check the result, then a picture whose lowest bits were all overwritten.
    app.notebook.select(app.check_page.frame)
    check = app.check_page
    answer_dialogs_with(result)
    check.choose_image()
    check.check_button.invoke()
    wait(app)
    capture(root, out / "6-check.png")
    shown = len(check.findings)
    expected = len(gui.detect.tests_for(open_carrier(result)))
    step("result checked", shown == expected and status(check).startswith("No test found"), f"{shown} / {status(check)}")
    crude = out / "crude.png"
    pixels = np.array(natural_like(size=(640, 480), seed=3))
    pixels = (pixels & 0xFE) | np.random.default_rng(0).integers(0, 2, pixels.shape).astype(np.uint8)
    Image.fromarray(pixels).save(crude)
    answer_dialogs_with(crude)
    check.choose_image()
    check.check_button.invoke()
    wait(app)
    capture(root, out / "7-check-crude.png")
    step("crude hiding flagged", "strong signs" in status(check), status(check))

    print(f"pictures and files: {out}")
    print(f"took {time.monotonic() - started:.1f} s")
    if args.keep_open:
        root.mainloop()
    else:
        app.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
