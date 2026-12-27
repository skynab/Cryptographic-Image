"""Try the built programs in dist: the command line hides messages, which this code then reads, and
the window opens. Exits with an error if anything fails, so a broken build isn't handed out.

    python packaging/try_programs.py        (after building; see stego.spec)

It runs the programs as someone without Python would, so it catches files missing from the build.
On Linux it needs a display (xvfb-run gives one) and xwininfo (x11-utils).
"""

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from images import camera_like  # noqa: E402  (the tests' generated photos)
from stego import core, keys  # noqa: E402
from stego.carriers import open_carrier  # noqa: E402

DIST = ROOT / "dist"
WINDOWS, MAC = sys.platform == "win32", sys.platform == "darwin"
COMMAND = DIST / ("stego.exe" if WINDOWS else "stego")
APP = DIST / "Cryptographic Image.app" / "Contents" / "MacOS" / "stego-gui"
WINDOW = APP if MAC else DIST / ("stego-gui.exe" if WINDOWS else "stego-gui")
TITLE = "Cryptographic Image"
KEY, KEY_PASSPHRASE = ROOT / "tests" / "data" / "sample.key", "sample passphrase"  # a test key
MESSAGE = "Hidden by the built program: café"


def run(*args) -> str:
    done = subprocess.run([COMMAND, *map(str, args)], capture_output=True, encoding="utf-8", timeout=300)
    if done.returncode:
        sys.exit(f"stego {args[0]} failed ({done.returncode}):\n{done.stdout}{done.stderr}")
    return done.stdout


def try_command_line(folder: Path) -> None:
    text = folder / "message.txt"
    text.write_text(MESSAGE, encoding="utf-8")
    private_key = keys.load(KEY, KEY_PASSPHRASE)
    for name, options in (("a.jpg", []), ("b.png", []), ("c.jpg", ["--survives-shrinking", 640])):
        cover, result = folder / name, folder / f"out-{name}"
        camera_like(size=(1024, 768)).save(cover, **({"quality": 90} if name.endswith("jpg") else {}))
        assert "can safely hide" in run("capacity", cover)
        run("embed", cover, "-o", result, "-f", text, "--to", keys.public_of(KEY), *options)
        assert core.reveal_with(open_carrier(result), private_key).decode("utf-8") == MESSAGE
        assert "untouched photos" in run("check", result)
        print(f"ok  {COMMAND.name}: hid a message in {name} {' '.join(map(str, options))}".rstrip())


def window_is_open() -> bool:
    """Whether the program's window is there. (A program that fails to start may show an error
    message instead, and keep running.)"""
    if WINDOWS:
        import ctypes

        return bool(ctypes.windll.user32.FindWindowW(None, TITLE))
    if MAC:
        return True  # looking needs a permission; a failed start ends the program instead
    listed = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True, check=True)
    return f'"{TITLE}"' in listed.stdout


def try_window() -> None:
    if WINDOWS and window_is_open():
        sys.exit("Close the Cryptographic Image window first: this looks for a new one.")
    program = subprocess.Popen([WINDOW], start_new_session=not WINDOWS)
    try:
        deadline = time.monotonic() + 90  # the first start is slow
        if MAC:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and program.poll() is None:
                time.sleep(0.5)
        else:
            while time.monotonic() < deadline and program.poll() is None and not window_is_open():
                time.sleep(0.5)
        if program.poll() is not None:
            sys.exit(f"{WINDOW.name} ended by itself ({program.returncode}).")
        if not window_is_open():
            sys.exit(f"{WINDOW.name} never showed its window.")
    finally:  # end the program and the copy of itself that a one-file program starts
        if WINDOWS:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(program.pid)], capture_output=True)
        elif program.poll() is None:
            os.killpg(program.pid, signal.SIGTERM)
        program.wait(30)
    print(f"ok  {WINDOW.name}: " + ("started and kept running" if MAC else "opened its window"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        try_command_line(Path(folder))
    try_window()
