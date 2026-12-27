# PyInstaller build of the two programs, self-contained: they need nothing else installed (Python
# included). It builds for the system it runs on. From the repository's folder, on Windows:
#
#     .venv\Scripts\python -m pip install -e ".[build]"
#     .venv\Scripts\pyinstaller packaging\stego.spec
#
# gives, in dist:
# - Windows: stego-gui.exe (the window) and stego.exe (the command line), a file each;
# - Linux: stego-gui and stego, a file each;
# - Mac: "Cryptographic Image.app" (the window) and stego, a file.
#
# .github/workflows/build.yml does this on GitHub for all three.

import sys
import tomllib
from pathlib import Path

import jpeglib

WINDOWS, MAC = sys.platform == "win32", sys.platform == "darwin"
if WINDOWS:
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo,
        StringFileInfo,
        StringStruct,
        StringTable,
        VarFileInfo,
        VarStruct,
        VSVersionInfo,
    )

HERE = Path(SPECPATH)
SOURCE = HERE.parent / "src"
VERSION = tomllib.loads((HERE.parent / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
ICON = HERE / "stego.ico"  # drawn by tools/make_icon.py, like the window's src/stego/icon.png

# jpeglib picks its libjpeg build at run time, by listing the files in its cjpeglib folder, which
# PyInstaller can't see. This tool only uses the default build, 6b.
JPEG_LIBRARY = Path(jpeglib.__file__).parent / "cjpeglib" / (
    "cjpeglib_6b.pyd" if WINDOWS else "cjpeglib_6b.abi3.so"
)
# Nothing the programs use, but large: keep them out even if something mentions them.
UNUSED = ["pytest", "_pytest", "IPython", "matplotlib", "scipy", "pandas", "setuptools", "pip"]


def version_info(name: str, description: str):
    """What Windows shows in the file's properties (Details tab)."""
    numbers = tuple(int(part) for part in VERSION.split(".")) + (0,) * (4 - len(VERSION.split(".")))
    strings = {
        "FileDescription": description,
        "FileVersion": VERSION,
        "InternalName": name,
        "OriginalFilename": f"{name}.exe",
        "ProductName": "Cryptographic Image",
        "ProductVersion": VERSION,
    }
    return VSVersionInfo(
        ffi=FixedFileInfo(filevers=numbers, prodvers=numbers),
        kids=[
            StringFileInfo([StringTable("040904B0", [StringStruct(k, v) for k, v in strings.items()])]),
            VarFileInfo([VarStruct("Translation", [0x0409, 1200])]),  # US English, Unicode
        ],
    )


def program(script: str, name: str, description: str, *, console: bool, window: bool):
    analysis = Analysis(
        [str(HERE / script)],
        pathex=[str(SOURCE)],
        binaries=[(str(JPEG_LIBRARY), "jpeglib/cjpeglib")],
        datas=[(str(SOURCE / "stego" / "icon.png"), "stego")] if window else [],
        excludes=UNUSED + ([] if window else ["tkinter", "_tkinter", "PIL.ImageTk"]),
    )
    # A Mac app is a folder already, so its files go in it as they are; the others are one file.
    app = MAC and window
    files = [analysis.binaries, analysis.datas]
    exe = EXE(
        PYZ(analysis.pure),
        analysis.scripts,
        *([] if app else files),
        exclude_binaries=app,
        name=name,
        console=console,
        icon=str(ICON) if WINDOWS else None,
        version=version_info(name, description) if WINDOWS else None,
        upx=False,  # packed executables are flagged by virus scanners more often
    )
    if app:
        BUNDLE(
            COLLECT(exe, *files, name=name, upx=False),
            name=f"{description}.app",
            icon=str(SOURCE / "stego" / "icon.png"),  # PyInstaller converts it, with Pillow
            bundle_identifier="io.github.skynab.cryptographic-image",
            version=VERSION,
        )


program("stego_gui.py", "stego-gui", "Cryptographic Image", console=False, window=True)
program("stego_cli.py", "stego", "Cryptographic Image (command line)", console=True, window=False)
