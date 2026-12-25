# PyInstaller build of the two programs, each as one self-contained .exe that needs nothing else
# installed (Python included). From the repository's folder:
#
#     .venv\Scripts\python -m pip install -e ".[build]"
#     .venv\Scripts\pyinstaller packaging\stego.spec
#
# gives dist\stego-gui.exe (the window) and dist\stego.exe (the command line).

import tomllib
from pathlib import Path

import jpeglib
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
JPEG_LIBRARY = Path(jpeglib.__file__).parent / "cjpeglib" / "cjpeglib_6b.pyd"
# Nothing the programs use, but large: keep them out even if something mentions them.
UNUSED = ["pytest", "_pytest", "IPython", "matplotlib", "scipy", "pandas", "setuptools", "pip"]


def version_info(name: str, description: str) -> VSVersionInfo:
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
    return EXE(
        PYZ(analysis.pure),
        analysis.scripts,
        analysis.binaries,
        analysis.datas,
        name=name,
        console=console,
        icon=str(ICON),
        version=version_info(name, description),
        upx=False,  # packed executables are flagged by virus scanners more often
    )


program("stego_gui.py", "stego-gui", "Cryptographic Image", console=False, window=True)
program("stego_cli.py", "stego", "Cryptographic Image (command line)", console=True, window=False)
