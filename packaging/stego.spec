# PyInstaller build of the two programs, each as one self-contained .exe that needs nothing else
# installed (Python included). From the repository's folder:
#
#     .venv\Scripts\python -m pip install -e ".[build]"
#     .venv\Scripts\pyinstaller packaging\stego.spec
#
# gives dist\stego-gui.exe (the window) and dist\stego.exe (the command line).

from pathlib import Path

import jpeglib

HERE = Path(SPECPATH)
SOURCE = HERE.parent / "src"

# jpeglib picks its libjpeg build at run time, by listing the files in its cjpeglib folder, which
# PyInstaller can't see. This tool only uses the default build, 6b.
JPEG_LIBRARY = Path(jpeglib.__file__).parent / "cjpeglib" / "cjpeglib_6b.pyd"
# Nothing the programs use, but large: keep them out even if something mentions them.
UNUSED = ["pytest", "_pytest", "IPython", "matplotlib", "scipy", "pandas", "setuptools", "pip"]


def program(script: str, name: str, *, console: bool, window: bool):
    analysis = Analysis(
        [str(HERE / script)],
        pathex=[str(SOURCE)],
        binaries=[(str(JPEG_LIBRARY), "jpeglib/cjpeglib")],
        excludes=UNUSED + ([] if window else ["tkinter", "_tkinter", "PIL.ImageTk"]),
    )
    return EXE(
        PYZ(analysis.pure),
        analysis.scripts,
        analysis.binaries,
        analysis.datas,
        name=name,
        console=console,
        upx=False,  # packed executables are flagged by virus scanners more often
    )


program("stego_gui.py", "stego-gui", console=False, window=True)
program("stego_cli.py", "stego", console=True, window=False)
