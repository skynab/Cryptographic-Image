"""Pack the built programs in dist, with the license, into one file to download:
packed/cryptographic-image-VERSION-SYSTEM.zip (Windows) or .tar.gz (Linux and Mac, which keeps the
programs' permission to run and the links inside the Mac app).

    python packaging/pack.py windows-x64
"""

import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(system: str) -> None:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    name = f"cryptographic-image-{version}-{system}"
    if system.startswith("windows"):
        programs = ["stego-gui.exe", "stego.exe"]
    elif system.startswith("mac"):
        programs = ["Cryptographic Image.app", "stego"]
    else:
        programs = ["stego-gui", "stego"]
    files = [ROOT / "dist" / program for program in programs] + [ROOT / "LICENSE"]
    if missing := [str(file) for file in files if not file.exists()]:
        sys.exit(f"Not built: {', '.join(missing)}")
    out = ROOT / "packed"
    out.mkdir(exist_ok=True)
    if system.startswith("windows"):
        packed = out / f"{name}.zip"
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
            for file in files:
                archive.write(file, f"{name}/{file.name}")
    else:
        packed = out / f"{name}.tar.gz"
        with tarfile.open(packed, "w:gz") as archive:
            for file in files:
                archive.add(file, f"{name}/{file.name}")
    print(f"{packed} ({packed.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
