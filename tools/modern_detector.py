"""Test this tool against a modern detector (PLAN.md step 9f): research features and a trained
classifier (``steganalysis.py``), on a set of untouched photos and the same photos with messages.

A developer tool. Two steps:

    .venv\\Scripts\\python -I tools\\modern_detector.py build --images DIR --out DIR [--count 1000]
    .venv\\Scripts\\python -I tools\\modern_detector.py report --out DIR

``build`` takes grayscale photos (such as BOSSbase's 512 x 512 PGM files, never compressed), saves
each as a PNG and as JPEGs at the given qualities, hides messages in each with this tool and with
older or cruder methods, and saves the features of every version (SPAM for PNGs, DCTR for JPEGs).
It works on several processes and can be stopped and run again: it goes on where it stopped.

``report`` trains the ensemble classifier on half of the photos (each untouched one with its changed
version) and measures its detection error P_E on the other half, for each method and message size,
over several random halvings: 0.5 means the detector does no better than guessing.

Message sizes are given as rates: hidden bits per usable value (per pixel in a PNG, per non-zero AC
value in a JPEG, the units research uses). This tool's safe limit is 0.02; larger rates are tested
too, by raising the limit for the experiment, to see where the detector starts to see it.

Run it with ``-I``, so that nothing in the folder of downloaded photos is imported.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent / "src"))
sys.path.insert(0, str(TOOLS))
import evaluate  # noqa: E402  (the older and cruder hiding methods)
import steganalysis  # noqa: E402
from stego import core  # noqa: E402
from stego.carriers import open_carrier  # noqa: E402
from stego.crypto import packed_size  # noqa: E402

RATES = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)  # this tool's message sizes (0.02 is its safe limit)
LIMIT = 0.02


def variants(kind: str) -> list[str]:
    """The versions of each photo whose features are kept, besides the untouched one."""
    names = [f"tool {rate}" for rate in RATES] + [f"layout 1 {LIMIT}"]
    if kind == "PNG":
        return names + [f"plain +-1 {LIMIT}", f"LSB overwrite {LIMIT}", "plain +-1 0.1"]
    return names + [f"plain step 5 {LIMIT}", "plain step 5 0.1"]


def _features(carrier, quality: int | None) -> np.ndarray:
    if carrier.kind == "PNG":
        return steganalysis.spam(carrier.rgb())
    return steganalysis.dctr(carrier.luma_coefficients(), carrier.luma_steps(), quality)


def _message(cover: Path, rate: float, rng) -> bytes:
    """Random bytes that fill ``rate`` bits per usable value of the cover (after this tool's
    overhead), by raising its safe limit to ``rate`` for the experiment."""
    carrier = open_carrier(cover)
    carrier.safe_rate = rate
    return rng.bytes(core.safe_capacity(carrier))


def _one_photo(job: tuple[int, str, str, tuple[int, ...]]) -> tuple[int, dict[str, np.ndarray]]:
    """All versions of one photo, and their features, by "kind name" ("PNG tool 0.02", ...)."""
    index, image_path, covers, qualities = job
    rng = np.random.default_rng(index)
    params = evaluate.FAST_KDF  # Argon2's cost doesn't change what is hidden
    folder = Path(covers)
    with Image.open(image_path) as image:
        gray = image.convert("L")
    out: dict[str, np.ndarray] = {}
    files = [("PNG", None, folder / f"{index}.png")]
    gray.save(files[0][2])
    for quality in qualities:
        path = folder / f"{index}_q{quality}.jpg"
        gray.save(path, quality=quality)
        files.append((f"JPEG {quality}", quality, path))
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        for kind, quality, cover in files:
            out[f"{kind} cover"] = _features(open_carrier(cover), quality)
            result = scratch / f"result{cover.suffix}"
            for name in variants("PNG" if quality is None else "JPEG"):
                method, rate = name.rsplit(" ", 1)
                rate = float(rate)
                message = _message(cover, rate, rng)
                bits = 8 * packed_size(message)
                out[f"{kind} {name} rate"] = np.array([bits / open_carrier(cover).usable_count])
                if method == "tool":
                    carrier = open_carrier(cover)
                    carrier.safe_rate = rate
                    core.hide(carrier, message, evaluate.PASSPHRASE, params=params, rng=rng)
                    out[f"{kind} {name}"] = _features(carrier, quality)
                    continue
                if method == "layout 1":
                    evaluate.hide_with_layout_1(cover, result, message, rng)
                elif method == "plain +-1":
                    evaluate.png_crude(cover, result, bits, rng, overwrite=False)
                elif method == "LSB overwrite":
                    evaluate.png_crude(cover, result, bits, rng, overwrite=True)
                elif method == "plain step 5":
                    evaluate.jpeg_crude(cover, result, bits, rng)
                out[f"{kind} {name}"] = _features(open_carrier(result), quality)
    return index, out


def build(images: Path, out: Path, count: int, qualities: tuple[int, ...], workers: int) -> None:
    files = sorted(p for p in images.rglob("*") if p.suffix.lower() in (".pgm", ".png", ".tif", ".tiff", ".bmp"))
    order = np.random.default_rng(0).permutation(len(files))[:count]
    chosen = [files[i] for i in order]
    covers = out / "covers"
    covers.mkdir(parents=True, exist_ok=True)
    store = out / "features.npz"
    done: dict[str, list] = {}
    if store.exists():
        with np.load(store, allow_pickle=False) as saved:
            done = {key: list(saved[key]) for key in saved.files}
    finished = set(int(i) for i in done.get("index", []))
    jobs = [(i, str(path), str(covers), qualities) for i, path in enumerate(chosen) if i not in finished]
    (out / "photos.json").write_text(json.dumps([str(p) for p in chosen], indent=0))
    print(f"{len(chosen)} photos, {len(finished)} done before, {len(jobs)} to go", flush=True)
    started, last_save = time.perf_counter(), time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for number, (index, features) in enumerate(pool.map(_one_photo, jobs, chunksize=1), 1):
            done.setdefault("index", []).append(index)
            for key, vector in features.items():
                done.setdefault(key, []).append(vector)
            if time.perf_counter() - last_save > 60 or number == len(jobs):
                np.savez(store, **{key: np.array(values) for key, values in done.items()})
                last_save = time.perf_counter()
                rate = number / (time.perf_counter() - started)
                print(f"{len(finished) + number}/{len(chosen)} photos, {rate * 60:.1f} a minute", flush=True)


def report(out: Path, splits: int) -> None:
    with np.load(out / "features.npz", allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    rows = []
    for key in sorted(k for k in data if k.endswith(" cover")):
        kind = key.removesuffix(" cover")
        cover = data[key]
        for name in variants("PNG" if kind == "PNG" else "JPEG"):
            stego = data.get(f"{kind} {name}")
            if stego is None:
                continue
            errors = steganalysis.split_error(cover, stego, splits=splits)
            hidden = float(np.mean(data[f"{kind} {name} rate"]))
            rows.append({"kind": kind, "method": name, "rate": hidden, "pairs": len(cover), "errors": errors})
            print(
                f"{kind:9} {name:22} (actual rate {hidden:.4f}) P_E {np.mean(errors):.3f} "
                f"(+-{np.std(errors):.3f}) over {splits} halvings of {len(cover)} photos",
                flush=True,
            )
    (out / "report.json").write_text(json.dumps(rows, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--images", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--count", type=int, default=1000)
    b.add_argument("--quality", type=int, nargs="+", default=[75, 95])
    b.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--splits", type=int, default=5)
    args = parser.parse_args()
    if args.command == "build":
        build(args.images, args.out, args.count, tuple(args.quality), args.workers)
    else:
        report(args.out, args.splits)


if __name__ == "__main__":
    main()
