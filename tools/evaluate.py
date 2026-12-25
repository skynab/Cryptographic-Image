"""Measure how much hiding a message changes an image, and whether classic detectors notice.

A developer tool, not part of the ``stego`` command (a command that compares an original with its
result would encourage keeping both). Usage:

    .venv\\Scripts\\python tools\\evaluate.py photo.jpg [more images ...]

For each image, random messages of a few sizes (up to the safe limit) are hidden. For each size it
reports the number of changed values, image quality (PSNR, SSIM) and classic detector scores for:

- the original image (the baseline every score should be compared with);
- this tool's result;
- this tool as of step 7 (hiding layout 1: Hamming codes over busy spots), for comparison;
- cruder hiding methods of the same size, as controls. If a detector can't tell a crude control
  from the original either, its silence about this tool means little.

Detectors:
- PNG, "SPA": sample pairs analysis (Dumitrescu, Wu & Wang, 2003). Estimates the share of values
  whose lowest bit was overwritten. Catches plain LSB replacement; built to miss +-1 changes.
  It assumes natural-image statistics, so on some images it is offset even with nothing hidden:
  always compare with the original's score.
- PNG, "HCF": calibrated histogram characteristic function centre of mass (after Ker, 2005).
  +-1 changes smooth the histogram of values a little; this compares the image's histogram with
  that of a half-size copy of itself, which hardly feels the changes. Reported as the drop
  relative to the original, in percent (more negative = more smoothing).
- JPEG, "calibration": Fridrich's calibration (2002). Shifting the image by 4 pixels and
  compressing it again gives an estimate of the original's coefficient counts; comparing them with
  the image's own gives an estimate of the share of low-frequency values that were changed.
- Sturdy mode, "band alignment": a detector made for sturdy mode by someone who knows its band
  sizes (``stego.sturdy``). Sturdy mode moves values to the middles of bands, so it counts the
  non-zero values there, and reports how far above the original's count that is, in standard
  deviations (z). Comparing with the original is more than a real detector could do, so the
  numbers are an upper bound on how well this simple test works; above 3 or so it is noticeable.

These are well-known classic detectors. Modern detectors (machine-learning models trained on
thousands of images) are stronger; passing these checks is necessary, not sufficient.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import jpeglib
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stego import core, dct, legacy, matrix, sturdy  # noqa: E402
from stego.carriers import open_carrier  # noqa: E402
from stego.carriers.jpeg import _coefficient_index, _read_coefficients  # noqa: E402
from stego.crypto import KdfParams, derive_position_key, pack, packed_size  # noqa: E402
from stego.positions import KeyedShuffle, bytes_to_bits  # noqa: E402

FAST_KDF = KdfParams(time_cost=1, memory_cost_kib=1024, parallelism=1)  # cost doesn't affect results
PASSPHRASE = "evaluation passphrase"


# --- Quality ---------------------------------------------------------------------------------


def decoded(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)


def ssim(a: np.ndarray, b: np.ndarray, block: int = 8) -> float:
    """Mean structural similarity of the luminance over 8x8 blocks (1.0 = identical)."""
    weights = np.array([0.299, 0.587, 0.114])
    x, y = a.astype(np.float64) @ weights, b.astype(np.float64) @ weights
    h, w = x.shape[0] // block * block, x.shape[1] // block * block

    def blocks(z):
        return z[:h, :w].reshape(h // block, block, w // block, block).swapaxes(1, 2).reshape(-1, block * block)

    bx, by = blocks(x), blocks(y)
    mx, my = bx.mean(axis=1), by.mean(axis=1)
    vx, vy = bx.var(axis=1), by.var(axis=1)
    cov = ((bx - mx[:, None]) * (by - my[:, None])).mean(axis=1)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(np.mean((2 * mx * my + c1) * (2 * cov + c2) / ((mx**2 + my**2 + c1) * (vx + vy + c2))))


# --- PNG detectors ---------------------------------------------------------------------------


def spa(pixels: np.ndarray) -> float:
    """Estimated share of values with an overwritten lowest bit, averaged over the colors."""
    estimates = []
    for channel in np.moveaxis(pixels.reshape(*pixels.shape[:2], -1), 2, 0)[:3]:
        u, v = channel[:, :-1].astype(np.int64).ravel(), channel[:, 1:].astype(np.int64).ravel()
        even = v % 2 == 0
        x = np.count_nonzero((even & (u < v)) | (~even & (u > v)))
        y = np.count_nonzero((even & (u > v)) | (~even & (u < v)))
        z = np.count_nonzero(u == v)
        w = np.count_nonzero((u // 2 == v // 2) & (u != v))
        a, b, c = (w + z) / 2, 2 * x - u.size, y - x
        roots = np.roots([a, b, c]).real if a else np.array([-c / b])
        estimates.append(float(roots.min()))
    return float(np.mean(estimates))


def _hcf_com(values: np.ndarray) -> float:
    spectrum = np.abs(np.fft.fft(np.bincount(values.ravel(), minlength=256)))[1:129]
    return float((np.arange(1, 129) * spectrum).sum() / spectrum.sum())


def hcf(pixels: np.ndarray) -> float:
    ratios = []
    for channel in np.moveaxis(pixels.reshape(*pixels.shape[:2], -1), 2, 0)[:3]:
        h, w = channel.shape[0] // 2 * 2, channel.shape[1] // 2 * 2
        c = channel[:h, :w].astype(np.int64)
        half = (c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2]) // 4
        ratios.append(_hcf_com(channel) / _hcf_com(half))
    return float(np.mean(ratios))


# --- JPEG detector ---------------------------------------------------------------------------


def calibration(path: Path, scratch: Path) -> float:
    """Estimated share of low-frequency luminance values changed (the F5-style model used here)."""
    jpeg = _read_coefficients(Path(path).read_bytes())  # without the metadata, which can trip jpeglib up
    table = jpeg.qt[0 if jpeg.quant_tbl_no is None else jpeg.quant_tbl_no[0]]
    with Image.open(path) as image:
        luma = np.array(image.convert("YCbCr"))[..., 0] if image.mode != "L" else np.array(image)
    shifted = np.ascontiguousarray(luma[4:-4, 4:-4, None])
    jpeglib.from_spatial(shifted, in_color_space=jpeglib.Colorspace.JCS_GRAYSCALE).write_spatial(
        str(scratch), qt=table[None]
    )
    reference = jpeglib.read_dct(str(scratch)).Y
    scale = (jpeg.Y.shape[0] * jpeg.Y.shape[1]) / (reference.shape[0] * reference.shape[1])
    estimates = []
    for i, j in [(0, 1), (1, 0), (1, 1)]:
        seen = np.bincount(np.abs(jpeg.Y[..., i, j]).ravel(), minlength=4)[:4].astype(float)
        expected = np.bincount(np.abs(reference[..., i, j]).ravel(), minlength=4)[:4] * scale
        # Changing a share b of non-zero values: 1s become 2s, 2s become 1s, 3s become 2s.
        direction = np.array([expected[2] - expected[1], expected[1] + expected[3] - expected[2]])
        difference = np.array([seen[1] - expected[1], seen[2] - expected[2]])
        estimates.append(direction @ difference / (direction @ direction))
    return float(np.mean(estimates))


def band_alignment(path: Path) -> tuple[int, int]:
    """How many non-zero values at sturdy mode's spots are within 1/16 of a band of a band's middle,
    out of how many non-zero values there are."""
    picture = open_carrier(path).rgb()
    luma = dct.luma_of(picture, color=picture.ndim == 3)
    rows, columns = luma.shape[0] // 8, luma.shape[1] // 8
    aligned = nonzero = 0
    for start in range(0, rows, 64):  # in strips of blocks, to keep memory low
        strip = luma[start * 8 : min(rows, start + 64) * 8, : columns * 8].astype(np.float64) - 128
        values = dct.to_blocks(strip)[..., sturdy._ROWS, sturdy._COLUMNS] / sturdy.BANDS
        shown = np.abs(values) * sturdy.BANDS > 1
        aligned += int((shown & (np.abs(values - np.rint(values)) < 1 / 16)).sum())
        nonzero += int(shown.sum())
    return aligned, nonzero


def alignment_z(path: Path, original: tuple[int, int]) -> float:
    (before, count), (after, _) = original, band_alignment(path)
    share = before / count
    return (after - before) / np.sqrt(count * share * (1 - share))


# --- Hiding methods --------------------------------------------------------------------------


def hide_with_tool(cover: Path, out: Path, message: bytes) -> int:
    carrier = open_carrier(cover)
    result = core.hide(carrier, message, PASSPHRASE, params=FAST_KDF)
    carrier.save(out)
    return result.values_changed


def hide_sturdy(cover: Path, out: Path, message: bytes) -> int:
    carrier = open_carrier(cover)
    result = core.hide(carrier, message, PASSPHRASE, params=FAST_KDF, sturdy=True)
    carrier.save(out)
    return result.values_changed


def hide_with_layout_1(cover: Path, out: Path, message: bytes, rng) -> int:
    """This tool as of step 7: Hamming codes over the busy spots (see ``stego.legacy``).

    Only reading is kept in the tool itself; this rebuilds the writing side for comparison. Its
    results decode with ``core.reveal``, which tests/test_evaluate.py checks.
    """
    carrier = open_carrier(cover)
    packed = pack(message, PASSPHRASE, params=FAST_KDF)
    spots = carrier.legacy_spots()
    shuffle = KeyedShuffle(derive_position_key(PASSPHRASE, FAST_KDF), len(spots))
    layout, lsbs, changes = legacy.Layout(len(spots)), carrier.lsbs(), []
    for part in (packed[: legacy.PREFIX_SIZE], packed[legacy.PREFIX_SIZE :]):
        bits = bytes_to_bits(part)
        region = layout.next_region(len(bits))
        groups = spots[shuffle.take(region.start, region.stop)].reshape(-1, matrix.group_size(region.p))
        group, position = matrix.changes(lsbs[groups], bits, region.p)
        changes.append(groups[group, position])
    where = np.concatenate(changes)
    if carrier.kind == "JPEG":  # one step toward zero, except +-1, which steps away
        index = _coefficient_index(where)
        values = carrier._coefficients[index]
        step = np.where(np.abs(values) == 1, np.sign(values), -np.sign(values))
        carrier._coefficients[index] = values + step
    else:  # +-1 in a random direction, the same as now
        carrier.change(where, rng)
    carrier.save(out)
    return len(where)


def png_crude(cover: Path, out: Path, bits: int, rng, *, overwrite: bool) -> int:
    """``bits`` random bits at random color values anywhere, no matrix code, not adaptive."""
    carrier = open_carrier(cover)
    colors = carrier._colors
    values = carrier._pixels[:, :colors].astype(np.int16)
    where = rng.choice(values.size, size=min(bits, values.size), replace=False)
    pixel, channel = np.divmod(where, colors)
    old, wanted = values[pixel, channel], rng.integers(0, 2, len(where))
    if overwrite:  # plain LSB replacement
        new = (old & ~1) | wanted
    else:  # plain +-1 (this tool's step 4)
        step = np.where(old == 0, 1, np.where(old == 255, -1, rng.choice([-1, 1], len(where))))
        new = np.where((old & 1) != wanted, old + step, old)
    carrier._pixels[pixel, channel] = new.astype(np.uint8)
    carrier.save(out)
    return int(np.count_nonzero(new != old))


def jpeg_crude(cover: Path, out: Path, bits: int, rng) -> int:
    """This tool's change rule at random non-zero AC values anywhere (this tool's step 5)."""
    carrier = open_carrier(cover)
    values = carrier._coefficients
    block, k = np.nonzero(values.reshape(-1, 64)[:, 1:])
    spots = block * 64 + 1 + k
    where = rng.choice(spots, size=min(bits, len(spots)), replace=False)
    old = values[where]
    change = rng.random(len(where)) < 0.5  # about half the bits already match
    step = np.where(np.abs(old) == 1, np.sign(old), -np.sign(old))
    values[where[change]] = old[change] + step[change]
    carrier.save(out)
    return int(change.sum())


# --- Report ----------------------------------------------------------------------------------


def evaluate(cover: Path, scratch_dir: Path, rng) -> None:
    carrier = open_carrier(cover)
    capacity = core.safe_capacity(carrier)
    is_jpeg = carrier.kind == "JPEG"
    print(f"\n{cover.name}: {carrier.kind}, {carrier.usable_count:,} usable values, safe limit {capacity:,} bytes")
    if capacity == 0:
        print("  too small to hide anything")
        return

    original = decoded(cover)
    scratch = scratch_dir / "calibration.jpg"

    def scores(path: Path) -> str:
        if is_jpeg:
            return f"calibration {100 * calibration(path, scratch):+7.3f}%"
        pixels = decoded(path)
        return f"SPA {100 * spa(pixels):+7.3f}%   HCF {100 * (hcf(pixels) / baseline_hcf - 1):+7.3f}%"

    baseline_hcf = None if is_jpeg else hcf(original)
    print(f"  {'original':<34}{'':>21}  {scores(cover)}")
    sizes = sorted({min(47, capacity), capacity // 4, capacity} - {0})
    for size in sizes:
        message = rng.bytes(size)
        bits = 8 * packed_size(message)
        print(f"  {size:,}-byte message ({100 * size / capacity:.0f}% of the limit)")
        methods = [
            ("this tool", lambda out: hide_with_tool(cover, out, message)),
            ("layout 1 (step 7)", lambda out: hide_with_layout_1(cover, out, message, rng)),
        ]
        if is_jpeg:
            methods.append(("control: plain, anywhere (step 5)", lambda out: jpeg_crude(cover, out, bits, rng)))
        else:
            methods.append(("control: plain +-1 (step 4)", lambda out: png_crude(cover, out, bits, rng, overwrite=False)))
            methods.append(("control: LSB overwrite", lambda out: png_crude(cover, out, bits, rng, overwrite=True)))
        for name, method in methods:
            out = scratch_dir / f"result{cover.suffix}"
            changed = method(out)
            result = decoded(out)
            print(
                f"    {name:<32}{changed:>8,} changes  PSNR {psnr(original, result):6.1f} dB  "
                f"SSIM {ssim(original, result):.6f}  {scores(out)}"
            )
    if is_jpeg:  # a heavy control, to show the detector works at all
        out = scratch_dir / f"result{cover.suffix}"
        changed = jpeg_crude(cover, out, int(0.10 * carrier.usable_count), rng)
        print(f"  control: 5% of all values changed  {changed:>8,} changes{'':>38}{scores(out)}")

    sturdy_limit = core.safe_capacity(carrier, sturdy=True)
    if not sturdy_limit:
        print(f"  sturdy mode: can't be used. {core.sturdy_problem(carrier)}")
        return
    aligned = band_alignment(cover)
    print(f"  sturdy mode (limit {sturdy_limit:,} bytes); the original's band alignment: "
          f"{100 * aligned[0] / aligned[1]:.2f}% of non-zero values")
    for size in sorted({min(47, sturdy_limit), sturdy_limit // 4, sturdy_limit} - {0}):
        out = scratch_dir / f"result{cover.suffix}"
        changed = hide_sturdy(cover, out, rng.bytes(size))
        result = decoded(out)
        label = f"{size:,}-byte message"
        print(
            f"    {label:<32}{changed:>8,} changes  PSNR {psnr(original, result):6.1f} dB  "
            f"SSIM {ssim(original, result):.6f}  {scores(out)}  "
            f"band alignment z {alignment_z(out, aligned):+.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng()
    with tempfile.TemporaryDirectory() as scratch:
        for image in args.images:
            evaluate(image, Path(scratch), rng)


if __name__ == "__main__":
    main()
