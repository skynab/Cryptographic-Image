"""Well-known tests for hidden data, run on one image.

Each test looks for one kind of hiding and gives a score. A score means little on its own, since
untouched photos score differently from each other too, so each test comes with the range of
scores untouched photos had (measured on real camera photos as PLAN.md step 9a describes) and gives
a verdict: within that range, unusual (outside it), or strong (far above it). Some images throw a
test off whatever they hide; then the verdict is that the test can't judge the image, and why.

None of the tests reads a message or needs a passphrase, and most are built to catch cruder hiding
than this tool's. A score in the normal range never means that nothing is hidden.

Tests work on an opened carrier (``stego.carriers``) rather than a file, so a result can be checked
in memory before it is saved.

The tests:
- PNG, sample pairs analysis (SPA; Dumitrescu, Wu & Wang, 2003): estimates the share of color
  values whose lowest bit was overwritten. Catches plain lowest-bit replacement; changes of +-1 in
  a random direction, as this tool makes, are built to escape it. Values 0, 1, 254 and 255 are left
  out: overwriting a lowest bit never moves a value into or out of that set, and large pure black
  or white areas threw the estimate off by up to 24 points in untouched photos.
- JPEG, calibration (Fridrich, 2002): the picture shifted by 4 pixels and compressed again with the
  file's own table hardly carries changes made to the stored values, so its counts of small values
  estimate the original's. Comparing them with the file's own gives an estimate of the share of
  low-frequency brightness values that were changed, under this tool's step 5 rule (values step
  toward zero, except +-1, which step to +-2). A JPEG re-saved at full size after earlier
  compression throws it off completely (untouched photos re-saved at quality 95 scored from -99%
  to +69%), so it isn't judged when ``recompression_dip`` shows the gaps re-saving leaves.
- PNG, RS analysis (Fridrich, Goljan & Du, 2001): a second estimate of the share of color values
  with an overwritten lowest bit, from how flipping lowest bits changes the smoothness of groups of
  four neighboring values. Groups with a value 0, 1, 254 or 255 are left out, as in SPA.
- PNG and JPEG, the chi-square attack (Westfeld & Pfitzmann, 1999): overwriting lowest bits evens
  out the counts of each pair of values (2k, 2k+1). The score is how alike the pairs are (0 to 1),
  at its highest over the top 1%, 2%, 5%, 10%, 20% and 50% of the image and the whole of it, which
  also catches hiding written from the top of the image. In JPEGs it counts AC values other than 0
  and 1, which JSteg-style hiding leaves alone. A part only counts if the shifted pairs
  (2k+1, 2k+2), which overwriting doesn't even out, are clearly unalike there: otherwise the values
  are spread too smoothly for the test to tell, as in the top 1% of resized photos, which scored up
  to 0.93 with nothing hidden.

- PNG and JPEG, band alignment: a test that knows this tool. Sturdy mode moves 9 coarse brightness
  values of each 8x8 block to within 1/16 of a band of a band's middle (``stego.sturdy``), so it
  counts the values within that zone of a middle, against those just outside it, which an untouched
  picture has about as many of, and gives the excess in standard deviations (z). In a JPEG it
  counts the stored values, in units of the file's own steps. It can't judge a JPEG whose steps are
  coarser than sturdy mode allows, nor one re-saved after earlier compression (tested with the next
  coarsest values, which sturdy mode never changes), nor a PNG decoded from a JPEG: their values
  sit on steps of their own.

Two scores are for comparing an image with its original only, since on a single photo they say
nothing:
- ``hcf`` (calibrated histogram characteristic function, after Ker, 2005): untouched photos score
  from about 0.75 to 2.1, and changes of +-1 move it up on some photos and down on others.
- ``ale`` (amplitude of local extrema; Zhang, Cox & Doerr, 2007): +-1 changes smooth the histogram,
  which lowers it, but untouched resized photos are already as low as counting noise allows.
"""

from __future__ import annotations

import enum
import io
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from PIL import Image

from stego import dct, sturdy
from stego.progress import Report, nothing, part

# --- Scores ----------------------------------------------------------------------------------


_MIN_PAIRS = 10_000  # fewer neighboring values than this (in any color) give too rough an estimate


def _color_channels(pixels: np.ndarray) -> list[np.ndarray]:
    """Each color channel of (height, width) or (height, width, colors) pixels, as int16."""
    grid = pixels.reshape(*pixels.shape[:2], -1)
    return [grid[..., c].astype(np.int16) for c in range(min(grid.shape[2], 3))]


def _unsaturated_pairs(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontally neighboring values (u, v), neither of them 0, 1, 254 or 255."""
    u, v = channel[:, :-1].ravel(), channel[:, 1:].ravel()
    keep = (u >= 2) & (u <= 253) & (v >= 2) & (v <= 253)
    return u[keep], v[keep]


def spa(pixels: np.ndarray) -> float:
    """Estimated share of color values with an overwritten lowest bit, averaged over the colors
    (0.1 = 10%). Can be a little below zero, or above it, with nothing hidden. NaN if too few
    neighboring values are left once pure black and white are left out."""
    estimates = []
    for channel in _color_channels(pixels):
        u, v = _unsaturated_pairs(channel)
        if u.size < _MIN_PAIRS:
            return float("nan")
        odd, up, down = (v & 1).astype(bool), v > u, v < u
        ups, downs = np.count_nonzero(up), np.count_nonzero(down)
        up_odd, down_odd = np.count_nonzero(up & odd), np.count_nonzero(down & odd)
        x = ups - up_odd + down_odd  # v even and u < v, or v odd and u > v
        y = downs - down_odd + up_odd  # v even and u > v, or v odd and u < v
        z = u.size - ups - downs  # u == v
        w = np.count_nonzero((u >> 1) == (v >> 1)) - z  # in the same pair (2k, 2k+1), but not equal
        a, b, c = (w + z) / 2, 2 * x - u.size, y - x
        roots = np.roots([a, b, c]).real if a else np.array([-c / b])
        estimates.append(float(roots.min()))
    return float(np.mean(estimates))


def _unsaturated_groups(channel: np.ndarray) -> np.ndarray:
    """Groups of four horizontally neighboring values (n, 4) int16, none of them 0, 1, 254 or 255."""
    width = channel.shape[1] // 4 * 4
    groups = channel[:, :width].reshape(-1, 4).astype(np.int16)
    return groups[((groups >= 2) & (groups <= 253)).all(axis=1)]


def _rs_balance(x0: np.ndarray, x1: np.ndarray, x2: np.ndarray, x3: np.ndarray) -> tuple[float, float]:
    """The share of groups (x0, x1, x2, x3) made rougher minus the share made smoother, when the
    middle two values have their lowest bit flipped (0 <-> 1, 2 <-> 3, ...), and when they are
    flipped the other way round (-1 <-> 0, 1 <-> 2, ...). Roughness is the sum of the differences
    between neighbors."""
    before = np.abs(x1 - x0) + np.abs(x2 - x1) + np.abs(x3 - x2)
    balances = []
    for y1, y2 in ((x1 ^ 1, x2 ^ 1), (((x1 + 1) ^ 1) - 1, ((x2 + 1) ^ 1) - 1)):
        after = np.abs(y1 - x0) + np.abs(y2 - y1) + np.abs(x3 - y2)
        balances.append((np.count_nonzero(after > before) - np.count_nonzero(after < before)) / len(x0))
    return balances[0], balances[1]


def rs(pixels: np.ndarray) -> float:
    """Estimated share of color values with an overwritten lowest bit, by RS analysis, averaged over
    the colors (0.1 = 10%). Like ``spa``, it can be a little off zero with nothing hidden; it is
    unreliable when nearly every value was overwritten (the chi-square attack catches that). NaN if
    too few groups are left once pure black and white are left out."""
    estimates = []
    for channel in _color_channels(pixels):
        groups = _unsaturated_groups(channel)
        if len(groups) < _MIN_PAIRS / 4:
            return float("nan")
        values = np.ascontiguousarray(groups.T)  # (4, n): each position of the groups together
        d0, dm0 = _rs_balance(*values)
        d1, dm1 = _rs_balance(*(values ^ 1))  # the same with every lowest bit flipped
        a, b, c = 2 * (d1 + d0), dm0 - dm1 - d1 - 3 * d0, d0 - dm0
        if a == 0 and b == 0:
            return float("nan")
        roots = np.roots([a, b, c]) if a else np.array([-c / b])
        x = roots.real[np.argmin(np.abs(roots))]
        estimates.append(float(x / (x - 0.5)))
    return float(np.mean(estimates))


_PARTS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)  # the shares of the image, from the top, tested
_PAIR_COUNT = 20  # pairs with fewer values than this in all are left out
_PART_COUNT = 10_000  # parts with fewer values than this are too rough to test
_TELLS = 0.01  # shifted pairs this unalike or more show the values can be told apart


def _alike(first: np.ndarray, second: np.ndarray) -> float | None:
    """Westfeld & Pfitzmann's chi-square test: the chance (0 to 1) of counts at least this far
    apart if each pair (first[k], second[k]) had the same expected size. None if fewer than three
    pairs have enough values."""
    keep = first + second >= _PAIR_COUNT
    df = int(np.count_nonzero(keep)) - 1
    if df < 2:
        return None
    a, b = first[keep], second[keep]
    statistic = float(((a - b) ** 2 / (a + b)).sum() / 2)  # the sum of (a - m)^2 / m, m = (a + b) / 2
    # (statistic / df) ** (1/3) is close to normal (Wilson & Hilferty, 1931).
    z = ((statistic / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return 0.5 * math.erfc(z / math.sqrt(2))


def _part_counts(rows: int, count: Callable[[int, int], np.ndarray]) -> list[np.ndarray]:
    """The counts of values in each part of the image (its top 1%, 2%, ...): ``count(start, stop)``
    counts rows start..stop. Each value's count is at an even position for its pair's first value."""
    parts, total, done = [], None, 0
    for share in _PARTS:
        stop = max(1, math.ceil(share * rows))
        if stop > done:
            new = count(done, stop).astype(np.float64)
            total = new if total is None else total + new
            done = stop
        parts.append(total)
    return parts


def _pairs_alike(parts: list[np.ndarray], skip: tuple[int, ...] = (), skip_shifted: tuple[int, ...] = ()) -> float | None:
    """The highest ``_alike`` of the pairs (2k, 2k+1) over the parts in which the shifted pairs
    (2k+1, 2k+2) can be told apart. ``skip`` and ``skip_shifted`` are pairs left out (by k). None
    if no part qualifies."""
    best = None
    for counts in parts:
        if counts.sum() < _PART_COUNT:
            continue
        pairs = counts.reshape(-1, 2).copy()
        pairs[list(skip)] = 0
        shifted = counts[1:-1].reshape(-1, 2).copy()
        shifted[list(skip_shifted)] = 0
        control, alike = _alike(shifted[:, 0], shifted[:, 1]), _alike(pairs[:, 0], pairs[:, 1])
        if control is not None and alike is not None and control < _TELLS:
            best = alike if best is None else max(best, alike)
    return best


def chi_square_pixels(pixels: np.ndarray) -> float | None:
    """The chi-square attack on color values (0 to 1; near 1 = lowest bits overwritten), or None if
    the values are spread too smoothly to tell."""
    colors = pixels.reshape(*pixels.shape[:2], -1)[..., :3]
    return _pairs_alike(
        _part_counts(len(colors), lambda start, stop: np.bincount(colors[start:stop].ravel(), minlength=256))
    )


_LARGEST = 2048  # JPEG values are counted up to this size; larger ones are rare and left out


def chi_square_coefficients(carrier) -> float | None:
    """The chi-square attack on a JPEG carrier's AC values other than 0 and 1 (0 to 1; near 1 =
    lowest bits overwritten, as JSteg does), or None if they are spread too smoothly to tell. The
    parts are the top of every channel alike, however its colors are subsampled."""
    planes = carrier.coefficient_planes()
    rows = planes[0].shape[0]

    def count(start: int, stop: int) -> np.ndarray:
        total = np.zeros(2 * _LARGEST, dtype=np.int64)
        for plane in planes:
            r = len(plane)
            part = plane[start * r // rows : stop * r // rows].reshape(-1, 64)[:, 1:].astype(np.int64)
            part = part[np.abs(part) < _LARGEST] + _LARGEST  # an even offset keeps pairs together
            total += np.bincount(part, minlength=2 * _LARGEST)
        return total

    zero = _LARGEST // 2  # the pair (0, 1), and the shifted pairs (-1, 0) and (1, 2)
    return _pairs_alike(_part_counts(rows, count), skip=(zero,), skip_shifted=(zero - 1, zero))


def ale(pixels: np.ndarray) -> float:
    """The amplitude of the local extrema of each color's histogram (values 2 to 253), relative to
    what counting noise alone would give, averaged over the colors: about 1.1 for a smooth
    histogram with only counting noise. For comparing with the original only (see the module's
    description)."""
    ratios = []
    for channel in _color_channels(pixels):
        h = np.bincount(channel.ravel(), minlength=256).astype(np.float64)
        n = np.arange(2, 254)
        amplitude = np.abs(2 * h[n] - h[n - 1] - h[n + 1])
        extremes = (h[n] - h[n - 1]) * (h[n] - h[n + 1]) > 0
        if np.count_nonzero(extremes) >= 5:
            ratios.append(float(amplitude[extremes].sum() / np.sqrt(6 * h[n][extremes]).sum()))
    return float(np.mean(ratios)) if ratios else float("nan")


_ZONE = sturdy._TOLERANCE  # sturdy mode leaves values within this share of a band of its middle
_RING = 1 / 4  # values from the zone's edge to this share of a band away are the comparison
_UNCHANGED = [(0, 4), (1, 3), (2, 2), (3, 1), (4, 0)]  # the next coarsest values: sturdy mode leaves them
_MIN_ZONE = 1_000  # fewer values near band middles than this give too rough a score


def _zone_excess(inside: float, outside: float, ratio: float) -> tuple[float, float]:
    """The excess of values in the zone over what the values just outside it predict, and its
    variance (counting noise)."""
    return inside - outside * ratio, inside + outside * ratio**2


def band_alignment_coefficients(carrier) -> float:
    """Sturdy mode's mark in a JPEG carrier's stored brightness values, as a z score (see the
    module's description). The zone around each band's middle is widened by half the file's step,
    since a stored value is the multiple of its step nearest to where sturdy mode aimed. NaN if too
    few values lie near band middles."""
    luma, steps = carrier.luma_coefficients(), carrier.luma_steps()
    excess = variance = inside_total = 0.0
    for (i, j), band in zip(sturdy.FREQUENCIES, sturdy.BANDS):
        step = steps[i, j]
        values = luma[..., i, j].ravel().astype(np.int64)
        top = int(np.abs(values).max()) + 1
        counts = np.bincount(values + top, minlength=2 * top + 1).astype(np.float64)
        sizes = np.arange(-top, top + 1) * step  # what each stored value stands for
        near, far = _ZONE * band + step / 2, _RING * band + step / 2
        for middle in np.arange(1, int(top * step / band) + 1) * band:
            for centre in (-middle, middle):
                distance = np.abs(sizes - centre)
                zone, ring = distance <= near, (distance > near) & (distance <= far)
                if zone.any() and ring.any():
                    found = counts[zone].sum()
                    add = _zone_excess(found, counts[ring].sum(), zone.sum() / ring.sum())
                    excess, variance, inside_total = excess + add[0], variance + add[1], inside_total + found
    return excess / math.sqrt(variance) if inside_total >= _MIN_ZONE else float("nan")


def _decoded_luma_values(pixels: np.ndarray, frequencies) -> np.ndarray:
    """The brightness of decoded pixels, cut into the 8x8 grid, at the given DCT frequencies:
    (blocks, frequencies), as sturdy mode measures them."""
    luma = dct.luma_of(pixels, color=pixels.ndim == 3)
    rows, columns = luma.shape[0] // 8, luma.shape[1] // 8
    size = 1 + max(max(i, j) for i, j in frequencies)
    matrix = dct.MATRIX[:size].astype(np.float32)
    parts = []
    for start in range(0, rows, _STRIP):
        stop = min(rows, start + _STRIP)
        strip = luma[start * 8 : stop * 8, : columns * 8] - 128
        tiles = strip.reshape(stop - start, 8, columns, 8).swapaxes(1, 2)
        low = matrix @ tiles @ matrix.T
        parts.append(np.stack([low[..., i, j] for i, j in frequencies], axis=-1).reshape(-1, len(frequencies)))
    return np.concatenate(parts) if parts else np.zeros((0, len(frequencies)), dtype=np.float32)


_ROUNDING = 0.5  # how far rounding the colors can move a decoded value, roughly


def band_alignment_pixels(pixels: np.ndarray) -> float:
    """Sturdy mode's mark in decoded pixels (a PNG), as a z score (see the module's description).
    The zone is widened by about what rounding the colors moves a value. NaN if too few values lie
    near band middles."""
    values = _decoded_luma_values(pixels, sturdy.FREQUENCIES)
    excess = variance = inside_total = 0.0
    for f, band in enumerate(sturdy.BANDS):
        v = values[:, f].astype(np.float64)
        numbers = np.rint(v / band)
        distance = np.abs(v - numbers * band)[numbers != 0]  # band 0 is where smooth areas sit
        near, far = _ZONE * band + _ROUNDING, _RING * band + _ROUNDING
        found = float(np.count_nonzero(distance <= near))
        around = float(np.count_nonzero((distance > near) & (distance <= far)))
        add = _zone_excess(found, around, near / (far - near))
        excess, variance, inside_total = excess + add[0], variance + add[1], inside_total + found
    return excess / math.sqrt(variance) if inside_total >= _MIN_ZONE else float("nan")


def _unchanged_dip_coefficients(carrier) -> float:
    """``recompression_dip`` of the values sturdy mode never changes: a JPEG re-saved after earlier
    compression has deep dips there too, one only sturdy mode changed hasn't."""
    luma = carrier.luma_coefficients()
    return max(
        _deepest_dip(np.bincount(np.abs(luma[..., i, j]).ravel(), minlength=12)[:12].astype(float))
        for i, j in _UNCHANGED
    )


def _unchanged_dip_pixels(pixels: np.ndarray) -> float:
    """The same for decoded pixels, rounded: a PNG decoded from a JPEG has its values on the old
    JPEG's steps, with dips between them."""
    values = np.abs(np.rint(_decoded_luma_values(pixels, _UNCHANGED))).astype(np.int64)
    return max(
        _deepest_dip(np.bincount(values[:, f], minlength=12)[:12].astype(float)) for f in range(len(_UNCHANGED))
    )


def _hcf_com(values: np.ndarray) -> float:
    spectrum = np.abs(np.fft.fft(np.bincount(values.ravel(), minlength=256)))[1:129]
    return float((np.arange(1, 129) * spectrum).sum() / spectrum.sum())


def hcf(pixels: np.ndarray) -> float:
    """The centre of mass of the colors' histogram characteristic function, divided by that of a
    half-size copy of the picture, averaged over the colors. For comparing with the original's
    only (see the module's description)."""
    ratios = []
    for channel in _color_channels(pixels):
        h, w = channel.shape[0] // 2 * 2, channel.shape[1] // 2 * 2
        c = channel[:h, :w]
        half = (c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2]) // 4
        ratios.append(_hcf_com(channel) / _hcf_com(half))
    return float(np.mean(ratios))


_CALIBRATED = [(0, 1), (1, 0), (1, 1)]  # the brightness DCT values calibration looks at
_STRIP = 64  # block rows decoded at a time, to keep memory low in large photos


def calibration(carrier) -> float:
    """Estimated share of low-frequency brightness values changed in a JPEG carrier (0.1 = 10%).

    The picture is decoded from the brightness values as they are now, rounded and kept within
    0..255 as a decoder does, and the 8x8 blocks of the picture shifted by 4 pixels down and right
    are compressed again with the file's own brightness table.
    """
    luma = carrier.luma_coefficients()
    steps = carrier.luma_steps()
    rows, columns = _shifted_blocks(carrier)
    matrix = dct.MATRIX[:2].astype(np.float32)  # only the two coarsest frequencies are needed
    reference = []
    for start in range(0, rows, _STRIP):
        stop = min(rows, start + _STRIP)
        # Shifted block rows start..stop lie within stored block rows start..stop (inclusive).
        blocks = luma[start : stop + 1].astype(np.float32) * steps.astype(np.float32)
        pixels = np.clip(np.rint(dct.to_pixels(blocks) + 128), 0, 255)
        shifted = pixels[4 : 4 + 8 * (stop - start), 4 : 4 + 8 * columns] - 128
        tiles = shifted.reshape(stop - start, 8, columns, 8).swapaxes(1, 2)
        low = matrix @ tiles @ matrix.T  # (rows, columns, 2, 2)
        reference.append(np.stack([np.rint(low[..., i, j] / steps[i, j]) for i, j in _CALIBRATED], axis=-1))
    expected_values = np.abs(np.concatenate(reference).reshape(-1, len(_CALIBRATED))).astype(np.int64)
    scale = luma.shape[0] * luma.shape[1] / max(1, rows * columns)
    estimates = []
    for n, (i, j) in enumerate(_CALIBRATED):
        seen = np.bincount(np.abs(luma[..., i, j]).ravel(), minlength=4)[:4].astype(float)
        expected = np.bincount(expected_values[:, n], minlength=4)[:4] * scale
        # Changing a share b of non-zero values: 1s become 2s, 2s become 1s, 3s become 2s.
        direction = np.array([expected[2] - expected[1], expected[1] + expected[3] - expected[2]])
        difference = np.array([seen[1] - expected[1], seen[2] - expected[2]])
        if direction @ direction > 0:
            estimates.append(float(direction @ difference / (direction @ direction)))
    return float(np.mean(estimates)) if estimates else float("nan")


def _shifted_blocks(carrier) -> tuple[int, int]:
    """Rows and columns of whole 8x8 blocks in the picture shifted by 4 pixels."""
    height, width = carrier.size
    return max(0, (height - 8) // 8), max(0, (width - 8) // 8)


# The 9 coarsest brightness DCT values after the average, which have the most values to count.
_COARSEST = [(0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1), (3, 0)]
_WALL = 200  # dips are looked for only between counts larger than this
_NOISE = 5  # a dip must be this many times larger than counting noise (its square root) to count


def _deepest_dip(counts: np.ndarray) -> float:
    """How far (0 to 1) a count falls below the lower of the highest counts on either side of it,
    as a share of that, at its deepest. A dip must be well beyond counting noise to count."""
    deepest = 0.0
    for k in range(1, len(counts) - 1):
        wall = min(counts[:k].max(), counts[k + 1 :].max())
        gap = wall - counts[k]
        if wall > _WALL and gap > _NOISE * np.sqrt(wall):
            deepest = max(deepest, gap / wall)
    return float(deepest)


def recompression_dip(carrier) -> float:
    """How deep the deepest dip is (0 to 1) in the counts of sizes 0 to 11 of a JPEG's coarsest
    brightness values. Compressed once, a JPEG's counts fall steadily with size; re-saved at full
    size after earlier compression, some sizes are much rarer than larger ones (and often empty),
    since only some can come out of two rounds of rounding with different steps."""
    luma = carrier.luma_coefficients()
    return max(
        _deepest_dip(np.bincount(np.abs(luma[..., i, j]).ravel(), minlength=12)[:12].astype(float))
        for i, j in _COARSEST
    )


def histogram_gaps(pixels: np.ndarray) -> float:
    """The share of color values (2 to 253) much rarer than values on both sides of them, in the
    color with the most: gaps that stretching the contrast or other editing leaves ("combing"). The
    middle 99% of an untouched photo's values has none."""
    shares = []
    for channel in _color_channels(pixels):
        counts = np.bincount(channel.ravel(), minlength=256).astype(float)
        inside = counts[2:254]
        if inside.sum() == 0:
            continue
        cumulative = np.cumsum(inside) / inside.sum()
        low, high = np.searchsorted(cumulative, [0.005, 0.995])
        between = inside[low : high + 1]
        if len(between) < 3:
            continue
        sides = np.minimum(between[:-2], between[2:])
        gaps = (between[1:-1] < 0.2 * sides) & (sides > _WALL / 10)
        shares.append(float(gaps.mean()))
    return max(shares, default=0.0)


# --- Tests and verdicts ----------------------------------------------------------------------


class Verdict(enum.Enum):
    NORMAL = "normal"  # within the range of untouched photos
    UNUSUAL = "unusual"  # outside it
    STRONG = "strong"  # far above it: the kind of hiding the test looks for is likely
    CANT_JUDGE = "can't judge"  # the image is of a kind that throws the test off


@dataclass(frozen=True)
class Test:
    name: str
    looks_for: str  # the kind of hiding it is built to catch
    kind: str  # the carrier kind it applies to ("PNG" or "JPEG")
    measure: Callable[[object], float]
    # The range of scores of untouched photos, rounded outward. No lower end if a low score is
    # no sign of what the test looks for.
    untouched: tuple[float | None, float]
    strong: float  # scores at or above this are far above that range
    strong_means: str  # what a score that high suggests
    # Why the test can't judge an image, if it can't tell beforehand.
    unsuitable: Callable[[object], str | None] = lambda carrier: None
    no_score: str = "This test can't judge this image."  # why, when ``measure`` gives no score
    # How the score is shown: "percent" (a share), "number" (from 0 to 1) or "z" (standard deviations).
    unit: str = "percent"
    cost: float = 1.0  # about how long it takes, relative to the others (for the progress bar)
    notable: float = 0.02  # a change of the score this large or larger is worth reporting
    # How many times wider the range is for this image (and how much further off "strong" starts):
    # more than 1 for small images, if the test is rougher on them.
    widened: Callable[[object], float] = lambda carrier: 1.0

    def range(self, scale: float = 1.0) -> tuple[float | None, float]:
        """The range of scores of untouched photos, ``scale`` times as wide (``widened``)."""
        low, high = self.untouched
        return None if low is None else scale * low, scale * high

    def verdict(self, score: float, scale: float = 1.0) -> Verdict:
        if score >= scale * self.strong:
            return Verdict.STRONG
        low, high = self.range(scale)
        return Verdict.NORMAL if (low is None or low <= score) and score <= high else Verdict.UNUSUAL


@dataclass(frozen=True)
class Finding:
    test: Test
    score: float | None  # None if the test can't judge the image
    reason: str | None = None  # why it can't
    scale: float = 1.0  # how many times wider the test's range is for this image

    @property
    def verdict(self) -> Verdict:
        return Verdict.CANT_JUDGE if self.score is None else self.test.verdict(self.score, self.scale)


_RESAVED_DIP = 0.25  # dips this deep or deeper mean a JPEG was re-saved (``recompression_dip``)
_COMBED_SHARE = 0.02  # this share of gaps or more means the colors were stretched (``histogram_gaps``)

# Why a test can't judge an image: in full, and briefly (``BRIEF``, for the report after hiding).
FEW = "The image is too small, or too much of it is pure black or white, to estimate this."
SMALL = "The image is too small to estimate this."
COMBED = (
    "Some color values are missing from this image while their neighbors are common, as after "
    "stretching its contrast, which throws this test off."
)
RESAVED = (
    "This JPEG looks re-saved after earlier compression (some sizes of its values are much rarer "
    "than their neighbors), which throws this test off."
)
SMOOTH = "The values are spread too smoothly for this test to tell pairs of them apart."
COARSE = (
    "This JPEG's own steps are too coarse for this test (and for sturdy mode, which can't be used "
    "on it as it is)."
)
DECODED = (
    "This PNG looks like a decoded JPEG (its values sit on the old JPEG's steps), which throws this "
    "test off."
)
NEAR_MIDDLES = "Too few values lie near the middles of sturdy mode's bands to tell."
BRIEF = {
    FEW: "too little of it is left once pure black and white are left out",
    SMALL: "it is too small",
    COMBED: "some of its color values are missing, as after stretching its contrast",
    RESAVED: "it looks re-saved after earlier compression",
    SMOOTH: "its values are spread too smoothly",
    COARSE: "its own steps are too coarse",
    DECODED: "it looks like a decoded JPEG",
    NEAR_MIDDLES: "too few values lie near band middles",
}


def _combed(carrier) -> str | None:
    return COMBED if histogram_gaps(carrier.rgb()) >= _COMBED_SHARE else None


# Calibration compares counts, so the fewer blocks there are, the further it strays with nothing
# hidden: 99% of untouched small copies and crops of photos scored within this divided by the square
# root of the number of blocks, whatever their size (PLAN.md, "Calibration on small pictures").
_CALIBRATION_SPREAD = 7.5
_CALIBRATION_RANGE = 0.04  # and large photos within this
_CALIBRATION_MIN_BLOCKS = 2_500  # about 400 x 400 pixels; with fewer the range would pass 15%


def _calibration_widened(carrier) -> float:
    rows, columns = _shifted_blocks(carrier)
    spread = math.ceil(100 * _CALIBRATION_SPREAD / math.sqrt(max(1, rows * columns))) / 100
    return max(1.0, spread / _CALIBRATION_RANGE)


def _calibration_unsuitable(carrier) -> str | None:
    rows, columns = _shifted_blocks(carrier)
    if rows * columns < _CALIBRATION_MIN_BLOCKS:
        return SMALL
    if recompression_dip(carrier) >= _RESAVED_DIP:
        return RESAVED
    return None


SAMPLE_PAIRS = Test(
    name="Sample pairs analysis",
    looks_for="lowest bits of color values overwritten",
    kind="PNG",
    measure=lambda carrier: spa(carrier.rgb()),
    # Measured -0.6 to +9.6: 25 of 30 within -0.6 to +2.8, and five, all resized copies of three
    # photos, from +5.2 to +9.6. A score below zero is no sign of overwritten bits (strongly
    # stretched contrast gave -5.6).
    untouched=(None, 0.10),
    strong=0.20,  # overwriting 20% of values gave +19.6 to +24.5
    strong_means="Looks like the lowest bits of many color values were overwritten.",
    unsuitable=_combed,
    no_score=FEW,
    cost=3.0,
)

CALIBRATION = Test(
    name="Calibration",
    looks_for="stored JPEG values changed by one",
    kind="JPEG",
    measure=calibration,
    # Measured -3.3 to +3.3, on photos not re-saved at full size. Wider for small pictures.
    untouched=(-_CALIBRATION_RANGE, _CALIBRATION_RANGE),
    widened=_calibration_widened,
    strong=0.08,  # changing 10% of the values gave +8.2 to +11.7
    strong_means="Looks like many of the stored values were changed.",
    unsuitable=_calibration_unsuitable,
    cost=1.5,
    # This tool moved it by at most 0.35 points at the limit in real photos, but by up to 1.6 in a
    # 640 x 480 picture, where it is rougher; sturdy mode at its limit, by 4.5 to 20.
    notable=0.03,
)

RS_ANALYSIS = Test(
    name="RS analysis",
    looks_for="lowest bits of color values overwritten",
    kind="PNG",
    measure=lambda carrier: rs(carrier.rgb()),
    untouched=(None, 0.10),  # measured -2.8 to +8.4, as for SPA highest in resized copies
    strong=0.20,  # overwriting 20% of values gave +20.2 to +23.2
    strong_means="Looks like the lowest bits of many color values were overwritten.",
    unsuitable=_combed,
    no_score=FEW,
    cost=4.0,
)

CHI_SQUARE_PIXELS = Test(
    name="Chi-square attack",
    looks_for="lowest bits of color values overwritten, all of them or from the top of the image",
    kind="PNG",
    measure=lambda carrier: chi_square_pixels(carrier.rgb()),
    untouched=(None, 0.2),  # measured 0 to 0.09
    strong=0.9,  # overwriting every value, or 2% or more of them from the top, gave 1.0
    strong_means="Pairs of color values are as even as overwriting their lowest bits makes them.",
    no_score=SMOOTH,
    unit="number",
    notable=0.1,
    cost=0.3,
)

CHI_SQUARE_COEFFICIENTS = Test(
    name="Chi-square attack",
    looks_for="lowest bits of stored JPEG values overwritten, as JSteg does, all of them or from the top",
    kind="JPEG",
    measure=chi_square_coefficients,
    untouched=(None, 0.01),  # measured 0.000 in every photo, re-saved ones too
    strong=0.5,  # overwriting every value gave 1.0, from the top 5% of the image 0.57 to 1.0
    strong_means="Pairs of stored values are as even as overwriting their lowest bits makes them.",
    no_score=SMOOTH,
    unit="number",
    notable=0.1,
    cost=1.5,
)

def _band_unsuitable_pixels(carrier) -> str | None:
    return DECODED if _unchanged_dip_pixels(carrier.rgb()) >= _RESAVED_DIP else None


def _band_unsuitable_coefficients(carrier) -> str | None:
    steps = carrier.luma_steps()
    if np.any(steps[sturdy._ROWS, sturdy._COLUMNS] > sturdy._COARSEST_STEP * sturdy.BANDS):
        return COARSE
    return RESAVED if _unchanged_dip_coefficients(carrier) >= _RESAVED_DIP else None


_STURDY = "this tool's sturdy mode: brightness values moved next to the middles of its bands"
_ALIGNED = "Many brightness values sit next to the middles of sturdy mode's bands, as it leaves them."

BAND_ALIGNMENT_PIXELS = Test(
    name="Band alignment",
    looks_for=_STURDY,
    kind="PNG",
    measure=lambda carrier: band_alignment_pixels(carrier.rgb()),
    untouched=(None, 3.0),  # measured -11.6 to +1.7 on photos not decoded from a JPEG
    strong=6.0,  # sturdy mode with 200 bytes gave +9.5 to +21, at its limit +62 to +109
    strong_means=_ALIGNED,
    unsuitable=_band_unsuitable_pixels,
    no_score=NEAR_MIDDLES,
    unit="z",
    notable=3.0,
    cost=2.0,
)

BAND_ALIGNMENT_COEFFICIENTS = Test(
    name="Band alignment",
    looks_for=_STURDY,
    kind="JPEG",
    measure=band_alignment_coefficients,
    untouched=(None, 3.0),  # measured -40 to +1.5 on the photos it can judge
    strong=6.0,  # sturdy mode with 200 bytes in a shrunk photo gave +7.1 to +19, at its limit +58 to +248
    strong_means=_ALIGNED,
    unsuitable=_band_unsuitable_coefficients,
    no_score=NEAR_MIDDLES,
    unit="z",
    notable=3.0,
    cost=0.2,
)

TESTS = (
    SAMPLE_PAIRS,
    RS_ANALYSIS,
    CHI_SQUARE_PIXELS,
    BAND_ALIGNMENT_PIXELS,
    CALIBRATION,
    CHI_SQUARE_COEFFICIENTS,
    BAND_ALIGNMENT_COEFFICIENTS,
)


class _Decoded:
    """A carrier whose picture is decoded once, for all the tests (``rgb`` copies it each time)."""

    def __init__(self, carrier):
        self._carrier, self._rgb = carrier, None

    def __getattr__(self, name):
        return getattr(self._carrier, name)

    def rgb(self) -> np.ndarray:
        if self._rgb is None:
            self._rgb = self._carrier.rgb()
        return self._rgb


def tests_for(carrier) -> list[Test]:
    """The tests that apply to the carrier's format."""
    return [test for test in TESTS if test.kind == carrier.kind]


def check(carrier, progress: Report = nothing) -> list[Finding]:
    """Every test that applies to the carrier, with its score or why it can't judge the image.
    ``progress`` hears how far along it is (0 to 1), after each test."""
    tests = tests_for(carrier)
    total, done = sum(test.cost for test in tests), 0.0
    carrier = _Decoded(carrier)
    findings = []
    for test in tests:
        if findings:
            progress(done / total)
        done += test.cost
        reason = test.unsuitable(carrier)
        if reason:
            findings.append(Finding(test, None, reason))
            continue
        score = test.measure(carrier)
        if score is None or math.isnan(score):
            findings.append(Finding(test, None, test.no_score))
        else:
            findings.append(Finding(test, score, scale=test.widened(carrier)))
    progress(1.0)
    return findings


# --- Checking a result against its original ---------------------------------------------------


@dataclass(frozen=True)
class Change:
    """How one test's finding changed from the original to the result."""

    before: Finding
    after: Finding

    @property
    def test(self) -> Test:
        return self.before.test

    @property
    def shift(self) -> float | None:
        if self.before.score is None or self.after.score is None:
            return None
        return self.after.score - self.before.score

    @property
    def notable(self) -> bool:
        """Whether the verdict changed, or the score by ``test.notable`` or more."""
        shift = self.shift
        return self.before.verdict is not self.after.verdict or (shift is not None and abs(shift) >= self.test.notable)


def compare(before: list[Finding], after: list[Finding]) -> list[Change]:
    """Each test's finding for the original and for the result, side by side."""
    return [Change(old, new) for old, new in zip(before, after, strict=True)]


class _Copy:
    """What the tests read of a carrier, copied, so they can run on it while the carrier changes."""

    def __init__(self, carrier):
        self.kind, self.size = carrier.kind, carrier.size
        if carrier.kind == "JPEG":
            self._planes = [plane.copy() for plane in carrier.coefficient_planes()]
            self._steps = carrier.luma_steps()
        else:
            self._rgb = carrier.rgb()

    def rgb(self) -> np.ndarray:
        return self._rgb

    def coefficient_planes(self) -> list[np.ndarray]:
        return self._planes

    def luma_coefficients(self) -> np.ndarray:
        return self._planes[0]

    def luma_steps(self) -> np.ndarray:
        return self._steps


_HIDING = 0.9  # the share of the progress bar for hiding; the rest is checking the result
Hidden = TypeVar("Hidden")


def checked(carrier, hide: Callable[[Report], Hidden], progress: Report = nothing) -> tuple[Hidden, list[Change]]:
    """Runs ``hide(report)``, which changes the carrier, and the tests on the carrier before and
    after: before on a copy, alongside the hiding, so that only the check of the result adds to the
    time. Returns what ``hide`` returned and how each test's finding changed. Nothing is saved."""
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        before = pool.submit(check, _Copy(carrier))
        hidden = hide(part(progress, 0.0, _HIDING))
        after = check(carrier, part(progress, _HIDING, 1.0))
        return hidden, compare(before.result(), after)
    finally:
        pool.shutdown(wait=False)


# --- Notes on the file --------------------------------------------------------------------------

# The example tables of the JPEG standard (ITU T.81, Annex K), which libjpeg scales for its quality
# setting; most programs, and some cameras, use them.
_STANDARD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]).reshape(8, 8)
_STANDARD_CHROMA = np.array([
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, *[99] * 32,
]).reshape(8, 8)
_PILLOW_SAMPLE = 1_500_000  # bytes of picture compressed again to compare with a PNG's own


def _libjpeg_table(table: np.ndarray, quality: int) -> np.ndarray:
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    return np.clip((table * scale + 50) // 100, 1, 255)


def standard_quality(tables: list[np.ndarray]) -> int | None:
    """The libjpeg quality whose standard tables these are (brightness first), if they are."""
    for quality in range(1, 101):
        if np.array_equal(tables[0], _libjpeg_table(_STANDARD_LUMA, quality)) and all(
            np.array_equal(table, _libjpeg_table(_STANDARD_CHROMA, quality)) for table in tables[1:]
        ):
            return quality
    return None


def _idat_stream(data: bytes) -> bytes:
    from stego.carriers.png import _chunks

    return b"".join(chunk[8:-4] for kind, chunk in _chunks(data) if kind == b"IDAT")


def compressed_as_pillow_does(data: bytes) -> bool:
    """Whether a PNG's picture data is compressed exactly as Pillow compresses it, as this tool's
    PNG results are. Only the top of the picture is compressed again (``_PILLOW_SAMPLE`` bytes of
    it), and the first quarter of that compared: deflate's blocks before the last depend only on
    what came before them."""
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        rows = min(image.height, max(1, _PILLOW_SAMPLE // max(1, image.width * len(image.getbands()))))
        top = image if rows == image.height else image.crop((0, 0, image.width, rows))
        again = io.BytesIO()
        top.save(again, format="PNG")
    mine, theirs = _idat_stream(again.getvalue()), _idat_stream(data)
    if rows == image.height:
        return mine == theirs
    length = len(mine) // 4
    return length > 0 and mine[:length] == theirs[:length]


def _text(value) -> str:
    return str(value).strip("\x00 ").strip()


def file_notes(carrier) -> list[str]:
    """Facts about how the file was made, of the kind forensic software reports. They aren't
    verdicts: ordinary photos have most of them too."""
    data = carrier.data
    notes = []
    with Image.open(io.BytesIO(data)) as image:
        exif, info = image.getexif(), dict(image.info)
    if carrier.kind == "PNG":
        if compressed_as_pillow_does(data):
            notes.append(
                "Its picture data is compressed exactly as Pillow (a Python library many programs "
                "use) compresses it, as this tool's PNG results are."
            )
        if software := _text(info.get("Software", "")):
            notes.append(f"Its metadata gives the software that made it as \u201c{software}\u201d.")
        return notes

    from stego.carriers.jpeg import _main_image_end, _mpf_header

    jpeg = carrier._jpeg
    quality = standard_quality([jpeg.qt[number] for number in jpeg.quant_tbl_no])
    if quality:
        notes.append(f"Its compression tables are libjpeg's standard ones at quality {quality}, as most programs and some cameras use.")
    else:
        notes.append("Its compression tables aren't libjpeg's standard ones; many cameras use their own.")
    make, model = _text(exif.get(271, "")), _text(exif.get(272, ""))
    camera = model if make and model.lower().startswith(make.lower().split()[0]) else f"{make} {model}".strip()
    notes.append(f"Its metadata names a camera: {camera}." if camera else "Its metadata names no camera.")
    if software := _text(exif.get(305, "")):
        notes.append(f"Its metadata gives the software that last saved it as \u201c{software}\u201d.")
    extra = len(data) - _main_image_end(data)
    if extra and _mpf_header(data) is not None:
        notes.append(f"{extra:,} bytes of further images follow the main one, listed in its index, as cameras' previews are.")
    elif extra:
        notes.append(f"{extra:,} bytes follow the end of the picture, where some hiding tools put their data.")
    return notes
