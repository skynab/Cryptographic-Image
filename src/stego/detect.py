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

``hcf`` (calibrated histogram characteristic function, after Ker, 2005) is here for comparing an
image with its original only. On a single photo it says nothing: untouched photos score from
about 0.75 to 2.1, and changes of +-1 move it up on some photos and down on others.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from stego import dct

# --- Scores ----------------------------------------------------------------------------------


def _color_channels(pixels: np.ndarray) -> list[np.ndarray]:
    """Each color channel of (height, width) or (height, width, colors) pixels, as int64."""
    grid = pixels.reshape(*pixels.shape[:2], -1)
    return [grid[..., c].astype(np.int64) for c in range(min(grid.shape[2], 3))]


def _unsaturated_pairs(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontally neighboring values (u, v), neither of them 0, 1, 254 or 255."""
    u, v = channel[:, :-1].ravel(), channel[:, 1:].ravel()
    keep = (u >= 2) & (u <= 253) & (v >= 2) & (v <= 253)
    return u[keep], v[keep]


def spa(pixels: np.ndarray) -> float:
    """Estimated share of color values with an overwritten lowest bit, averaged over the colors
    (0.1 = 10%). Can be a little below zero, or above it, with nothing hidden."""
    estimates = []
    for channel in _color_channels(pixels):
        u, v = _unsaturated_pairs(channel)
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
    unsuitable: Callable[[object], str | None]  # why the test can't judge an image, if it can't

    def verdict(self, score: float) -> Verdict:
        if score >= self.strong:
            return Verdict.STRONG
        low, high = self.untouched
        return Verdict.NORMAL if (low is None or low <= score) and score <= high else Verdict.UNUSUAL


@dataclass(frozen=True)
class Finding:
    test: Test
    score: float | None  # None if the test can't judge the image
    reason: str | None = None  # why it can't

    @property
    def verdict(self) -> Verdict:
        return Verdict.CANT_JUDGE if self.score is None else self.test.verdict(self.score)


_MIN_PAIRS = 10_000  # fewer neighboring values than this give too rough an estimate
_MIN_BLOCKS = 1_000  # likewise, for blocks of a JPEG (about 256 x 256 pixels)
_RESAVED_DIP = 0.25  # dips this deep or deeper mean a JPEG was re-saved (``recompression_dip``)
_COMBED = 0.02  # this share of gaps or more means the colors were stretched (``histogram_gaps``)


def _spa_unsuitable(carrier) -> str | None:
    pixels = carrier.rgb()
    if min(len(_unsaturated_pairs(c)[0]) for c in _color_channels(pixels)) < _MIN_PAIRS:
        return "The image is too small, or too much of it is pure black or white, to estimate this."
    if histogram_gaps(pixels) >= _COMBED:
        return (
            "Some color values are missing from this image while their neighbors are common, as "
            "after stretching its contrast, which throws this test off."
        )
    return None


def _calibration_unsuitable(carrier) -> str | None:
    rows, columns = _shifted_blocks(carrier)
    if rows * columns < _MIN_BLOCKS:
        return "The image is too small to estimate this."
    if recompression_dip(carrier) >= _RESAVED_DIP:
        return (
            "This JPEG looks re-saved after earlier compression (some sizes of its values are much "
            "rarer than their neighbors), which throws this test off."
        )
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
    unsuitable=_spa_unsuitable,
)

CALIBRATION = Test(
    name="Calibration",
    looks_for="stored JPEG values changed by one",
    kind="JPEG",
    measure=calibration,
    untouched=(-0.04, 0.04),  # measured -3.3 to +3.3, on photos not re-saved at full size
    strong=0.08,  # changing 10% of the values gave +8.2 to +11.7
    strong_means="Looks like many of the stored values were changed.",
    unsuitable=_calibration_unsuitable,
)

TESTS = (SAMPLE_PAIRS, CALIBRATION)


def check(carrier) -> list[Finding]:
    """Every test that applies to the carrier, with its score or why it can't judge the image."""
    findings = []
    for test in TESTS:
        if test.kind != carrier.kind:
            continue
        reason = test.unsuitable(carrier)
        findings.append(Finding(test, None, reason) if reason else Finding(test, test.measure(carrier)))
    return findings
