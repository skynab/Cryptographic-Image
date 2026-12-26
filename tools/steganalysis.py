"""A modern detector: research features and a trained classifier, as used to test hiding methods.

A developer tool (PLAN.md step 9f), not part of the ``stego`` command: a detector trained on one
set of photos raises false alarms on photos from other cameras, so its verdicts would mislead.

Features, numbers that sum up an image's fine structure, which hiding disturbs:
- ``spam``: SPAM (Pevny, Bas & Fridrich, 2010), 686 numbers for pictures as pixels (PNG). The
  differences between neighboring pixels, cut off at +-3, and how each difference follows the two
  before it, in 8 directions, averaged into 343 for the straight directions and 343 for the
  diagonal ones. A color image's colors are averaged.
- ``dctr``: DCTR (Holub & Fridrich, 2015), 8000 numbers for JPEGs. The decompressed brightness is
  filtered with each of the 64 8x8 DCT patterns at every position, not only on the JPEG's grid; the
  results are quantized (step 8 * (2 - quality / 50)), cut off at 4, and counted separately for
  each position within the 8x8 grid, positions that mirror each other counted together (25 groups).

Classifier: ``Ensemble``, the ensemble of Fisher linear discriminants of Kodovsky, Fridrich & Holub
(2012). Each of its learners sees a random subset of the features and a bootstrap sample of the
training pairs, and draws the best straight line between untouched and changed images; the
majority of their votes decides. The size of the subsets is chosen by the error on the pairs each
learner didn't see ("out of bag").

``detection_error``: the usual measure, P_E, the smallest average of false alarms and misses over
all thresholds: 0.5 means the detector does no better than guessing, 0 that it never errs.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stego import dct  # noqa: E402

# --- SPAM ------------------------------------------------------------------------------------

SPAM_T = 3  # differences are cut off at +-3
SPAM_SIZE = 2 * (2 * SPAM_T + 1) ** 3  # 686


def _spam_direction(channel: np.ndarray) -> np.ndarray:
    """The second-order Markov probabilities of differences, going right along each row:
    P(D[j + 2] | D[j + 1], D[j]), with D[j] = x[j] - x[j + 1], as a (7, 7, 7) array (by
    D[j], D[j + 1], D[j + 2])."""
    side = 2 * SPAM_T + 1
    d = np.clip(channel[:, :-1] - channel[:, 1:], -SPAM_T, SPAM_T) + SPAM_T
    codes = (d[:, :-2] * side + d[:, 1:-1]) * side + d[:, 2:]
    triples = np.bincount(codes.ravel(), minlength=side**3).reshape(side, side, side).astype(np.float64)
    pairs = triples.sum(axis=2, keepdims=True)
    return np.divide(triples, pairs, out=np.zeros_like(triples), where=pairs > 0)


def _spam_diagonal(channel: np.ndarray) -> np.ndarray:
    """The same, going down and right along the diagonals: D = x[i, j] - x[i + 1, j + 1]."""
    side = 2 * SPAM_T + 1
    d = np.clip(channel[:-1, :-1] - channel[1:, 1:], -SPAM_T, SPAM_T) + SPAM_T
    codes = (d[:-2, :-2] * side + d[1:-1, 1:-1]) * side + d[2:, 2:]
    triples = np.bincount(codes.ravel(), minlength=side**3).reshape(side, side, side).astype(np.float64)
    pairs = triples.sum(axis=2, keepdims=True)
    return np.divide(triples, pairs, out=np.zeros_like(triples), where=pairs > 0)


def spam(pixels: np.ndarray) -> np.ndarray:
    """SPAM features (686) of a grayscale (height, width) or color (height, width, colors) image,
    the colors averaged."""
    grid = pixels.reshape(*pixels.shape[:2], -1)
    features = []
    for c in range(min(grid.shape[2], 3)):
        x = grid[..., c].astype(np.int16)
        straight = [x, x[:, ::-1], x.T, x[::-1].T]  # right, left, down, up
        diagonal = [x, x[::-1, ::-1], x[:, ::-1], x[::-1]]  # down-right, up-left, down-left, up-right
        f1 = np.mean([_spam_direction(np.ascontiguousarray(v)) for v in straight], axis=0)
        f2 = np.mean([_spam_diagonal(np.ascontiguousarray(v)) for v in diagonal], axis=0)
        features.append(np.concatenate([f1.ravel(), f2.ravel()]))
    return np.mean(features, axis=0)


# --- DCTR ------------------------------------------------------------------------------------

DCTR_T = 4  # quantized values are cut off at 4
_PHASE = np.array([0, 1, 2, 3, 4, 3, 2, 1])  # positions within the grid that mirror each other
DCTR_SIZE = 64 * 25 * (DCTR_T + 1)  # 8000


def dctr_step(quality: int) -> float:
    """DCTR's quantization step for a JPEG of this quality (Holub & Fridrich, 2015)."""
    return 8 * (2 - quality / 50) if quality >= 50 else 8 * (50 / quality)


def dctr(coefficients: np.ndarray, table: np.ndarray, quality: int) -> np.ndarray:
    """DCTR features (8000) of a JPEG's brightness: its stored values (rows, columns, 8, 8), their
    quantization table (8, 8), and its quality (for the step; see ``dctr_step``)."""
    pixels = dct.to_pixels(coefficients.astype(np.float32) * table.astype(np.float32))  # not rounded
    matrix = dct.MATRIX.astype(np.float32)
    down = sliding_window_view(pixels, 8, axis=0) @ matrix.T  # (h - 7, w, 8): each row pattern
    filtered = sliding_window_view(down, 8, axis=1) @ matrix.T  # (h - 7, w - 7, 8, 8): each pattern
    height, width = filtered.shape[:2]
    levels = np.minimum(np.rint(np.abs(filtered) / dctr_step(quality)), DCTR_T).astype(np.int32)
    groups = (_PHASE[np.arange(height) % 8][:, None] * 5 + _PHASE[np.arange(width) % 8][None, :]).astype(np.int32)
    patterns = np.arange(64, dtype=np.int32).reshape(8, 8)
    index = ((patterns[None, None] * 25 + groups[:, :, None, None]) * (DCTR_T + 1)) + levels
    counts = np.bincount(index.ravel(), minlength=DCTR_SIZE).astype(np.float64).reshape(64 * 25, DCTR_T + 1)
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0).ravel()


# --- Ensemble of Fisher linear discriminants ---------------------------------------------------


class Ensemble:
    """Kodovsky, Fridrich & Holub's ensemble classifier, trained on pairs: each untouched image
    with the same image changed. ``subspaces`` are the subset sizes tried (by out-of-bag error);
    by default a few between 1/40 and 1/4 of the features, but no more than there are training
    pairs, beyond which the discriminants fit the training set's noise."""

    def __init__(self, learners: int = 51, subspaces: list[int] | None = None, seed: int = 0):
        self.learners, self.subspaces, self.seed = learners, subspaces, seed

    def fit(self, cover: np.ndarray, stego: np.ndarray) -> "Ensemble":
        self.mean = np.concatenate([cover, stego]).mean(axis=0)
        self.scale = np.concatenate([cover, stego]).std(axis=0) + 1e-12
        cover, stego = self._normalize(cover), self._normalize(stego)
        dimension = cover.shape[1]
        most = max(2, len(cover))
        sizes = self.subspaces or sorted({min(most, max(2, dimension // f)) for f in (40, 20, 10, 4)})
        best = None
        for size in sizes:
            learners, error = self._train(cover, stego, size)
            if best is None or error < best[1]:
                best = (learners, error, size)
        self.models, self.oob_error, self.subspace = best
        return self

    def _normalize(self, features: np.ndarray) -> np.ndarray:
        return (features - self.mean) / self.scale

    def _train(self, cover: np.ndarray, stego: np.ndarray, size: int):
        rng = np.random.default_rng(self.seed)
        pairs, dimension = cover.shape
        votes = np.zeros((2, pairs))  # out-of-bag votes for "changed", for covers and stegos
        seen = np.zeros(pairs)
        models = []
        for _ in range(self.learners):
            features = rng.choice(dimension, size, replace=False)
            sample = rng.integers(0, pairs, pairs)
            c, s = cover[sample][:, features], stego[sample][:, features]
            spread = np.cov(c, rowvar=False) + np.cov(s, rowvar=False)
            spread = np.atleast_2d(spread)
            spread += np.eye(size) * (1e-6 * np.trace(spread) / size + 1e-12)
            direction = np.linalg.solve(spread, s.mean(axis=0) - c.mean(axis=0))
            threshold = _best_threshold(c @ direction, s @ direction)
            models.append((features, direction, threshold))
            unseen = np.setdiff1d(np.arange(pairs), sample)
            votes[0, unseen] += cover[unseen][:, features] @ direction > threshold
            votes[1, unseen] += stego[unseen][:, features] @ direction > threshold
            seen[unseen] += 1
        judged = seen > 0
        wrong = (votes[0, judged] > seen[judged] / 2).sum() + (votes[1, judged] <= seen[judged] / 2).sum()
        return models, wrong / (2 * judged.sum())

    def votes(self, features: np.ndarray) -> np.ndarray:
        """The share of learners voting "changed", for each image."""
        x = self._normalize(features)
        return np.mean([(x[:, f] @ w > t) for f, w, t in self.models], axis=0)


def _best_threshold(cover: np.ndarray, stego: np.ndarray) -> float:
    """The threshold on the projections that best separates covers (below) from stegos (above)."""
    values = np.sort(np.concatenate([cover, stego]))
    candidates = np.concatenate([[values[0] - 1], (values[1:] + values[:-1]) / 2, [values[-1] + 1]])
    c, s = np.sort(cover), np.sort(stego)
    false_alarms = 1 - np.searchsorted(c, candidates, side="right") / len(c)
    misses = np.searchsorted(s, candidates, side="right") / len(s)
    return float(candidates[np.argmin(false_alarms + misses)])


def detection_error(cover_scores: np.ndarray, stego_scores: np.ndarray) -> float:
    """P_E: the smallest average of false alarms and misses over all thresholds on the scores
    (higher = more likely changed)."""
    values = np.unique(np.concatenate([cover_scores, stego_scores]))
    candidates = np.concatenate([[-math.inf], values])
    false_alarms = np.array([(cover_scores > t).mean() for t in candidates])
    misses = np.array([(stego_scores <= t).mean() for t in candidates])
    return float(np.min(false_alarms + misses) / 2)


def split_error(cover: np.ndarray, stego: np.ndarray, *, splits: int = 5, seed: int = 0, **options) -> list[float]:
    """P_E on held-out pairs, for ``splits`` random halvings of the pairs (train on one half, test
    on the other)."""
    rng = np.random.default_rng(seed)
    errors = []
    for number in range(splits):
        order = rng.permutation(len(cover))
        train, test = order[: len(order) // 2], order[len(order) // 2 :]
        model = Ensemble(seed=seed + number, **options).fit(cover[train], stego[train])
        errors.append(detection_error(model.votes(cover[test]), model.votes(stego[test])))
    return errors
