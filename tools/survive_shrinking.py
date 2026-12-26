"""Try ways of hiding a sturdy message that survives shrinking (PLAN.md step 10a), against a set of
app pipelines: shrinking with the filters apps use, to sizes from the one picked up, re-saving,
decoding at a reduced size, forwarding, turning.

A developer tool. Nothing in the package uses it; step 10b builds the chosen method there.

    .venv\\Scripts\\python -I tools\\survive_shrinking.py PHOTO... --out DIR [--size 640]
        [--domain grid] [--grid 4] [--values 8] [--step 16] [--weighting 1] [--message 0]
        [--pictures]

The defaults are the settings step 10a chose (PLAN.md says why).

The method (spread-transform dither modulation). The photo's brightness is shrunk with Lanczos,
as the reader does too, and a set of *values* is measured on it:

- ``--domain grid`` (chosen): the pixels of a copy ``grid`` times smaller than the size picked
  (its longer side): local averages, which every shrinking filter keeps.
- ``--domain dct``: at the size picked, cut into 8x8 blocks, a few of each block's coarsest DCT
  values (``--frequencies``).

Each hidden bit is carried by a *unit*: ``values`` of them, scattered over the picture by a key,
each counted plus or minus by the key (``--values 0`` uses as many per unit as spread the message
over all of them). The unit's sum (divided by the square root of their number) is moved to the
nearest point of a lattice of spacing ``step`` that carries the bit: multiples of the step plus a
keyed offset carry a 0, halfway between them a 1. The reader sees only the sum, so the change can
be shared among the unit's values in any way: by how busy the picture is around each of them (at
the size picked), raised to the power ``weighting`` (0 shares it evenly), and at most ``busiest``
times the photo's median; values over clipped colors get less. The change is then enlarged to
full size and added to all three colors; what enlarging, rounding and clipping leave over is
measured through the reader's own shrinking and corrected, ``passes`` times.

Reading shrinks what an app made the same way, at the size its own shape gives and the sizes a
pixel either way (an app's rounding can make the shape a pixel different), and reads each unit's
bit from its sum.

What is reported, for each photo: the units (bits before error correction), how many bytes that
holds after error correction (as sturdy mode protects them now: the salt and header with as many
check bytes as data bytes, the payload with half as many), PSNR, the largest change, the change in
the photo's flattest quarter (where a smooth change is easiest to see), the time taken, and for
each pipeline the share of wrong bits and how much of the error correction's power the worst
codeword needed (above 1 the message is lost; the self-check before saving allows 0.5).

``--pictures`` saves, for each photo, the change (gray is none, 16 times larger) and an 800-pixel
square of the photo before and after, at full size, where the change is largest among its
flattest parts.

Run it with ``-I`` when the photos come from elsewhere. The photos are only read.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, JpegImagePlugin

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent / "src"))

from stego import ecc  # noqa: E402
from stego.dct import luma_of, to_blocks, to_pixels  # noqa: E402

FREQUENCY_SETS = {
    3: ((0, 1), (1, 0), (1, 1)),
    5: ((0, 1), (1, 0), (1, 1), (2, 0), (0, 2)),
    9: ((0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1), (3, 0)),
}
PREFIX_SIZE, TAG_SIZE = 38, 16  # salt and header; the payload's tag (stego.core, passphrase mode)
PREFIX_REDUNDANCY, PAYLOAD_REDUNDANCY = Fraction(1), Fraction(1, 2)
FILTERS = {
    "lanczos": Image.LANCZOS,
    "bicubic": Image.BICUBIC,
    "bilinear": Image.BILINEAR,
    "box": Image.BOX,
    "nearest": Image.NEAREST,
}
_KB = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32) / 4  # high-pass filter
_CLIPPED_PENALTY = 4.0


@dataclass(frozen=True)
class Settings:
    size: int = 640  # the smallest longer side the message must survive
    domain: str = "grid"  # "grid": pixels of a smaller copy; "dct": coarse DCT values of 8x8 blocks
    grid: int = 4  # "grid": the copy is this many times smaller than ``size``
    values: int = 8  # values per unit (per hidden bit); 0: as many as spread the message over all
    step: float = 16.0  # lattice spacing, in brightness levels ("grid") or DCT units ("dct")
    frequencies: int = 5  # "dct": which set of FREQUENCY_SETS
    weighting: float = 1.0  # changes shared by busyness to this power; 0 shares them evenly
    busiest: float = 4.0  # busyness counts as at most this many times the photo's median
    message: int = 0  # message bytes (after compression) to hide; 0: as many as fit
    passes: int = 3  # rounds of correcting what enlarging, rounding and clipping leave over
    enlarge: str = "lanczos"  # the filter that enlarges the change to full size


def reference_size(width: int, height: int, longest: int) -> tuple[int, int]:
    """(width, height) with the longer side ``longest``, keeping the shape (never larger)."""
    if max(width, height) <= longest:
        return width, height
    if width >= height:
        return longest, max(8, round(height * longest / width))
    return max(8, round(width * longest / height)), longest


def brightness(rgb: np.ndarray) -> np.ndarray:
    return luma_of(rgb, color=rgb.ndim == 3)


def shrink(luma: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Brightness (float32) shrunk to ``size`` (width, height) with Lanczos, as the reader does."""
    if (luma.shape[1], luma.shape[0]) == size:
        return luma
    return np.asarray(Image.fromarray(luma, "F").resize(size, Image.LANCZOS))


class Marker:
    """One photo, one set of settings, one key: hides random bits and reads them back."""

    def __init__(self, rgb: np.ndarray, settings: Settings, seed: int = 1):
        self.rgb, self.settings = rgb, settings
        self.height, self.width = rgb.shape[:2]
        self.dct = settings.domain == "dct"
        target = settings.size if self.dct else max(8, settings.size // settings.grid)
        self.ref = reference_size(self.width, self.height, target)
        self.frequencies = FREQUENCY_SETS[settings.frequencies]
        self.rows, self.columns = self.ref[1] // 8, self.ref[0] // 8
        count = self.rows * self.columns * len(self.frequencies) if self.dct else self.ref[0] * self.ref[1]
        rng = np.random.default_rng(seed)
        self.prefix = rng.bytes(PREFIX_SIZE)
        if settings.message:
            self.payload = rng.bytes(settings.message + TAG_SIZE)
            needed = 8 * (ecc.encoded_size(PREFIX_SIZE, PREFIX_REDUNDANCY)
                          + ecc.encoded_size(len(self.payload), PAYLOAD_REDUNDANCY))
            k = settings.values or max(1, count // needed)
            self.units = min(count // k, needed)
        else:
            k = settings.values or 8
            self.units = count // k
            self.payload = rng.bytes(max(0, capacity(self.units)) + TAG_SIZE)
        self.k = k
        self.capacity = capacity(count // k)
        self.order = rng.permutation(count)[: self.units * k].reshape(self.units, k)
        self.signs = rng.choice([-1.0, 1.0], size=self.order.shape)
        self.offsets = rng.uniform(0, settings.step, self.units)
        stream = ecc.protect(self.prefix, PREFIX_REDUNDANCY) + ecc.protect(self.payload, PAYLOAD_REDUNDANCY)
        bits = np.unpackbits(np.frombuffer(stream, dtype=np.uint8))
        self.used = min(len(bits), self.units)
        self.bits = np.zeros(self.units, dtype=np.int64)
        self.bits[: self.used] = bits[: self.used]
        self.fits = len(bits) <= self.units

    # --- Measuring ---

    def coefficients(self, luma_ref: np.ndarray) -> np.ndarray:
        """The values used, from brightness at the reference size, as one vector."""
        if not self.dct:
            return luma_ref.astype(np.float64).reshape(-1)
        blocks = to_blocks(luma_ref[: self.rows * 8, : self.columns * 8].astype(np.float64) - 128)
        return np.stack([blocks[:, :, u, v] for u, v in self.frequencies], axis=-1).reshape(-1)

    def sums(self, values: np.ndarray) -> np.ndarray:
        return (values[self.order] * self.signs).sum(axis=1) / np.sqrt(self.k)

    def read_bits(self, values: np.ndarray) -> np.ndarray:
        half = self.settings.step / 2
        return np.rint((self.sums(values) - self.offsets) / half).astype(np.int64) & 1

    # --- Hiding ---

    def shares(self, luma_ref: np.ndarray) -> np.ndarray:
        """How much of its unit's change each value takes: (units, values), each row summing to 1
        when multiplied by its signs squared (they are all 1)."""
        s = self.settings
        luma = brightness(self.rgb)
        if self.dct:
            busy = busyness(luma_ref[: self.rows * 8, : self.columns * 8])
            clipped = clipped_blocks(self.rgb, self.rows, self.columns, 8)
        else:
            # How busy the picture is at the size picked, around each pixel of the small copy.
            at_size = shrink(luma, reference_size(self.width, self.height, s.size))
            residual = np.abs(high_pass(at_size))
            busy = np.asarray(Image.fromarray(residual, "F").resize(self.ref, Image.BOX)).astype(np.float64)
            busy = np.maximum(busy, 0.25)
            clipped = clipped_blocks(self.rgb, self.ref[1], self.ref[0], 1)
        busy = np.minimum(busy, s.busiest * np.median(busy)) ** s.weighting
        weight = (busy / np.where(clipped, _CLIPPED_PENALTY, 1.0)).reshape(-1)
        if self.dct:
            weight = np.repeat(weight, len(self.frequencies))
        w = weight[self.order]
        return w / w.sum(axis=1, keepdims=True)

    def hide(self) -> tuple[np.ndarray, dict]:
        started = time.perf_counter()
        s = self.settings
        luma = brightness(self.rgb)
        luma_ref = shrink(luma, self.ref)
        values = self.coefficients(luma_ref)
        sums = self.sums(values)
        half = s.step / 2
        carried = self.offsets + self.bits * half
        targets = np.rint((sums - carried) / s.step) * s.step + carried
        shares = self.shares(luma_ref)
        change_ref = np.zeros((self.ref[1], self.ref[0]), dtype=np.float32)
        marked = self.rgb
        wanted = targets - sums
        for _ in range(s.passes + 1):
            change_ref += self._picture(wanted, shares)
            enlarged = Image.fromarray(change_ref, "F").resize((self.width, self.height), FILTERS[s.enlarge])
            change = np.asarray(enlarged)
            if self.rgb.ndim == 3:
                change = change[:, :, None]
            marked = np.clip(np.rint(self.rgb + change), 0, 255).astype(np.uint8)
            wanted = targets - self.sums(self.coefficients(shrink(brightness(marked), self.ref)))
        took = time.perf_counter() - started
        diff = marked.astype(np.float64) - self.rgb
        mse = float((diff**2).mean())
        return marked, {
            "hide_seconds": round(took, 2),
            "psnr": round(10 * np.log10(255**2 / mse), 2) if mse else None,
            "largest_change": int(np.abs(diff).max()),
            "flat_change": round(flat_change(self.rgb, marked), 3),
            "left_over": round(float(np.abs(wanted).max() / half), 3),
        }

    def _picture(self, wanted: np.ndarray, shares: np.ndarray) -> np.ndarray:
        """The change at the reference size that moves each unit's sum by ``wanted``."""
        k = self.k
        count = self.rows * self.columns * len(self.frequencies) if self.dct else self.ref[0] * self.ref[1]
        delta = np.zeros(count)
        # Value i of a unit changes by sign_i * share_i * wanted * k / sqrt(k), so the sum (signs
        # times values, over sqrt(k)) changes by wanted.
        np.add.at(delta, self.order, self.signs * shares * (wanted[:, None] * k / np.sqrt(k)))
        if not self.dct:
            return delta.reshape(self.ref[1], self.ref[0]).astype(np.float32)
        blocks = np.zeros((self.rows, self.columns, 8, 8))
        per_block = delta.reshape(self.rows, self.columns, len(self.frequencies))
        for i, (u, v) in enumerate(self.frequencies):
            blocks[:, :, u, v] = per_block[:, :, i]
        picture = np.zeros((self.ref[1], self.ref[0]), dtype=np.float32)
        picture[: self.rows * 8, : self.columns * 8] = to_pixels(blocks)
        return picture

    # --- Reading ---

    def read(self, rgb: np.ndarray) -> dict:
        """Read what an app made: the best of the sizes a pixel either way."""
        started = time.perf_counter()
        luma = brightness(rgb)
        target = self.settings.size if self.dct else max(8, self.settings.size // self.settings.grid)
        width, height = reference_size(luma.shape[1], luma.shape[0], target)
        best = None
        for dw in (-1, 0, 1):
            for dh in (-1, 0, 1):
                if self.dct and ((width + dw) // 8 != self.columns or (height + dh) // 8 != self.rows):
                    continue
                if not self.dct and (width + dw, height + dh) != self.ref:
                    continue
                values = self.coefficients(shrink(luma, (width + dw, height + dh)))
                wrong = self.read_bits(values) != self.bits
                rate = float(wrong[: self.used].mean())
                if best is None or rate < best[0]:
                    best = (rate, wrong, [dw, dh])
        if best is None:
            return {"wrong_bits": 0.5, "codeword_use": None, "neighbour": None}
        rate, wrong, neighbour = best
        return {
            "wrong_bits": round(rate, 5),
            "codeword_use": self.codeword_use(wrong),
            "neighbour": neighbour,  # how far from the shape of what was received the size was
            "read_seconds": round(time.perf_counter() - started, 2),
        }

    def codeword_use(self, wrong: np.ndarray) -> float | None:
        """The largest share of a codeword's power to fix bytes the read needed (None if lost)."""
        got =np.packbits((self.bits[: self.used] ^ wrong[: self.used]).astype(np.uint8)).tobytes()
        split = ecc.encoded_size(PREFIX_SIZE, PREFIX_REDUNDANCY)
        worst = 0.0
        for part, size, redundancy in (
            (got[:split], PREFIX_SIZE, PREFIX_REDUNDANCY),
            (got[split:], len(self.payload), PAYLOAD_REDUNDANCY),
        ):
            if size == 0:
                continue
            try:
                _, report = ecc.recover(part, size, redundancy)
            except ecc.Uncorrectable:
                return None
            worst = max([worst] + [e / c for e, c in zip(report.errors, report.correctable) if c])
        return round(worst, 3)


def capacity(units: int) -> int:
    """Message bytes (after compression) ``units`` bits hold, as sturdy mode protects them."""
    room = units // 8 - ecc.encoded_size(PREFIX_SIZE, PREFIX_REDUNDANCY)
    return max(0, ecc.largest_fitting(room, PAYLOAD_REDUNDANCY) - TAG_SIZE) if room > 0 else 0


def high_pass(luma: np.ndarray) -> np.ndarray:
    height, width = luma.shape
    padded = np.pad(luma.astype(np.float32), 1, mode="symmetric")
    return sum(_KB[i, j] * padded[i : i + height, j : j + width] for i in range(3) for j in range(3))


def flat_change(rgb: np.ndarray, marked: np.ndarray, tile: int = 64) -> float:
    """The root mean square change in brightness in the flattest quarter of the photo (64-pixel
    tiles, by their high-pass residual): where a smooth change is easiest to see."""
    luma = brightness(rgb)
    rows, columns = luma.shape[0] // tile, luma.shape[1] // tile
    cut = (slice(0, rows * tile), slice(0, columns * tile))
    activity = np.abs(high_pass(luma))[cut].reshape(rows, tile, columns, tile).mean(axis=(1, 3))
    diff = (brightness(marked) - luma)[cut].reshape(rows, tile, columns, tile).swapaxes(1, 2)
    flat = activity <= np.quantile(activity, 0.25)
    return float(np.sqrt((diff[flat] ** 2).mean()))


def busyness(luma: np.ndarray) -> np.ndarray:
    """How busy each 8x8 block is (its high-pass residual and a quarter of its neighbors'), as
    sturdy mode weighs blocks: (rows, columns)."""
    height, width = luma.shape
    rows, columns = height // 8, width // 8
    padded = np.pad(luma.astype(np.float32), 1, mode="symmetric")
    residual = sum(_KB[i, j] * padded[i : i + height, j : j + width] for i in range(3) for j in range(3))
    own = np.abs(residual).reshape(rows, 8, columns, 8).mean(axis=(1, 3))
    around = np.pad(own, 1)
    neighbors = sum(around[i : i + rows, j : j + columns] for i in range(3) for j in range(3) if (i, j) != (1, 1))
    return np.maximum(own + 0.25 * neighbors, 0.25)


def clipped_blocks(rgb: np.ndarray, rows: int, columns: int, block: int) -> np.ndarray:
    """Whether each block of the reference picture (``block`` pixels square, rows x columns of them)
    covers a full-size pixel with a color value of 0 or 255."""
    extreme = (rgb == 0) | (rgb == 255)
    if extreme.ndim == 3:
        extreme = extreme.any(axis=2)
    mask = Image.fromarray((extreme * 255).astype(np.uint8)).resize((columns * block, rows * block), Image.BOX)
    return (np.asarray(mask).reshape(rows, block, columns, block) > 0).any(axis=(1, 3))


# --- Pipelines: what apps do to a photo -----------------------------------------------------------


def saved(marked: np.ndarray, original: Image.Image) -> bytes:
    """The result as the tool would save it: a JPEG with the original's tables, a PNG otherwise."""
    out = io.BytesIO()
    image = Image.fromarray(marked)
    if original.format == "JPEG":
        image.save(out, "JPEG", qtables=original.quantization,
                   subsampling=JpegImagePlugin.get_sampling(original))
    else:
        image.save(out, "PNG")
    return out.getvalue()


def _decode(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


def _jpeg(image: Image.Image, quality: int, subsampling: int = 2) -> np.ndarray:
    out = io.BytesIO()
    image.save(out, "JPEG", quality=quality, subsampling=subsampling)
    with Image.open(out) as again:
        return np.asarray(again.convert("RGB"))


def _shrunk(image: Image.Image, longest: int, how: str) -> Image.Image:
    size = reference_size(*image.size, longest)
    return image if size == image.size else image.resize(size, FILTERS[how])


def pipelines(width: int, height: int, size: int) -> list[tuple[str, callable]]:
    """(name, pipeline) for a photo of this size: each takes the saved file's bytes and returns
    the picture an app would deliver."""
    longest = max(width, height)
    sizes = [round(size * f) for f in (1.0, 1.37, 1.6, 2.5) if round(size * f) <= longest]
    middle = round(size * 1.37) if round(size * 1.37) <= longest else size
    found = []

    def add(name, make):
        found.append((name, make))

    add("re-saved q70, not shrunk", lambda d: _jpeg(_decode(d), 70))
    for how in FILTERS:
        for target in sizes:
            add(f"{how} {target} q70", lambda d, h=how, t=target: _jpeg(_shrunk(_decode(d), t, h), 70))
    for quality, subsampling in ((60, 2), (85, 2), (90, 0)):
        add(f"bilinear {middle} q{quality}{' 4:4:4' if not subsampling else ''}",
            lambda d, q=quality, s=subsampling: _jpeg(_shrunk(_decode(d), middle, "bilinear"), q, s))
    for target in sorted({size, middle}):
        add(f"draft {target} q70", lambda d, t=target: _jpeg(_drafted(d, t), 70))
    second = round(size * 1.6) if round(size * 1.6) <= longest else size
    add(f"forwarded: bicubic {second} q80, bilinear {size} q70",
        lambda d: _jpeg(_shrunk(Image.fromarray(_jpeg(_shrunk(_decode(d), second, "bicubic"), 80)), size,
                                "bilinear"), 70))
    add(f"turned, box {middle} q70",
        lambda d: np.rot90(_jpeg(_shrunk(_decode(d).transpose(Image.ROTATE_90), middle, "box"), 70), -1))
    return found


def _drafted(data: bytes, longest: int) -> Image.Image:
    """Decoded at a reduced size (libjpeg's DCT scaling, as some apps decode large photos), then
    shrunk the rest of the way with bicubic."""
    with Image.open(io.BytesIO(data)) as image:
        target = reference_size(*image.size, longest)
        if image.format == "JPEG":
            image.draft("RGB", target)
        image = image.convert("RGB")
    return image if image.size == target else image.resize(target, Image.BICUBIC)


# --- Pictures for checking by eye -----------------------------------------------------------------


def pictures(
    rgb: np.ndarray, marked: np.ndarray, out: Path, name: str, at: tuple[int, int] | None = None
) -> tuple[int, int]:
    """Save the change (gray is none, 16 times larger) and an 800-pixel square of the photo before
    and after, at full size: at ``at`` (top, left), or else where the change is largest among the
    flattest quarter of the photo, where a smooth change is easiest to see. Returns where."""
    luma = brightness(rgb)
    diff = brightness(marked) - luma
    picture = Image.fromarray(np.clip(128 + 16 * diff, 0, 255).astype(np.uint8))
    picture.thumbnail((1600, 1600), Image.LANCZOS)
    picture.save(out / f"{name}-change.png")
    half = 400
    if at is None:
        tile = 64
        rows, columns = luma.shape[0] // tile, luma.shape[1] // tile
        cut = (slice(0, rows * tile), slice(0, columns * tile))
        activity = np.abs(high_pass(luma))[cut].reshape(rows, tile, columns, tile).mean(axis=(1, 3))
        change = np.abs(diff[cut]).reshape(rows, tile, columns, tile).mean(axis=(1, 3))
        change[activity > np.quantile(activity, 0.25)] = -1
        r, c = np.unravel_index(np.argmax(change), change.shape)
        at = (int(np.clip(r * tile + tile // 2 - half, 0, max(0, rgb.shape[0] - 2 * half))),
              int(np.clip(c * tile + tile // 2 - half, 0, max(0, rgb.shape[1] - 2 * half))))
    crop = (slice(at[0], at[0] + 2 * half), slice(at[1], at[1] + 2 * half))
    pair = np.concatenate([rgb[crop], np.full_like(rgb[crop][:, :8], 255), marked[crop]], axis=1)
    Image.fromarray(pair).save(out / f"{name}-before-after.png")
    return at


# --- Running it -----------------------------------------------------------------------------------


def run(photo: Path, settings: Settings, out: Path | None = None, keep_pictures: bool = False) -> dict:
    with Image.open(photo) as original:
        original.load()
        rgb = np.asarray(original.convert("RGB"))
        marker = Marker(rgb, settings)
        marked, row = marker.hide()
        data = saved(marked, original)
    row = {"photo": photo.name, "width": marker.width, "height": marker.height, "units": marker.units,
           "values_per_unit": marker.k, "capacity": marker.capacity, "fits": marker.fits, **row, "pipelines": {}}
    if keep_pictures and out is not None:
        pictures(rgb, marked, out, photo.stem)
    for name, pipeline in pipelines(marker.width, marker.height, settings.size):
        row["pipelines"][name] = marker.read(pipeline(data))
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    defaults = Settings()
    for field, value in asdict(defaults).items():
        parser.add_argument(f"--{field}", type=type(value), default=value)
    parser.add_argument("--pictures", action="store_true")
    args = parser.parse_args(argv)
    settings = Settings(**{field: getattr(args, field) for field in asdict(defaults)})
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for photo in args.photos:
        row = run(photo, settings, args.out, args.pictures)
        rows.append(row)
        worst = max(row["pipelines"].items(), key=lambda kv: kv[1]["wrong_bits"])
        print(f"{photo.name[:30]:30} {row['capacity']:5} B  PSNR {row['psnr']}  largest {row['largest_change']}"
              f"  worst: {worst[0]} {worst[1]['wrong_bits']:.3f}", flush=True)
    (args.out / "report.json").write_text(json.dumps({"settings": asdict(settings), "photos": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
