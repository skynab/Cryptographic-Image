"""Texts and checks shared by the command line and the window, so both say the same thing."""

from __future__ import annotations

from collections import Counter
from os import PathLike
from pathlib import Path

from stego import shrinking
from stego.carriers import MIN_FIT
from stego.detect import BRIEF, Change, Finding, Test, Verdict
from stego.errors import StegoError

AFTER_HIDING = (
    "Share this file exactly as it is, for example as an email attachment or a cloud link. "
    "Apps that re-save images (most social media and messaging apps) will erase the message.\n"
    "Delete the original image, so the two can never be compared."
)
AFTER_HIDING_STURDY = (
    "The message should survive the image being re-saved as a JPEG at quality 70 or more, but not "
    "being resized, cropped or edited. Many apps shrink large photos, which erases it, unless the "
    "image was shrunk first to a size the app keeps, or the message was hidden to survive shrinking. "
    "Before relying on an app, send the image to yourself through it and check that it can still "
    "be read.\n"
    "Delete the original image, so the two can never be compared."
)
AFTER_HIDING_SHRINKING = (
    "The message should survive the image being shrunk to as small as {size:,} pixels on its longer "
    "side and re-saved as a JPEG at quality 70 or more, as most apps do, but not being cropped, "
    "edited or shrunk further. Some apps crop photos too, or shrink them more than others. Before "
    "relying on an app, send the image to yourself through it and check that it can still be read.\n"
    "Delete the original image, so the two can never be compared."
)
SHRINKING = (
    "Many apps shrink large photos, which erases a sturdy message. Shrinking the image first, to "
    "a size the app keeps, avoids that. The result is then that size, and keeps the color profile "
    "but none of the camera's other details (such as the date and place it was taken)."
)
FIT_PROBLEM = f"Give the size to shrink to as a whole number of pixels, at least {MIN_FIT}."
STURDY = (
    "Sturdy mode survives the image being re-saved at JPEG quality 70 or more (as many apps do). "
    "It holds less, changes the image more, and is easier for detection software to notice. Most "
    "apps also shrink large photos: pick the smallest size an app may shrink it to, and the message "
    "survives that too, as long as the image isn't cropped. It then holds less again."
)
SHRINKING_LIMIT_NOTE = "Photos with fine texture need a stronger change, and then hold less."
SHORT_PASSPHRASE = 12
SHORT_PASSPHRASE_NOTE = (
    "This passphrase is short. Anyone who gets the image can try to guess it, as often as "
    "they like; several random words make it far stronger."
)
COMPRESSION_NOTE = "Text usually compresses, so somewhat longer text often fits too."
CHECK_INTRO = "Run well-known tests for hidden data on an image."
FILE_NOTES = "About the file (facts forensic software reports; ordinary photos have them too):"
CHECK_NOTE = (
    "Each test looks for one kind of hiding and compares the image with untouched photos. A normal "
    "score doesn't prove that nothing is hidden: most of these tests are built to catch cruder "
    "hiding than this tool's. And pictures that were edited, or made by a computer, can score "
    "outside the range with nothing hidden."
)


def check_passphrase(passphrase: str, repeated: str | None = None) -> None:
    """Refuse an empty passphrase, and one that doesn't match its repetition."""
    if not passphrase:
        raise StegoError("The passphrase must not be empty.")
    if repeated is not None and repeated != passphrase:
        raise StegoError("The two passphrases don't match.")


def parse_fit(text: str) -> int:
    """The size to shrink to, from what was typed."""
    try:
        fit = int(text.strip().replace(",", ""))
    except ValueError:
        raise StegoError(FIT_PROBLEM) from None
    if fit < MIN_FIT:
        raise StegoError(FIT_PROBLEM)
    return fit


def shrink_summary(carrier, *, ahead: bool = False) -> str | None:
    """What shrinking did to the image (or, ``ahead`` of hiding, will do), if it was shrunk."""
    if carrier.shrunk_from is None:
        return None
    (width, height), (now_height, now_width) = carrier.shrunk_from, carrier.size
    sizes = f"from {width:,} × {height:,} to {now_width:,} × {now_height:,} pixels"
    return f"It will be shrunk {sizes}." if ahead else f"Shrank the image {sizes}."


def check_result_type(carrier, path: str | PathLike) -> None:
    if Path(path).suffix.lower() not in carrier.extensions:
        raise StegoError(
            f"Save the result as a {carrier.extensions[0]} file. "
            "Any other format would destroy the hidden message."
        )


def after_hiding(result) -> str:
    """What to do with the result, for how it was hidden."""
    if result.survives is not None:
        return AFTER_HIDING_SHRINKING.format(size=result.survives)
    return AFTER_HIDING_STURDY if result.sturdy else AFTER_HIDING


def hiding_summary(message_size: int, output: str | PathLike, result, carrier) -> str:
    if result.survives is not None:
        text = (
            f"Hid {message_size:,} bytes in {output} in sturdy mode, to survive shrinking to "
            f"{result.survives:,} pixels, by changing {result.values_changed:,} of its values."
        )
        if result.step is not None and result.step > shrinking.STEPS[0]:
            text += " The image's fine texture needed a stronger change than usual."
        return text
    if result.sturdy:
        return (
            f"Hid {message_size:,} bytes in {output} in sturdy mode, by changing "
            f"{result.values_changed:,} of its brightness values."
        )
    share = result.values_changed / carrier.spot_count
    return (
        f"Hid {message_size:,} bytes in {output} by changing {result.values_changed:,} "
        f"of its {carrier.spot_count:,} values by one ({share:.4%})."
    )


def describe(error: Exception) -> str:
    """An error's message for the user. File errors name the file and what went wrong."""
    if isinstance(error, OSError) and error.filename and error.strerror:
        return f"{error.filename}: {error.strerror}"
    return str(error)


# --- Checking images (``stego.detect``) -------------------------------------------------------


def score_text(test: Test, score: float) -> str:
    if test.unit == "percent":
        return f"{100 * score:+.1f}%"
    return f"{score:+.1f}" if test.unit == "z" else f"{score:.2f}"


def _end_text(test: Test, value: float) -> str:
    if test.unit == "percent":
        return f"{round(100 * value, 2):+g}%"
    return f"{value:+g}" if test.unit == "z" else f"{value:g}"


def untouched_text(test: Test, scale: float = 1.0) -> str:
    """The range of scores untouched photos had, such as "up to +10%"; ``scale`` times as wide for
    some small images (``Finding.scale``)."""
    low, high = test.range(scale)
    if low is None:
        return f"up to {_end_text(test, high)}"
    return f"{_end_text(test, low)} to {_end_text(test, high)}"


def verdict_text(finding: Finding) -> str:
    """The verdict, after the score and the range of untouched photos (``finding_details``)."""
    verdict = finding.verdict
    if verdict is Verdict.CANT_JUDGE:
        return f"Can't judge. {finding.reason}"
    if verdict is Verdict.NORMAL:
        return "Normal."
    if verdict is Verdict.UNUSUAL:
        return "Unusual: outside that range."
    return f"Far outside that range. {finding.test.strong_means}"


def finding_details(finding: Finding) -> str:
    """The score, the range of untouched photos and the verdict, such as "+1.5%; untouched photos
    up to +10%. Normal."."""
    if finding.score is None:
        return verdict_text(finding)
    test = finding.test
    photos = "untouched photos" if finding.scale == 1 else "untouched photos this small"
    return f"{score_text(test, finding.score)}; {photos} {untouched_text(test, finding.scale)}. {verdict_text(finding)}"


def finding_line(finding: Finding) -> str:
    """One line for a test: its name, what it looks for, and ``finding_details``."""
    return f"{finding.test.name} ({finding.test.looks_for}): {finding_details(finding)}"


def check_summary(findings: list[Finding]) -> str:
    """What the tests found, all together."""
    counts = Counter(finding.verdict for finding in findings)
    tests = f"the {len(findings)} tests"

    def how_many(verdict: Verdict) -> str:
        if len(findings) == 1:
            return "The test"
        if counts[verdict] == len(findings):
            return f"All {len(findings)} tests"
        return f"{counts[verdict]} of {tests}"

    if counts[Verdict.STRONG]:
        they = "it looks" if len(findings) == 1 else "they look"
        return f"{how_many(Verdict.STRONG)} found strong signs of the hiding {they} for."
    if counts[Verdict.UNUSUAL]:
        return f"{how_many(Verdict.UNUSUAL)} scored outside the range of untouched photos."
    if counts[Verdict.CANT_JUDGE] == len(findings):
        return "None of the tests could judge this image."
    if counts[Verdict.CANT_JUDGE]:
        return (
            f"The tests that could judge this image found nothing outside the range of untouched "
            f"photos ({counts[Verdict.CANT_JUDGE]} of {tests} couldn't)."
        )
    return "No test found anything outside the range of untouched photos."


def check_found_something(findings: list[Finding]) -> bool:
    """Whether any test scored outside the range of untouched photos."""
    return any(finding.verdict in (Verdict.UNUSUAL, Verdict.STRONG) for finding in findings)


def _move_text(test: Test, shift: float) -> str:
    if test.unit == "percent":
        return f"{100 * shift:+.1f} points"
    return f"{shift:+.1f}" if test.unit == "z" else f"{shift:+.2f}"


_WHERE = {
    Verdict.NORMAL: "within the range of untouched photos",
    Verdict.UNUSUAL: "outside the range of untouched photos",
    Verdict.STRONG: "far outside the range of untouched photos",
}


def _change_text(change: Change) -> str:
    """A sentence on what changed for one test."""
    test, before, after = change.test, change.before, change.after
    if before.score is not None and after.score is None:
        return f"{test.name} can no longer judge the result: {BRIEF.get(after.reason, after.reason)}."
    if before.score is None:
        return f"{test.name} couldn't judge the original, but scores the result {score_text(test, after.score)}."
    text = f"{test.name} moved from {score_text(test, before.score)} to {score_text(test, after.score)}"
    if after.verdict is not before.verdict:
        text += f", now {_WHERE[after.verdict]}"
    return text + "."


def result_check(changes: list[Change]) -> str:
    """What the detection tests saw change between the original and the result, before saving.
    Short, since it is shown with the other news about hiding."""
    lead = "Checked before saving:"
    notable = [change for change in changes if change.notable]
    if notable:
        return " ".join([lead, *map(_change_text, notable), "A shorter message changes the image less."])
    moved = [change for change in changes if change.shift is not None]
    if not moved:
        return f"{lead} none of the detection tests could judge this image."
    largest = max(moved, key=lambda change: abs(change.shift) / change.test.notable)
    return (
        f"{lead} the detection tests saw no notable change (the largest: {largest.test.name}, "
        f"{_move_text(largest.test, largest.shift)})."
    )
