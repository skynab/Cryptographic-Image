"""Reporting how far along hiding is, for the progress line and the window's progress bar.

A report is a function that takes the share of the work done so far, from 0 to 1. Long steps take
a report for their own part of the work (``part``), and say how far along they are within it.
The shares of each part come from timing the steps on large photos; they are a guide, not exact.
"""

from __future__ import annotations

from collections.abc import Callable

Report = Callable[[float], None]


def nothing(share: float) -> None:
    """A report that goes nowhere."""


def part(report: Report | None, start: float, stop: float) -> Report:
    """A report for the part of the work from share ``start`` to ``stop`` of the whole."""
    if report is None or report is nothing:
        return nothing
    return lambda share: report(start + (stop - start) * min(max(share, 0.0), 1.0))
