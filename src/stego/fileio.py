"""Writing results so that a failure never leaves a half-written file or damages an existing one."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from os import PathLike
from pathlib import Path


@contextmanager
def scratch_file(next_to: str | PathLike) -> Iterator[Path]:
    """A temporary file in the same folder as ``next_to``, deleted afterwards.

    Kept in the same folder (not the system temp folder) so no copy of the image is left in a
    second place, and named after the target so a leftover doesn't point to this tool.
    """
    target = Path(next_to)
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(handle)
    try:
        yield Path(name)
    finally:
        Path(name).unlink(missing_ok=True)


def write_atomically(path: str | PathLike, data: bytes) -> None:
    """Replace ``path`` with ``data`` in one step: readers see the old file or the new one, never a mix."""
    with scratch_file(path) as scratch:
        scratch.write_bytes(data)
        os.replace(scratch, path)
