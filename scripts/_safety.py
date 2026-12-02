"""Shared guard for scripts that create, overwrite or delete a directory.

Every destructive dataset script in this repository used to call
``shutil.rmtree(out)`` (or write into ``out``) without checking whether ``out``
is actually the input dataset, its parent, or a drive root.  A single mistyped
``--output`` could therefore destroy the only copy of the data.

These helpers are intentionally dependency-free and raise ``SystemExit`` with a
human-readable message, so a CLI run stops before touching the filesystem.

Usage (scripts are normally executed directly, so ``sys.path[0]`` is this
folder):

    from _safety import check_output_path, safe_rmtree

    safe_rmtree(out, root)          # validates, then deletes if it exists
    check_output_path(out, root)    # validates only
"""

from __future__ import annotations

import shutil
from pathlib import Path


def _as_path(value) -> Path:
    return Path(value).expanduser().resolve()


def check_output_path(out, *inputs, what: str = "output") -> Path:
    """Refuse an output location that could destroy or pollute an input.

    Args:
        out: directory that will be written to or deleted.
        *inputs: source directories/files that must survive the operation.
        what: label used in the error message.

    Returns:
        The resolved output path.

    Raises:
        SystemExit: when the location is unsafe.
    """
    out = _as_path(out)

    if len(out.parts) <= 2:
        raise SystemExit(f"Refusing to use a drive or top-level directory as {what}: {out}")

    home = Path.home().resolve()
    if out == home or out.parent == home:
        raise SystemExit(f"Refusing to use a home or desktop-level directory as {what}: {out}")

    for raw in inputs:
        src = _as_path(raw)
        if out == src:
            raise SystemExit(f"Refusing to use the input as {what}: {out}")
        if src in out.parents:
            raise SystemExit(f"Refusing to put {what} inside the input: {out}")
        if out in src.parents:
            raise SystemExit(f"Refusing to use a parent of the input as {what}: {out}")

    return out


def safe_rmtree(path, *inputs, what: str = "output") -> Path:
    """Validate ``path``, then delete it recursively when it exists.

    Validation always runs, even when the directory does not exist yet, so a
    bad ``--output`` fails immediately instead of after a long build.
    """
    path = check_output_path(path, *inputs, what=what)
    if not path.exists():
        return path
    if not path.is_dir():
        raise SystemExit(f"{what} exists and is not a directory: {path}")
    shutil.rmtree(path)
    return path
