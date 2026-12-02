"""Make missing-label conditions stop the reader instead of biasing recall.

Most readers in this repository used to treat a missing label file as "this
image has no objects". That is a one-way bias when computing recall: the
denominator shrinks and the score can only go up. The condition is now loud:
by default ``warn_missing_label`` records it and raises ``FileNotFoundError``.

The function name and its first two arguments are unchanged, so existing call
sites keep working. Pass ``strict=False`` for a tolerant caller that only wants
the warning and the record.

    from common.labels import warn_missing_label

    if not label_path.exists():
        warn_missing_label(label_path, context=image_name)   # raises by default

A summary line is printed at interpreter exit by an ``atexit`` hook, so no
caller has to remember to report. ``report_missing_labels()`` can be called
explicitly to flush it earlier.
"""

from __future__ import annotations

import atexit
import sys
from pathlib import Path
from typing import List

# Printing one line per missing file is useful for the first few and pure noise
# for the rest: a wrong --root would otherwise emit thousands of lines.
MAX_INDIVIDUAL_WARNINGS = 10

_missing: List[str] = []
_reported = False


def warn_missing_label(label_path, context: str = "", strict: bool = True) -> None:
    """Record a missing label file and stop by default.

    ``strict=True`` (the default) raises ``FileNotFoundError`` so a missing GT
    can never silently shrink the recall denominator. ``strict=False`` keeps
    the old warning-only behaviour for callers that deliberately tolerate it.
    """
    path = str(label_path)
    _missing.append(path)
    suffix = f" [{context}]" if context else ""
    if len(_missing) <= MAX_INDIVIDUAL_WARNINGS:
        print(f"[WARN] missing label: {path}{suffix}", file=sys.stderr)
    elif len(_missing) == MAX_INDIVIDUAL_WARNINGS + 1:
        print(
            f"[WARN] more than {MAX_INDIVIDUAL_WARNINGS} missing labels; "
            "suppressing further per-file lines.",
            file=sys.stderr,
        )
    if strict:
        raise FileNotFoundError(f"Missing label file: {path}{suffix}")


def missing_labels() -> List[str]:
    """Return the paths recorded so far (a copy)."""
    return list(_missing)


def missing_label_count() -> int:
    return len(_missing)


def reset_missing_labels() -> None:
    """Clear the record. Intended for tests and repeated runs in one process."""
    global _reported
    _missing.clear()
    _reported = False


def report_missing_labels(stream=None) -> int:
    """Print a one-line summary when anything was recorded. Returns the count."""
    global _reported
    count = len(_missing)
    if count and not _reported:
        target = stream if stream is not None else sys.stderr
        print(
            f"[WARN] {count} label file(s) missing: those images contributed 0 GT, "
            "so recall denominators are smaller than the image count.",
            file=target,
        )
        _reported = True
    return count


atexit.register(report_missing_labels)
