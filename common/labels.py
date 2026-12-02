"""Make missing-label conditions visible without changing reader behaviour.

Most readers in this repository treat a missing label file as "this image has
no objects". That is a one-way bias when computing recall: the denominator
shrinks and the score can only go up. Until every reader raises, this module
makes the condition loud and countable.

Behaviour is deliberately unchanged: callers still return an empty list, they
just also record the fact.

    from common.labels import warn_missing_label

    if not label_path.exists():
        warn_missing_label(label_path, context=image_name)
        return []                      # unchanged on purpose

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


def warn_missing_label(label_path, context: str = "") -> None:
    """Record a missing label file and print it (first few only).

    Callers keep their existing behaviour, usually returning an empty list.
    """
    path = str(label_path)
    _missing.append(path)
    if len(_missing) <= MAX_INDIVIDUAL_WARNINGS:
        suffix = f" [{context}]" if context else ""
        print(f"[WARN] missing label, treated as empty: {path}{suffix}", file=sys.stderr)
    elif len(_missing) == MAX_INDIVIDUAL_WARNINGS + 1:
        print(
            f"[WARN] more than {MAX_INDIVIDUAL_WARNINGS} missing labels; "
            "suppressing further per-file lines.",
            file=sys.stderr,
        )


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
