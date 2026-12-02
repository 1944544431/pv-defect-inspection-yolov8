"""Make swallowed exceptions visible without changing control flow.

Several one-off experiment scripts skip a malformed row, a failed path lookup
or a missing result attribute with ``except Exception: pass/continue``. Skipping
is the right behaviour for an analysis script, but doing it silently hides how
often it happened. This module records those events, prints the first few, and
writes one summary when the interpreter exits.

Behaviour is deliberately unchanged: callers keep their original ``pass`` or
``continue``. Nothing is raised and no result is altered.

    from common.errors import note_swallowed

    except Exception as exc:
        note_swallowed("my_script.bad_row", exc)
        continue
"""

from __future__ import annotations

import atexit
import sys
from collections import Counter
from typing import Dict

# One line per event is useful for the first few and pure noise afterwards.
MAX_INDIVIDUAL_WARNINGS = 3

_counts: Counter = Counter()
_samples: Dict[str, str] = {}
_reported = False


def note_swallowed(where: str, exc: BaseException) -> None:
    """Record one swallowed exception. Does not raise and does not print a lot."""
    _counts[where] += 1
    if _counts[where] <= MAX_INDIVIDUAL_WARNINGS:
        print(
            f"[WARN] swallowed in {where}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
    _samples.setdefault(where, f"{type(exc).__name__}: {exc}")


def swallowed_counts() -> Dict[str, int]:
    """Return a copy of the per-site counts."""
    return dict(_counts)


def swallowed_samples() -> Dict[str, str]:
    """Return a copy of the first exception seen at each site."""
    return dict(_samples)


def reset_swallowed() -> None:
    """Clear the record. Intended for tests and repeated runs in one process."""
    global _reported
    _counts.clear()
    _samples.clear()
    _reported = False


def report_swallowed(stream=None) -> int:
    """Print a one-line summary at exit. Returns the total number of events."""
    global _reported
    total = int(sum(_counts.values()))
    if total and not _reported:
        target = stream if stream is not None else sys.stderr
        details = ", ".join(f"{where}={n}" for where, n in sorted(_counts.items()))
        print(f"[WARN] {total} exception(s) were swallowed: {details}", file=target)
        _reported = True
    return total


atexit.register(report_swallowed)
