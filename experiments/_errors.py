"""Import shim so ``experiments/*.py`` can use ``common.errors``.

Experiments are launched as ``python experiments/foo.py``, which puts
``experiments/`` on ``sys.path`` and not the repository root. This module adds
the root and re-exports the helper, matching the ``scripts/_labels.py`` pattern.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common.errors import (  # noqa: E402,F401
    MAX_INDIVIDUAL_WARNINGS,
    note_swallowed,
    report_swallowed,
    reset_swallowed,
    swallowed_counts,
    swallowed_samples,
)
