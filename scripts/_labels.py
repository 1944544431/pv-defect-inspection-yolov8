"""Import shim so ``scripts/*.py`` can use ``common.labels``.

Scripts are launched as ``python scripts/foo.py``, which puts ``scripts/`` on
``sys.path`` and not the repository root. This module adds the root and
re-exports the helpers, so call sites read ``from _labels import ...`` in the
same way they already read ``from _safety import ...``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common.labels import (  # noqa: E402,F401
    MAX_INDIVIDUAL_WARNINGS,
    missing_label_count,
    missing_labels,
    report_missing_labels,
    reset_missing_labels,
    warn_missing_label,
)
