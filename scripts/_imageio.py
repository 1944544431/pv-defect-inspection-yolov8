"""Import shim: lets a ``scripts/`` file reach the repository's ``common`` package.

Scripts run as ``python scripts/foo.py``, which puts ``scripts/`` on
``sys.path`` and not the repository root. Same pattern as ``_safety.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common.imageio import imread_unicode, imwrite_unicode  # noqa: E402,F401
