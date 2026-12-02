"""Import shim: lets an ``experiments/`` file reach the repository's ``common`` package.

Experiment scripts run as ``python experiments/foo.py``, which puts
``experiments/`` on ``sys.path`` and not the repository root. Same pattern as
``scripts/_imageio.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common.imageio import imread_unicode, imwrite_unicode  # noqa: E402,F401
