"""Image read/write that survives non-ASCII paths.

``cv2.imread`` / ``cv2.imwrite`` hand the path to the OS as an ANSI string on
Windows, so a Chinese folder name silently returns ``None`` (read) or ``False``
(write) instead of raising. Encoding through ``np.fromfile`` / ``tofile`` keeps
the path in Unicode and goes through the same codecs, so the bytes written are
identical to ``cv2.imwrite`` for the same image and extension.

Both helpers mirror the OpenCV return convention on purpose: ``None`` and
``False`` on failure, never an exception. Call sites already check for those.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np


def imread_unicode(path, flags: int = cv2.IMREAD_COLOR):
    """Read an image even when ``path`` contains non-ASCII characters.

    Returns the decoded image, or ``None`` if the file is missing, empty or
    not a decodable image -- same contract as ``cv2.imread``.
    """
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, flags)


def imwrite_unicode(path, image, params: Optional[Sequence[int]] = None) -> bool:
    """Write an image even when ``path`` contains non-ASCII characters.

    Returns ``True`` on success, ``False`` on failure -- same contract as
    ``cv2.imwrite``. The format comes from the file extension, which is why a
    path without one is rejected rather than silently written as PNG.
    """
    path = Path(path)
    extension = path.suffix.lower()
    if not extension:
        return False
    try:
        if params:
            ok, encoded = cv2.imencode(extension, image, list(params))
        else:
            ok, encoded = cv2.imencode(extension, image)
    except cv2.error:
        return False
    if not ok:
        return False
    try:
        encoded.tofile(str(path))
    except OSError:
        return False
    return True
