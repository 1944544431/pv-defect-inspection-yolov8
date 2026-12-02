"""Canonical IoU used by the entry points.

The ``experiments/`` scripts keep their own historical copies on purpose:
they are archived analyses and must not change. New code should import this
single implementation so evaluation protocols cannot drift apart.

Boxes are ``(x1, y1, x2, y2)`` in pixel coordinates.
"""

from __future__ import annotations


def box_iou(a, b) -> float:
    """Intersection over union of two axis-aligned boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0
