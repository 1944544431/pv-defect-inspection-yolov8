"""Small, dependency-free helpers shared by the entry-point scripts.

The repository started as a pile of one-off experiment scripts, each carrying
its own copy of the same helpers. New code goes here instead of being copied a
thirty-third time.
"""

from __future__ import annotations

from typing import Iterable, Iterator, List, TypeVar

T = TypeVar("T")


def batched(items: Iterable[T], size: int) -> Iterator[List[T]]:
    """Yield lists of at most ``size`` items from ``items``.

    Streaming counterpart of ``[items[i:i + size] for i in range(...)]``: it
    never holds more than ``size`` items, so it works with generators that
    would otherwise have to be materialised.

    Raises:
        ValueError: if ``size`` is not positive.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    group: List[T] = []
    for item in items:
        group.append(item)
        if len(group) >= size:
            yield group
            group = []
    if group:
        yield group
