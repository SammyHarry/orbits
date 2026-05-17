"""Small helpers for batching local scorecard work."""

from __future__ import annotations

import math
from typing import Iterable, TypeVar

T = TypeVar("T")


def auto_batch_size(total_items: int, workers: int, *, batches_per_worker: int = 4) -> int:
    if total_items <= 0:
        return 1
    if workers <= 1:
        return total_items
    target_batches = max(1, workers * max(1, batches_per_worker))
    return max(1, math.ceil(total_items / target_batches))


def batches(items: Iterable[T], batch_size: int) -> list[list[T]]:
    values = list(items)
    size = max(1, int(batch_size))
    return [values[index : index + size] for index in range(0, len(values), size)]
