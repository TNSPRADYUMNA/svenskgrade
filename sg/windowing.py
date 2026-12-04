"""Backend-independent complete text windows and score aggregation."""

import math


def chunks(ids, size, overlap):
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid window size or overlap")
    if not ids:
        return [[]]
    result = []
    for start in range(0, len(ids), size - overlap):
        result.append(ids[start : start + size])
        if start + size >= len(ids):
            break
    return result


def aggregate(values, minimum_weight=0.25):
    if (
        not values
        or not 0 <= minimum_weight <= 1
        or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)
    ):
        raise ValueError("Invalid window predictions")
    return float(
        (1 - minimum_weight) * sum(values) / len(values) + minimum_weight * min(values)
    )
