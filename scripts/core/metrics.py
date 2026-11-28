"""Latency, ranking and concentration metrics."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def gini(counts: Sequence[float]) -> float:
    x = np.asarray(counts, dtype=float)

    if x.sum() == 0:
        return 0.0

    x = np.sort(x)
    n = len(x)
    index = np.arange(1, n + 1)

    return float((2 * (index * x).sum()) / (n * x.sum()) - (n + 1) / n)


def provider_exposure_gini(recommendations_by_user: Dict[int, List[int]],
                           item_provider: np.ndarray) -> float:
    exposure = np.zeros(int(item_provider.max()) + 1, dtype=float)

    for recommendations in recommendations_by_user.values():
        for item in recommendations:
            exposure[item_provider[item]] += 1

    return gini(exposure)


def rank_of(recommended: Sequence[int], target: int) -> Optional[int]:
    """Zero-based position of the target in the list, or None if absent."""

    try:
        return list(recommended).index(target)
    except ValueError:
        return None


def ndcg_gain(rank: Optional[int]) -> float:
    return 0.0 if rank is None else 1.0 / math.log2(rank + 2)


def reciprocal_rank(rank: Optional[int]) -> float:
    return 0.0 if rank is None else 1.0 / (rank + 1)


def hit(rank: Optional[int]) -> float:
    return 0.0 if rank is None else 1.0


def find_recovery_step(trajectory: Iterable[Tuple[int, float]],
                       pre_drift_ndcg: float) -> Optional[int]:
    """First step at which NDCG is back within tolerance of its pre-drift value."""

    threshold = C.RECOVERY_FRACTION * pre_drift_ndcg

    for step, ndcg in trajectory:
        if ndcg >= threshold:
            return step

    return None
