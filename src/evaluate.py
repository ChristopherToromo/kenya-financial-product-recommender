"""Step 6 - Offline evaluation by leave-one-out: hide one product each adult holds and check
whether the recommender puts it back near the top."""
from __future__ import annotations

import numpy as np

from src import config


def ranks(scores, B, hidden) -> np.ndarray:
    """1-based rank of the hidden product among the recommendable products the adult does not hold."""
    from src.recommenders import recommendable

    s = np.where((np.asarray(B) > 0) | ~recommendable()[None, :], -np.inf, scores)
    target = s[np.arange(len(s)), hidden]
    # ties count against the model (pessimistic), so constant scores do not look good
    return 1 + (s > target[:, None]).sum(axis=1) + ((s == target[:, None]).sum(axis=1) - 1)


def metrics(r, weights=None, k=config.K) -> dict:
    r = np.asarray(r, dtype=float)
    w = np.ones_like(r) if weights is None else np.asarray(weights, dtype=float)
    avg = lambda x: float(np.average(x, weights=w))
    return {
        "hit_rate@1": round(avg(r <= 1), 4),
        f"hit_rate@{k}": round(avg(r <= k), 4),
        f"ndcg@{k}": round(avg(np.where(r <= k, 1 / np.log2(r + 1), 0.0)), 4),
        "mrr": round(avg(1 / r), 4),
        "n": int(len(r)),
    }
