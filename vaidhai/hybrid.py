"""Reciprocal rank fusion of sparse and dense lists (k = 60, no tuned weights)."""
from __future__ import annotations

from . import config


def rrf(*ranked_lists, k: int = config.RRF_K, top: int = config.POOL_SIZE):
    score = {}
    for lst in ranked_lists:
        for rank, (i, _) in enumerate(lst, start=1):
            score[i] = score.get(i, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda x: -x[1])[:top]
