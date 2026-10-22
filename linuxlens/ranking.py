"""Deterministic top-k selection and reciprocal rank fusion."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def top_k(scores: np.ndarray, doc_ids: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores; ties are broken by ascending document id."""
    k = min(k, len(scores))
    if k < len(scores):
        # Partition first, then make the boundary tie-safe by keeping every doc that
        # scores at least the k-th best value.
        threshold = np.partition(scores, -k)[-k]
        candidates = np.flatnonzero(scores >= threshold)
    else:
        candidates = np.arange(len(scores))
    order = np.lexsort((doc_ids[candidates], -scores[candidates]))
    return candidates[order][:k]


def reciprocal_rank_fusion(rankings: list[np.ndarray], doc_ids: np.ndarray, k: int = 60,
                           weights: list[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fuse ranked index lists: score(d) = sum_i w_i / (k + rank_i(d)).

    Returns (indices, fused_scores) sorted by score, ties broken by document id.
    """
    weights = weights or [1.0] * len(rankings)
    fused: dict[int, float] = defaultdict(float)
    for w, order in zip(weights, rankings):
        for rank, idx in enumerate(order, start=1):
            fused[int(idx)] += w / (k + rank)
    ordered = sorted(fused, key=lambda i: (-fused[i], doc_ids[i]))
    return np.array(ordered, dtype=np.int64), np.array([fused[i] for i in ordered])
