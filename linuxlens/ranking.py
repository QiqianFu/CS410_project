"""Deterministic top-k selection and hybrid fusion (reciprocal rank or normalized score)."""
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



def normalize(scores: np.ndarray, method: str) -> np.ndarray:
    """Rescale one branch's candidate scores: "minmax" to [0, 1], or "zscore".

    Constant input (no spread) maps to zeros, so that branch adds nothing.
    """
    x = np.asarray(scores, dtype=np.float64)
    if method == "minmax":
        span = x.max() - x.min()
        return (x - x.min()) / span if span > 0 else np.zeros_like(x)
    if method == "zscore":
        sd = x.std()
        return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)
    raise ValueError(f"unknown normalization {method!r}; expected 'minmax' or 'zscore'")


def linear_fusion(candidates: np.ndarray, branch_scores: list[np.ndarray], doc_ids: np.ndarray,
                  weights: list[float] | None = None, method: str = "minmax") -> tuple[np.ndarray, np.ndarray]:
    """Fuse raw scores on a fixed candidate set: score(d) = sum_i w_i * norm(s_i(d)).

    `branch_scores[i]` holds branch i's raw score for each entry of `candidates`.
    Normalization statistics are computed on the candidates only.
    Returns (indices, fused_scores) sorted by score, ties broken by document id.
    """
    candidates = np.asarray(candidates, dtype=np.int64)
    weights = weights or [1.0] * len(branch_scores)
    fused = np.zeros(len(candidates))
    for w, s in zip(weights, branch_scores):
        fused += w * normalize(s, method)
    order = np.lexsort((doc_ids[candidates], -fused))
    return candidates[order], fused[order]


def fuse(sparse_scores: np.ndarray, dense_scores: np.ndarray, doc_ids: np.ndarray,
         cfg) -> tuple[np.ndarray, np.ndarray]:
    """Hybrid ranking from full per-document BM25 and dense score arrays (`cfg`: HybridConfig).

    Each branch contributes its top `cfg.depth` documents. RRF uses only their ranks; the
    "minmax" and "zscore" methods rescale raw scores on the union of both candidate lists.
    """
    sparse_order = top_k(sparse_scores, doc_ids, cfg.depth)
    dense_order = top_k(dense_scores, doc_ids, cfg.depth)
    weights = [cfg.bm25_weight, cfg.dense_weight]
    if cfg.method == "rrf":
        return reciprocal_rank_fusion([sparse_order, dense_order], doc_ids, k=cfg.rrf_k, weights=weights)
    candidates = np.union1d(sparse_order, dense_order)
    return linear_fusion(candidates, [sparse_scores[candidates], dense_scores[candidates]], doc_ids, weights, cfg.method)