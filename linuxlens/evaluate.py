"""Ranking metrics and split-level evaluation with a guard against touching the holdout."""
from __future__ import annotations

import math
import time

import numpy as np

from . import data

CUTOFF = 10
METRICS = ("nDCG@10", "MRR@10", "Recall@10", "Recall@100")


def query_metrics(ranked_ids: list[str], relevant: set[str]) -> dict[str, float]:
    """Binary-relevance metrics for one ranked list (ids in rank order)."""
    hits = [int(d in relevant) for d in ranked_ids[:CUTOFF]]
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), CUTOFF)))
    mrr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    recall100 = len(relevant.intersection(ranked_ids[:100])) / len(relevant)
    return {
        "nDCG@10": dcg / idcg if idcg else 0.0,
        "MRR@10": mrr,
        "Recall@10": sum(hits) / len(relevant),
        "Recall@100": recall100,
    }


def evaluate(engine, split: str = "dev", modes=("bm25", "dense", "hybrid"), depth: int = 100,
             allow_holdout: bool = False, warmup: int = 3, log=print) -> dict:
    """Score every query in a split. Returns aggregate metrics, latencies and per-query rows.

    Holdout scoring must be requested explicitly: model choices are made on dev only.
    """
    if split == "holdout" and not allow_holdout:
        raise PermissionError("Holdout evaluation is locked until settings are frozen; "
                              "pass --allow-holdout (CLI) or allow_holdout=True.")
    queries = data.load_queries()
    qrels = data.load_qrels(split)
    qids = sorted(data.load_split_ids(split))
    qids = [q for q in qids if q in qrels]

    for q in qids[:warmup]:  # excluded from timings: first calls pay model/kernel start-up
        for mode in modes:
            engine.rank(queries[q], mode, depth)

    per_query = []
    latencies: dict[str, list[float]] = {m: [] for m in modes}
    runs: dict[str, dict[str, list[str]]] = {m: {} for m in modes}
    for n, qid in enumerate(qids):
        row = {"query_id": qid, "query": queries[qid]}
        for mode in modes:
            start = time.perf_counter()
            order, _, _ = engine.rank(queries[qid], mode, depth)
            latencies[mode].append((time.perf_counter() - start) * 1000)
            ranked = [str(engine.doc_ids[i]) for i in order]
            runs[mode][qid] = ranked
            row[mode] = query_metrics(ranked, qrels[qid])
        per_query.append(row)
        if log and n % 100 == 0:
            log(f"  evaluated {n}/{len(qids)} {split} queries")

    summary = {}
    for mode in modes:
        summary[mode] = {m: float(np.mean([r[mode][m] for r in per_query])) for m in METRICS}
        summary[mode]["p50_ms"] = float(np.percentile(latencies[mode], 50))
        summary[mode]["p95_ms"] = float(np.percentile(latencies[mode], 95))
    return {"split": split, "n_queries": len(qids), "depth": depth, "metrics": summary,
            "per_query": per_query, "runs": runs}


def paired_bootstrap(a: list[float], b: list[float], samples: int = 10000, seed: int = 410) -> dict:
    """Mean of (b - a) with a 95% percentile bootstrap interval over queries."""
    diff = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(samples, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_diff": float(diff.mean()), "ci95": [float(lo), float(hi)], "samples": samples}
