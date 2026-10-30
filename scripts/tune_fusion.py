"""Dev-only fusion tuning: RRF weight, rrf_k and depth, plus score-normalized linear fusion.

Never reads holdout queries. Both branch scores for every dev query are computed once from
the built index (`linuxlens build-index`); every configuration is then ranked with
`linuxlens.ranking.fuse`, the same function the search engine uses.

Like scripts/tune_bm25.py it reports a split-half check. To avoid picking a lucky single
cell, it also scores each cell by the mean nDCG@10 of the cell and its one-step grid
neighbours (same method) and recommends the cell with the best smoothed score.

Usage: .venv/bin/python scripts/tune_fusion.py [--index-dir indexes] [--output results/fusion_tuning.json]
"""
import argparse
import itertools
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from linuxlens import config, data
from linuxlens.config import HybridConfig
from linuxlens.engine import SearchEngine
from linuxlens.evaluate import METRICS, paired_bootstrap, query_metrics
from linuxlens.ranking import fuse, top_k

# dense_weight stays at 1.0: scaling both weights together does not change any ranking.
BM25_WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
RRF_K = (1, 5, 10, 20, 30, 60, 100)
DEPTHS = (10, 20, 30, 50, 100, 200)
LINEAR = ("minmax", "zscore")
EVAL_DEPTH = 100  # same cutoff as `linuxlens evaluate`
HALF_FIELDS = ("nDCG@10", "nDCG@10_half_a", "nDCG@10_half_b")


def grid():
    for w, k, d in itertools.product(BM25_WEIGHTS, RRF_K, DEPTHS):
        yield HybridConfig(method="rrf", rrf_k=k, depth=d, bm25_weight=w, dense_weight=1.0)
    for m, w, d in itertools.product(LINEAR, BM25_WEIGHTS, DEPTHS):
        yield HybridConfig(method=m, depth=d, bm25_weight=w, dense_weight=1.0)


def key(cfg):
    return (cfg.method, cfg.bm25_weight, cfg.rrf_k if cfg.method == "rrf" else None, cfg.depth)


def neighbours(cfg):
    """Grid cells one step away along a single axis, same fusion method."""
    axes = [("bm25_weight", BM25_WEIGHTS), ("depth", DEPTHS)]
    if cfg.method == "rrf":
        axes.append(("rrf_k", RRF_K))
    for field, values in axes:
        i = values.index(getattr(cfg, field))
        for j in (i - 1, i + 1):
            if 0 <= j < len(values):
                yield key(replace(cfg, **{field: values[j]}))


def mean(rows, qids, metric="nDCG@10"):
    return float(np.mean([rows[q][metric] for q in qids]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", default=str(config.INDEX_DIR))
    parser.add_argument("--output", default="results/fusion_tuning.json")
    args = parser.parse_args()

    engine = SearchEngine.load(Path(args.index_dir))
    doc_ids = engine.doc_ids
    queries = data.load_queries()
    qrels = data.load_qrels("dev")
    qids = sorted(q for q in data.load_split_ids("dev") if q in qrels)
    shuffled = qids[:]
    random.Random(410).shuffle(shuffled)  # same halves as scripts/tune_bm25.py
    half_a, half_b = sorted(shuffled[: len(qids) // 2]), sorted(shuffled[len(qids) // 2:])

    start = time.perf_counter()
    cache = {q: (engine.bm25.scores(queries[q]), engine.dense.scores(queries[q])) for q in qids}
    print(f"Scored {len(qids)} dev queries with both branches in {time.perf_counter() - start:.0f}s", flush=True)

    def score(ranker):
        return {q: query_metrics([str(doc_ids[i]) for i in ranker(q)[:EVAL_DEPTH]], qrels[q]) for q in qids}

    references = {
        "bm25": score(lambda q: top_k(cache[q][0], doc_ids, EVAL_DEPTH)),
        "dense": score(lambda q: top_k(cache[q][1], doc_ids, EVAL_DEPTH)),
    }

    results, rows_by_key = [], {}
    start = time.perf_counter()
    for cfg in grid():
        rows = score(lambda q: fuse(*cache[q], doc_ids, cfg)[0])
        rows_by_key[key(cfg)] = rows
        results.append({
            "config": cfg.to_dict(),
            **{m: mean(rows, qids, m) for m in METRICS},
            "nDCG@10_half_a": mean(rows, half_a), "nDCG@10_half_b": mean(rows, half_b),
        })
    print(f"Scored {len(results)} fusion configurations in {time.perf_counter() - start:.0f}s", flush=True)

    # Sanity checks. With bm25_weight 0 and depth 100 every method must return dense alone.
    for method in config.FUSION_METHODS:
        rows = rows_by_key[(method, 0.0, 60 if method == "rrf" else None, 100)]
        assert rows == references["dense"], f"{method} with bm25_weight 0 does not reproduce dense"
    current = HybridConfig(method="rrf", rrf_k=60, depth=100, bm25_weight=1.0, dense_weight=1.0)
    current_ndcg = mean(rows_by_key[key(current)], qids)

    by_key = {key(HybridConfig(**r["config"])): r for r in results}
    for r in results:
        near = [by_key[k] for k in neighbours(HybridConfig(**r["config"]))]
        for field in HALF_FIELDS:
            r[f"{field}_smoothed"] = float(np.mean([r[field], *(n[field] for n in near)]))

    def pick(field, pool=results):
        return max(pool, key=lambda r: r[field])

    split_half = {}
    for rule, suffix in (("best_cell", ""), ("smoothed", "_smoothed")):
        a, b = pick("nDCG@10_half_a" + suffix), pick("nDCG@10_half_b" + suffix)
        split_half[rule] = {
            "chosen_on_a": a["config"], "a_score": a["nDCG@10_half_a"], "scored_on_b": a["nDCG@10_half_b"],
            "best_possible_on_b": pick("nDCG@10_half_b")["nDCG@10_half_b"],
            "chosen_on_b": b["config"], "b_score": b["nDCG@10_half_b"], "scored_on_a": b["nDCG@10_half_a"],
            "best_possible_on_a": pick("nDCG@10_half_a")["nDCG@10_half_a"],
        }

    dense_ndcg = [references["dense"][q]["nDCG@10"] for q in qids]
    recommended = {}
    for method in config.FUSION_METHODS:
        r = pick("nDCG@10_smoothed", [x for x in results if x["config"]["method"] == method])
        rows = rows_by_key[key(HybridConfig(**r["config"]))]
        recommended[method] = {
            "config": r["config"], "nDCG@10": r["nDCG@10"], "nDCG@10_smoothed": r["nDCG@10_smoothed"],
            "minus_dense": paired_bootstrap(dense_ndcg, [rows[q]["nDCG@10"] for q in qids]),
        }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "scope": f"{len(qids)} dev queries only; holdout untouched",
        "index": {"bm25": engine.bm25.cfg.to_dict(), "dense": engine.dense.cfg.to_dict()},
        "grid": {"bm25_weight": BM25_WEIGHTS, "dense_weight": 1.0, "rrf_k": RRF_K, "depth": DEPTHS,
                 "methods": config.FUSION_METHODS, "eval_depth": EVAL_DEPTH},
        "selection_rule": "highest nDCG@10 averaged over the cell and its one-step neighbours "
                          "along each grid axis (same method)",
        "references": {name: {m: mean(rows, qids, m) for m in METRICS} for name, rows in references.items()},
        "current_default_rrf_nDCG@10": current_ndcg,
        "recommended": recommended,
        "split_half": split_half,
        "results": sorted(results, key=lambda r: -r["nDCG@10"]),
    }, indent=2))

    print(f"\nReferences: bm25 {mean(references['bm25'], qids):.4f}  dense {mean(references['dense'], qids):.4f}  "
          f"current equal-weight RRF {current_ndcg:.4f}")
    print("Top 10 cells by nDCG@10:")
    for r in sorted(results, key=lambda r: -r["nDCG@10"])[:10]:
        print(f"  {r['nDCG@10']:.4f}  smoothed {r['nDCG@10_smoothed']:.4f}  R@100 {r['Recall@100']:.4f}  {r['config']}")
    print("Recommended per method (best smoothed score), paired bootstrap vs dense:")
    for method, rec in recommended.items():
        ci = rec["minus_dense"]["ci95"]
        print(f"  {method:<7} nDCG@10 {rec['nDCG@10']:.4f}  diff {rec['minus_dense']['mean_diff']:+.4f} "
              f"[{ci[0]:+.4f}, {ci[1]:+.4f}]  {rec['config']}")
    print("\nSplit-half check:", json.dumps(split_half, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
