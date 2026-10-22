"""Dev-only BM25 tuning: tokenizer ablation, title weighting and a k1/b grid.

Never reads holdout queries. Also reports a split-half check: settings chosen on one half of
dev are scored on the other half, to show how much the grid search overfits 214 queries.

Usage: .venv/bin/python scripts/tune_bm25.py [--output results/bm25_tuning.json]
"""
import argparse
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np

from linuxlens import data
from linuxlens.bm25 import BM25Index, TermCounts
from linuxlens.config import BM25Config
from linuxlens.evaluate import query_metrics
from linuxlens.preprocess import Tokenizer, normalize_title, search_text
from linuxlens.ranking import top_k

# name: (stopwords, stem, split_compounds)
TOKENIZERS = {
    "plain": (False, False, False),
    "stem": (False, True, False),
    "stop+stem": (True, True, False),
    "stem+split": (False, True, True),
    "stop+stem+split": (True, True, True),
}
TITLE_WEIGHTS = (1, 2, 3, 5)
K1 = (0.9, 1.2, 1.5, 2.0, 3.0)
B = (0.4, 0.6, 0.75, 0.9, 1.0)


def score_config(index, doc_ids, queries, qrels, qids):
    rows = {}
    for qid in qids:
        order = top_k(index.scores(queries[qid]), doc_ids, 100)
        rows[qid] = query_metrics([str(doc_ids[i]) for i in order], qrels[qid])
    return rows


def mean(rows, qids, metric="nDCG@10"):
    return float(np.mean([rows[q][metric] for q in qids]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/bm25_tuning.json")
    args = parser.parse_args()

    corpus = data.load_corpus()
    queries = data.load_queries()
    # Same sanitisation as the engine: strip duplicate notices by matching quoted titles.
    known = {normalize_title(d["title"]) for d in corpus} | {normalize_title(t) for t in queries.values()}
    texts = [search_text(d, known)[0] for d in corpus]
    titles = [d["title"] for d in corpus]
    doc_ids = np.array([d["_id"] for d in corpus])
    qrels = data.load_qrels("dev")
    qids = sorted(q for q in data.load_split_ids("dev") if q in qrels)

    shuffled = qids[:]
    random.Random(410).shuffle(shuffled)
    half_a, half_b = sorted(shuffled[: len(qids) // 2]), sorted(shuffled[len(qids) // 2:])

    results = []
    for (tok_name, (stop, stem, split)), tw in itertools.product(TOKENIZERS.items(), TITLE_WEIGHTS):
        start = time.perf_counter()
        counts = TermCounts.from_texts(texts, Tokenizer(stop, stem, split), titles, tw)
        for k1, b in itertools.product(K1, B):
            cfg = BM25Config(k1=k1, b=b, stopwords=stop, stem=stem, split_compounds=split, title_weight=tw)
            rows = score_config(BM25Index.from_counts(counts, cfg), doc_ids, queries, qrels, qids)
            results.append({
                "tokenizer": tok_name, "config": cfg.to_dict(),
                "nDCG@10": mean(rows, qids), "MRR@10": mean(rows, qids, "MRR@10"),
                "Recall@10": mean(rows, qids, "Recall@10"), "Recall@100": mean(rows, qids, "Recall@100"),
                "nDCG@10_half_a": mean(rows, half_a), "nDCG@10_half_b": mean(rows, half_b),
            })
        best = max((r for r in results if r["tokenizer"] == tok_name and r["config"]["title_weight"] == tw),
                   key=lambda r: r["nDCG@10"])
        print(f"{tok_name:<10} title x{tw}: best nDCG@10 {best['nDCG@10']:.4f} "
              f"(k1={best['config']['k1']}, b={best['config']['b']})  [{time.perf_counter() - start:.0f}s]",
              flush=True)

    best_a = max(results, key=lambda r: r["nDCG@10_half_a"])
    best_b = max(results, key=lambda r: r["nDCG@10_half_b"])
    split_half = {
        "chosen_on_a": best_a["config"], "a_score": best_a["nDCG@10_half_a"], "scored_on_b": best_a["nDCG@10_half_b"],
        "best_possible_on_b": best_b["nDCG@10_half_b"],
        "chosen_on_b": best_b["config"], "b_score": best_b["nDCG@10_half_b"], "scored_on_a": best_b["nDCG@10_half_a"],
        "best_possible_on_a": best_a["nDCG@10_half_a"],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "scope": f"{len(qids)} dev queries only; holdout untouched",
        "grid": {"tokenizers": list(TOKENIZERS), "title_weights": TITLE_WEIGHTS, "k1": K1, "b": B},
        "split_half": split_half, "results": sorted(results, key=lambda r: -r["nDCG@10"]),
    }, indent=2))
    pilot = next(r for r in results if r["tokenizer"] == "plain" and r["config"]["title_weight"] == 1
                 and r["config"]["k1"] == 1.2 and r["config"]["b"] == 0.75)
    print(f"\nPilot settings with new sanitisation: nDCG@10 {pilot['nDCG@10']:.4f}")
    print("Top 10 configurations:")
    for r in sorted(results, key=lambda r: -r["nDCG@10"])[:10]:
        print(f"  {r['nDCG@10']:.4f}  R@100 {r['Recall@100']:.4f}  {r['tokenizer']:<16} {r['config']}")
    print("\nSplit-half check:", json.dumps(split_half, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
