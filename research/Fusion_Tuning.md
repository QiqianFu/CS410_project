# Fusion tuning (October 30, 2026)

All numbers are on the 214 project **development** queries. No holdout query was scored.
Script: `scripts/tune_fusion.py`. Results: `results/fusion_tuning.json`, `results/dev_fusion_tuned.json`.

**TL;DR.** No fusion setting reliably beats dense alone. The best of 432 cells is +0.0013 nDCG@10
over dense, while split-half checks show 0.008–0.009 overfitting. Hybrid now uses RRF with BM25
weight 0.1, rrf_k 1, depth 100: nDCG@10 0.3890, dense 0.3887, equal-weight RRF 0.3224.

## 1. Grid

| parameter | values |
|---|---|
| method | `rrf`, `minmax`, `zscore` |
| `bm25_weight` | 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0 (`dense_weight` 1.0) |
| `rrf_k` (RRF only) | 1, 5, 10, 20, 30, 60, 100 |
| `depth` | 10, 20, 30, 50, 100, 200 |

`minmax` and `zscore` add the normalized raw scores of both branches over the union of each
branch's top `depth`. 432 cells in total.

## 2. Results

Best nDCG@10 per BM25 weight (over `rrf_k` and `depth`):

| BM25 weight | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.7 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| rrf | 0.3887 | 0.3891 | 0.3869 | 0.3866 | 0.3795 | 0.3762 | 0.3687 | 0.3510 |
| minmax | 0.3887 | 0.3900 | 0.3893 | 0.3848 | 0.3775 | 0.3756 | 0.3612 | 0.3388 |
| zscore | 0.3887 | 0.3895 | 0.3866 | 0.3841 | 0.3803 | 0.3779 | 0.3622 | 0.3396 |

Split-half check (seed-410 halves, as in BM25 tuning):

| rule | chosen on A, scored on B | chosen on B, scored on A |
|---|---|---|
| best single cell | 0.3940 → 0.3860 | 0.3911 → 0.3822 |
| smoothed | 0.3911 → 0.3872 | 0.3909 → 0.3871 |
| dense alone | 0.3908 | 0.3866 |

Smoothed rule: mean nDCG@10 of a cell and its one-step grid neighbours. It picks BM25 weight 0
(dense alone) for all three methods.

## 3. Chosen setting

RRF, `bm25_weight` 0.1, `dense_weight` 1.0, `rrf_k` 1, depth 100: the best smoothed cell with a
nonzero BM25 weight.

| mode | nDCG@10 | MRR@10 | Recall@10 | Recall@100 |
|---|---|---|---|---|
| bm25 | 0.1982 | 0.1845 | 0.2794 | 0.5564 |
| dense | 0.3887 | 0.3666 | 0.5422 | 0.8009 |
| hybrid (tuned RRF) | 0.3890 | 0.3668 | 0.5422 | 0.7994 |
| hybrid (equal RRF, before) | 0.3224 | 0.2894 | 0.4890 | 0.7546 |

Paired bootstrap, tuned hybrid minus dense: nDCG@10 +0.0003, 95% interval [−0.0002, +0.0009].
