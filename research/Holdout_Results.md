# Holdout results (November 27, 2026)

The final evaluation runs on the 858 project **holdout** queries over the full 47,382-document
corpus. All settings were frozen beforehand (`docs/ROADMAP.md`, *Frozen configuration*, git tag
`freeze`) and the holdout set was scored **once**, from the tagged commit with a clean working tree:

```bash
linuxlens evaluate --split holdout --allow-holdout --output results/holdout_final.json
python scripts/compare_modes.py results/holdout_final.json --output results/holdout_bootstrap.json
```

Every setting was chosen on the 214 dev queries only. Hardware: Apple M1 Max, MPS.

## 1. Main results

| mode | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| BM25 | 0.2425 | 0.2343 | 0.3246 | 0.5228 | 0.7 | 0.9 |
| Dense (MiniLM) | 0.3688 | 0.3511 | 0.5007 | 0.7830 | 9.7 | 13.0 |
| Hybrid (RRF, BM25 weight 0.1) | **0.3707** | **0.3519** | **0.5063** | 0.7830 | 10.4 | 13.8 |

Latency covers one query at a time: query encoding, scoring all documents and top-k selection.
It leaves out model start-up and the UI.

## 2. Paired bootstrap (10,000 resamples over queries, seed 410)

| comparison | nDCG@10 | MRR@10 | Recall@10 | Recall@100 |
|---|---|---|---|---|
| dense − BM25 | +0.126 [+0.105, +0.148] | +0.117 [+0.093, +0.141] | +0.176 [+0.146, +0.206] | +0.260 [+0.230, +0.291] |
| hybrid − dense | +0.002 [+0.000, +0.004] | +0.001 [−0.000, +0.002] | +0.006 [−0.000, +0.012] | 0.000 [−0.006, +0.006] |
| hybrid − BM25 | +0.128 [+0.107, +0.150] | +0.118 [+0.094, +0.142] | +0.182 [+0.153, +0.211] | +0.260 [+0.230, +0.290] |

Full numbers: `results/holdout_bootstrap.json`.

## 3. What the holdout confirms

- **Dense retrieval is clearly better than BM25.** It gains +0.126 nDCG@10 and finds a relevant
  post in the top 10 for 486 of 858 queries, against 318 for BM25. That matches the dev finding:
  duplicate questions often share few words (`research/Failure_Analysis.md`).
- **Tuned fusion matches dense and is not meaningfully better.** Hybrid differs from dense on
  only 35 of 858 queries (21 better, 14 worse). Its nDCG@10 gain of +0.002 has an interval that
  only just excludes zero, and the other three metrics include zero. That is the outcome dev
  predicted (`research/Fusion_Tuning.md`). With BM25 weighted at 0.1, the hybrid mode is dense
  retrieval plus a small lexical tie-breaker.
- **BM25 still wins on some queries.** It beats dense on 92 holdout queries, so the
  side-by-side comparison in the UI stays useful even though fusion adds little on average.

## 4. Dev vs. holdout

| mode | dev nDCG@10 | holdout nDCG@10 |
|---|---|---|
| BM25 | 0.198 | 0.243 |
| Dense | 0.389 | 0.369 |
| Hybrid | 0.389 | 0.371 |

The ranking of methods is the same on both splits. Absolute scores move by 0.02–0.05: BM25 is
higher on holdout and dense a little lower. Given 214 dev queries, shifts of that size are within
the sampling variation we expected (`research/BM25_Tuning.md` split-half checks). They do not
suggest the dev choices overfit, since the methods tuned hardest on dev (BM25 and fusion) did not
lose ground.

## 5. Caveats

- Scores are leak-free. Duplicate notices are stripped before indexing, so they are lower than
  published BEIR numbers for this subset and cannot be compared directly.
- Relevance labels are incomplete: the dev relevance check found unlabeled results that ask the
  same question. All methods are therefore somewhat underestimated.
- The four comparisons per pair are not corrected for multiple testing; the hybrid − dense
  intervals should be read as "no practical difference".
