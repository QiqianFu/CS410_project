# Failure analysis on dev (November 15, 2026)

Every number in sections 1 to 4 is from the 214 project **development** queries, run with the tuned settings
(`results/dev_fusion_tuned.json`; equal-weight RRF from `results/dev_bm25_tuned.json`). We did not
include a holdout query there. The holdout check, done after the freeze, is in section 5. Script:
`scripts/analyze_failures.py` (output `results/failure_analysis_dev.json`).

**TL;DR.** Dense surfaces a relevant post within the top 10 on 126 queries; BM25 does so on 66, and
on 75 neither one does. Most of the gap tracks back to word overlap between the query and the
relevant post. At overlap below one-third, BM25 retrieves 2% of relevant posts versus 23% for dense.
Post length and command-style queries barely shift the outcome. If you pick whichever of BM25 or
dense ranks better per query, the gain is at most 0.037 nDCG@10. A relevance audit over 150 top-3
results turned up 5 unlabeled results that restate the query's question.

## 1. Outcomes

Post rank (first relevant):

| | queries |
|---|---|
| both in top 10 | 53 |
| dense only | 73 |
| BM25 only | 13 |
| neither | 75 (32 with none in either top 100) |

Compared to dense, equal-weight RRF lifts nDCG@10 on 37 queries, cutting it on 69. Of those 37, BM25
still gets a relevant post into the top 10 for 26; for 59 of the 69 it does not. Tuned RRF shifts 7
queries (4 up, 3 down). Taking the better of BM25 and dense per query gives nDCG@10 0.4258 (dense
0.3887).

## 2. Factors

333 (query, relevant post) pairs. Per pair: share of the query's content words found in the relevant
post, and how many of those posts land in the top 10:

| word overlap | pairs | BM25 | dense |
|---|---|---|---|
| below 1/3 | 148 | 3 (2%) | 34 (23%) |
| 1/3 to 2/3 | 132 | 36 (27%) | 71 (54%) |
| 2/3 or more | 53 | 33 (62%) | 44 (83%) |

- Length: 45 relevant posts (13.5%) run past 256 MiniLM tokens (corpus: 28.4%). MiniLM ranks 15 of
  them in the top 10 (33%); the 288 shorter posts yield 134 (47%). BGE-M3, at 512 tokens, ranks 19
  of the 45 in the top 10.
- 87 command-style queries (keyword rule: command name, path, flag or file extension): BM25 better
  on 10, dense on 42. The remaining 127: 13 and 54.
- 20 pairs have a title-only relevant post (duplicate-notice fallback). BM25 placed 1 of those posts
  in the top 10, MiniLM placed 5.
- BM25-only wins share a few distinctive words with the relevant post, once a shared typo
  ("complied").

## 3. Reading the failures

Reason labels. 75 queries have no relevant post in either top 10. Based on the query title, relevant
post (title and opening), top-3 results:

| reason | none in top 100 | rank 11–100 | total |
|---|---|---|---|
| same problem, different wording | 13 | 32 | 45 |
| different question, same answer | 7 | 6 | 13 |
| general vs. specific question | 5 | 2 | 7 |
| vague query title | 4 | 1 | 5 |
| relevant post indexed as title only | 3 | 2 | 5 |

Examples (query → relevant post):

- Wording: "How to know my server's time offset?" → "NTP tool for showing deviance to a certain server"
- Same answer: "What is the appropriate kernel for the i7-4770K CPU?" → "Why can't I install Debian amd64 in VirtualBox?"
- Vague title: "Terminal data flows" → "Bash history with timestamps"

Relevance check: top-3 dense results from 50 sampled queries (seed 410), graded without seeing the
labels, as same question, closely related, or other.

| | by labels | same question | same or closely related |
|---|---|---|---|
| relevant results (of 150) | 26 | 23 | 87 |
| queries with one in the top 3 (of 50) | 25 | 21 | 46 |
| first result relevant (of 50) | 17 | 14 | 39 |

All 26 labeled results scored same question (18) or closely related (8). On labels the sample is
easier than dev overall (86 of 214 queries have a labeled post in the top 3).

Labels and grades were made twice, the second time without the first
(`research/failure_labels_dev.tsv`, `research/relevance_check_dev.tsv`). The two passes agree on 65
of 75 labels and 128 of 150 grades; no grade differs by more than one step. Label disagreements
were settled by re-reading. A result counts in a column only when both passes put it there.

## 4. Implications

- Fusion: per-query best of BM25 and dense clears dense by 0.037 nDCG@10. That is the ceiling for
  choosing one of the two per query; the best fusion cell in `research/Fusion_Tuning.md` is +0.0013.
- Applying passage-level encoding to long posts reaches at most 45 of the 333 relevant posts.
- Command-style queries gain no BM25 benefit.
- Scores from the labels miss some matches. 5 of 124 unlabeled results in the check ask the same
  question as the query, and 56 more are closely related.

## 5. Holdout check (December 10, 2026)

The scripted parts of sections 1 and 2, rerun on the 858 holdout queries after the freeze
(`results/holdout_final.json` → `results/failure_analysis_holdout.json`). The reason labels and
the relevance check were not repeated.

| | dev | holdout |
|---|---|---|
| queries | 214 | 858 |
| both in top 10 / dense only / BM25 only / neither | 53 / 73 / 13 / 75 | 278 / 208 / 40 / 332 |
| word overlap below 1/3: BM25, dense in top 10 | 2%, 23% | 2%, 22% |
| word overlap 1/3 to 2/3: BM25, dense in top 10 | 27%, 54% | 25%, 49% |
| word overlap 2/3 or more: BM25, dense in top 10 | 62%, 83% | 73%, 73% |
| relevant posts over 256 tokens | 13.5% | 16.7% |
| dense in top 10: posts over 256 tokens, shorter posts | 33%, 47% | 34%, 44% |
| title-only relevant posts in top 10: BM25, dense | 1 of 20, 5 of 20 | 10 of 65, 30 of 65 |
| command-style queries where BM25 is better | 10 of 87 | 37 of 304 |
| other queries where BM25 is better | 13 of 127 | 55 of 554 |
| best of BM25 and dense per query, over dense | +0.037 | +0.042 |

The dev findings hold. Low word overlap separates hits from misses, dense finds long posts less
often than short ones, command-style queries show no BM25 advantage, and the per-query best of the
two stays close to dense. Two things differ: at high overlap BM25 matches dense on holdout, and
title-only posts are not harder for dense there (46% in the top 10, against 42% for all relevant
posts).
