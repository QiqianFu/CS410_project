# BM25 tuning and duplicate-notice leakage (October 22, 2026)

All numbers are on the 214 project **development** queries. No holdout query was scored.

## 1. The low pilot BM25 score was caused by sanitisation, not the BM25 implementation

The pilot BM25 (nDCG@10 0.1315) was already verified against an independent scalar
implementation. On **unsanitised** text the same code scores about 0.26–0.27 on dev. That is
in line with Anserini's Lucene BM25 flat baseline for the full CQADupStack-unix test set,
nDCG@10 **0.2749** (R@100 0.5417)
([source](https://github.com/castorini/anserini/blob/master/docs/reproduce/from-document-collection/beir-v1.0.0-cqadupstack-unix.flat.md)).

The gap comes from the 351 documents whose body contains a duplicate notice:

| | dev | holdout |
|---|---|---|
| relevant (query, doc) pairs | 333 | 1,360 |
| pairs whose relevant doc has a notice | 69 | 261 |
| queries affected | 50 / 214 | 184 / 858 |
| notice contains the exact query text | 30 | 104 |

330 of the 351 flagged documents are relevant documents. A notice reads
`> **Possible Duplicate:** > <linked question title> <post body…>`, and the linked title is
often the query itself, so the notice *is* the relevance label. **Published BEIR BM25 and dense
scores on this subset include this leakage.** LinuxLens removes it; our numbers are therefore
not directly comparable with BEIR leaderboards and are expected to be lower.

## 2. Strip the notice, keep the body

The pilot dropped the whole body of every flagged document (title only). That removed the
leak but also made those 330 relevant documents unusually hard to find. The package now:

1. finds the `Possible Duplicate:` header;
2. for each `>`-quoted title, removes the longest prefix that matches a known question title
   (all corpus titles plus all query texts, whitespace- and case-normalised);
3. removes `stackexchange.com/questions/...` URLs;
4. falls back to title-only only when a quoted title cannot be matched (a question outside
   the Unix subset, so it cannot be any query text here).

Result: 47,031 clean, 264 stripped with body kept, 87 title-only. After stripping, the exact
query text occurs in a flagged positive's indexed body once in dev and once in holdout, both
times in the author's own sentence ("I read in: …"), not in the notice.

Query texts are used only to *delete* text, never added to the index.

## 3. BM25 grid (scripts/tune_bm25.py → results/bm25_tuning.json)

The grid covers 5 tokenizers × title weight {1,2,3,5} × k1 {0.9,1.2,1.5,2,3} × b {0.4,0.6,0.75,0.9,1.0}.

- Pilot settings with the new sanitisation: 0.1398.
- Consistent winners: Snowball stemming, splitting `/etc/fstab` → `etc fstab`, *no* stopword
  removal, title counted 3–5×, high b (0.9–1.0) and k1 2–3. Queries are short question titles,
  so title matches and strong length normalisation help.
- Best cell: 0.2044. Split-half check: a configuration picked on one half loses 0.02–0.04 on
  the other half, so the single best cell is not trusted.
- **Chosen:** stem + split, title ×3, k1 = 2.0, b = 1.0 (0.1982, R@100 0.556), an interior
  point of the good region. These are the `BM25Config` defaults.

## 4. Full dev results with the new index (results/dev_bm25_tuned.json)

| mode | nDCG@10 | MRR@10 | Recall@10 | Recall@100 |
|---|---|---|---|---|
| bm25 | 0.1982 | 0.1845 | 0.2794 | 0.5564 |
| dense (MiniLM) | 0.3887 | 0.3666 | 0.5422 | 0.8009 |
| hybrid (equal RRF) | 0.3224 | 0.2894 | 0.4890 | 0.7546 |

Equal-weight RRF still trails dense. Fusion weights and depth are tuned next.
