# Full-corpus BGE-M3 comparison (November 15, 2026)

Every figure in this note comes from the 214 project **development** queries and the full
47,382-document corpus. No holdout query received a score. Results: `results/dev_bge_m3_st.json`,
`results/dev_bge_m3_ollama.json`, `results/fusion_tuning_bge_m3.json`.

**TL;DR.** BGE-M3 trails MiniLM: dense nDCG@10 0.320 vs. 0.389 (−0.068, 95% interval
[−0.112, −0.026]). Ollama's build matches the Sentence Transformers original (nDCG@10 shifts on
3 of 214 queries). MiniLM remains the default encoder. Fusion lifts BGE-M3 more (best cell
+0.017), yet its top hybrid, 0.337, still sits below MiniLM dense.

## 1. Setup

| | MiniLM (default) | BGE-M3, Sentence Transformers | BGE-M3, Ollama |
|---|---|---|---|
| `--model` | `sentence-transformers/all-MiniLM-L6-v2` | `BAAI/bge-m3` | `ollama:bge-m3` |
| revision | `1110a243…` | `5617a9f6…` | digest `79076464…` (same as the October trial) |
| max tokens | 256 | 512 | 512 |
| dimensions | 384 | 1024 | 1024 |
| corpus encoding | | 523 s | 667 s |

Ran on a Windows laptop with CUDA. BGE-M3 at batch size 32. BM25 and hybrid settings identical across all three.

```bash
linuxlens --index-dir indexes/bge_m3_st build-index --model BAAI/bge-m3 \
    --revision 5617a9f61b028005a4858fdac845db406aefb181 --max-tokens 512 --batch-size 32
linuxlens --index-dir indexes/bge_m3_ollama build-index --model ollama:bge-m3 --max-tokens 512 --batch-size 32
linuxlens --index-dir indexes/bge_m3_st evaluate --split dev --output results/dev_bge_m3_st.json
python scripts/compare_runs.py results/dev_fusion_tuned.json results/dev_bge_m3_st.json
python scripts/tune_fusion.py --index-dir indexes/bge_m3_st --output results/fusion_tuning_bge_m3.json
```

## 2. Dense retrieval

| encoder | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| MiniLM | 0.3887 | 0.3666 | 0.5422 | 0.8009 | 5.1 | 7.2 |
| BGE-M3, Sentence Transformers | 0.3202 | 0.3051 | 0.4204 | 0.7339 | 14.5 | 18.9 |
| BGE-M3, Ollama | 0.3218 | 0.3059 | 0.4250 | 0.7339 | 20.4 | 30.6 |

Paired bootstrap for nDCG@10 (`scripts/compare_runs.py`):

| comparison | difference | 95% interval |
|---|---|---|
| BGE-M3 (Sentence Transformers) − MiniLM | −0.0685 | [−0.1124, −0.0256] |
| BGE-M3 (Ollama) − MiniLM | −0.0669 | [−0.1108, −0.0239] |
| Ollama − Sentence Transformers | +0.0017 | [+0.0000, +0.0047] |

## 3. Fusion on the BGE-M3 index

Uses the 432-cell grid from `research/Fusion_Tuning.md` (run on the BGE-M3 Sentence Transformers
index). Best nDCG@10 by BM25 weight:

| BM25 weight | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.7 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| rrf | 0.3202 | 0.3247 | 0.3221 | 0.3218 | 0.3202 | 0.3178 | 0.3143 | 0.3030 |
| minmax | 0.3202 | 0.3297 | 0.3312 | 0.3359 | 0.3343 | 0.3235 | 0.3104 | 0.2934 |
| zscore | 0.3202 | 0.3326 | 0.3369 | 0.3340 | 0.3305 | 0.3287 | 0.3177 | 0.2965 |

Of 432 cells, 91 beat BGE-M3 dense (15 do with MiniLM). The best one: `zscore`, BM25 weight 0.2,
depth 200. nDCG@10 sits at 0.3369, which is +0.0167 over BGE-M3 dense, 95% interval
[+0.0001, +0.0344]. Split-half: the cell picked on half A runs +0.015 above dense on half B;
those picked on half B land between −0.002 and +0.003 of dense on half A.
