# LinuxLens architecture and implementation

This document explains how LinuxLens is built: the data it uses, what each module does, why the
main design choices were made, how the system was evaluated, and what the final results are. For
installation and usage, see the [README](../README.md).

Team: Qiqian Fu (qiqianf2, coordinator), Abuzar Hussain Mohammad (ahm7), Zixuan Ling (zling9).
Who did what is recorded in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

Contents:

1. [Overview](#1-overview)
2. [Data](#2-data)
3. [Duplicate-notice label leakage](#3-duplicate-notice-label-leakage)
4. [Modules](#4-modules)
5. [Index files](#5-index-files)
6. [Evaluation method](#6-evaluation-method)
7. [Results](#7-results)
8. [Testing](#8-testing)
9. [Known limitations](#9-known-limitations)
10. [Further reading](#10-further-reading)

## 1. Overview

LinuxLens answers one question: given a Unix or Linux problem described in a sentence, which
existing Unix & Linux Stack Exchange questions ask the same thing? It indexes the 47,382 questions
of the BEIR CQADupStack Unix subset and offers three retrieval modes over the same corpus:

| Mode | Method | Frozen settings |
|---|---|---|
| `bm25` | Okapi BM25 on a precomputed sparse weight matrix | Snowball stemming, compound splitting, no stopword removal, title ×3, k1 = 2.0, b = 1.0 |
| `dense` | Sentence embeddings, exact inner-product search | `sentence-transformers/all-MiniLM-L6-v2` at a pinned revision, 256 tokens, L2-normalized |
| `hybrid` | Fusion of the two ranked lists | Weighted RRF, rrf_k = 1, top 100 per branch, BM25 weight 0.1, dense weight 1.0 |

All three modes are served by one `SearchEngine` object, which is used unchanged by the command
line, the HTTP service, the web UI and the evaluation code. A ranking seen in the UI is therefore
the same ranking that was scored in the evaluation.

```
                       OFFLINE (linuxlens download, linuxlens build-index)

  Hugging Face, pinned revisions                 data/raw/*.parquet, test.tsv
  BeIR/cqadupstack (corpus, queries)   ------>   data/manifest.json (URL, revision, sha256)
  BeIR/cqadupstack-qrels (test.tsv)    data.py           |
                                                         | data.convert_raw
                                                         v
                                           data/processed/corpus.jsonl, queries.jsonl
                                                         |
                                                         | preprocess.search_text
                                                         | (strip duplicate notices, URLs, HTML)
                                                         v
                                          indexed text = title + "\n" + cleaned body
                                            |                                   |
                     preprocess.Tokenizer   |                                   |  dense.SentenceEncoder
                     bm25.TermCounts        v                                   v  (or dense.OllamaEncoder)
                                     bm25.BM25Index                      dense.DenseIndex
                                 sparse weight matrix                47,382 x 384 float32 matrix
                                            |                                   |
                                            +---------------+-------------------+
                                                            v
                                              indexes/  (see section 5)

                       ONLINE (one query)

                                           query text
                                               |
                            +------------------+------------------+
                            v                                     v
                    BM25Index.scores                       DenseIndex.scores
                  (tokenize, column sum)               (encode query, matrix-vector product)
                            |                                     |
                            |        ranking.top_k (ties by document id)
                            |                                     |
                            +-----------> ranking.fuse <----------+        hybrid mode only
                                               |
                                               v
                               engine.SearchEngine.rank / .search
                                               |
               +-------------------+-----------+-----------+----------------------+
               v                   v                       v                      v
        cli.py              service.py              app/streamlit_app.py     evaluate.py
   linuxlens search     GET /search, /health      in-process engine, or    data/splits/ qrels
   linuxlens evaluate   (FastAPI + uvicorn)       HTTP calls to service    metrics, bootstrap
                                                  (LINUXLENS_API_URL)             |
                                                                                  v
                                                                          results/*.json
```

The evaluation path is the right-hand branch: `evaluate.evaluate` calls `SearchEngine.rank` for
every query of a split, compares the ranked document ids with the relevance judgments in
`data/splits/`, and returns aggregate metrics, per-query metrics and the full rankings.
`linuxlens evaluate --output` writes that report to `results/`.

## 2. Data

### 2.1 Source

The corpus, queries and relevance judgments come from the BEIR maintainers' Hugging Face
datasets. Both repositories are pinned to a commit in `linuxlens/config.py`:

| Dataset | Files used | Pinned revision |
|---|---|---|
| `BeIR/cqadupstack` | `unix/corpus`, `unix/queries` (Parquet), dataset card | `e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c` |
| `BeIR/cqadupstack-qrels` | `unix/test.tsv`, dataset card | `13595a9f221256a9a21e91c8b0fed3563382b6a7` |

`linuxlens download` fetches these files and records the URL, revision, size and SHA-256 of each
one in `data/manifest.json`. Corpus text is downloaded at setup time and is not redistributed in
the repository.

The data audit (`research/data_audit.json`, produced by `scripts/audit_data.py`) reports:

- 47,382 documents. Each has an id, a title (the question title) and a text (the question body).
  No document has an empty title or body.
- 1,072 queries, all of them judged. A query is the title of another question; BEIR stores it in
  the `text` field.
- 1,693 relevance judgments, all with label 1 (binary relevance). 801 queries have exactly one
  relevant document. No query id is also a corpus id.

The task is duplicate-question retrieval: a document is relevant to a query when the community
marked the two questions as duplicates.

### 2.2 Development and holdout split

BEIR provides only a test set for this subset. To be able to tune without evaluating on the
queries we report, we split the 1,072 judged queries ourselves:

| Split | Queries | Relevant (query, document) pairs | Use |
|---|---|---|---|
| dev | 214 | 333 | All tuning, ablations and failure analysis |
| holdout | 858 | 1,360 | Scored once, after the settings were frozen |

The split is produced by `scripts/audit_data.py` with seed 410. Queries are first grouped into
connected components (queries that share a relevant document, are judged relevant to each other,
or have identical normalized text), and whole groups are assigned to one side, so related queries
can never end up on both sides. The groups are shuffled with the seed and assigned to dev until
it holds about 20% of the queries. In this dataset the audit found no such links (1,072
components of size 1), so the grouping is a safeguard rather than something that changed the
outcome. The resulting query ids and qrels are committed in `data/splits/`
(`dev_ids.json`, `dev_qrels.tsv`, `holdout_ids.json`, `holdout_qrels.tsv`).

This is a project split of the BEIR test set, not an official BEIR development set.

### 2.3 Why the holdout is locked

With 214 dev queries, a grid search can easily find settings that are good by chance (section 6.2
measures this). The holdout numbers are only an honest estimate if no decision was ever made by
looking at them. We therefore enforce the rule in code instead of relying on discipline:

- `evaluate.evaluate(..., split="holdout")` raises `PermissionError` unless `allow_holdout=True`.
  On the command line this is `--allow-holdout`; without it, `linuxlens evaluate --split holdout`
  prints an error and exits with status 1.
- The tuning scripts read dev queries only, and `scripts/analyze_failures.py` refuses holdout
  reports unless given the same flag.
- The web UI marks judged-relevant results only for dev queries and never loads holdout labels.
- A unit test (`tests/test_engine.py::test_holdout_locked`) checks the guard.

The flag was used exactly once, on November 27, 2026 (section 6.4).

## 3. Duplicate-notice label leakage

While investigating a low pilot BM25 score we found that the corpus leaks relevance labels into
the document text. The full analysis is in [`research/BM25_Tuning.md`](../research/BM25_Tuning.md);
this section summarizes it.

**The problem.** 351 documents contain a duplicate notice or a link to another question. A notice
reads

```
> **Possible Duplicate:** > <title of the linked question> <post body ...>
```

330 of these 351 documents are relevant documents, and the linked title is often the query
itself. The notice is, in effect, the relevance label written into the document.

| | dev | holdout |
|---|---|---|
| relevant (query, document) pairs | 333 | 1,360 |
| pairs whose relevant document has a notice | 69 | 261 |
| queries affected | 50 / 214 | 184 / 858 |
| notice contains the exact query text | 30 | 104 |

Any retriever that indexes the raw text is rewarded for matching the notice. Published BEIR
scores on this subset include this effect. On unsanitized text our BM25 implementation scores
about 0.26–0.27 nDCG@10 on dev, in line with the Anserini BM25 flat baseline of 0.2749 on the
full test set. **Our reported scores are leak-free, therefore lower, and not directly comparable
with published BEIR numbers.**

**The fix.** `preprocess.search_text` builds the text that is indexed for each document:

1. `has_duplicate_cue` flags a body that contains "possible duplicate" or a
   `stackexchange.com/questions/<id>` URL.
2. `strip_duplicate_notice` finds the notice header. Each quoted title runs straight into the
   next title or into the post body, with no delimiter, so the end of a title cannot be found by
   pattern alone. Instead, for each `>`-quoted title the function removes the **longest prefix
   (up to 40 words) that equals a known question title**. Known titles are all corpus titles plus
   all query texts, case- and whitespace-normalized by `normalize_title`.
3. Question URLs are removed from the remaining text.
4. If a quoted title cannot be matched (the linked question is outside the Unix subset), the
   function returns `None` and the document is indexed by its **title only**.

Each document gets a status, which `SearchEngine.build` counts and logs:

| Status | Documents | Indexed text |
|---|---|---|
| `clean` | 47,031 | title + body |
| `stripped` | 264 | title + body with the notice and URLs removed |
| `title_only` | 87 | title |

Two points about this procedure:

- Query texts are used only to decide where a quoted title ends, that is, only to *delete* text.
  Nothing from the queries is added to the index.
- The October pilot dropped the whole body of every flagged document. That removed the leak but
  made 330 relevant documents unusually hard to find. With the pilot's BM25 settings, the new
  cleaning scores 0.1398 nDCG@10 on dev against the pilot's 0.1315.

After stripping, the exact query text occurs in the indexed body of a flagged relevant document
once in dev and once in holdout, both times in the author's own sentence and not in a notice.

Result excerpts are cleaned in the same spirit: they show the post body with the duplicate notice
removed.

## 4. Modules

```
linuxlens/
  config.py      paths, pinned revisions, BM25Config / DenseConfig / HybridConfig
  data.py        download, Parquet -> JSONL conversion, loaders for corpus, queries, splits
  preprocess.py  duplicate-notice stripping, HTML removal, excerpts, Tokenizer
  bm25.py        TermCounts, BM25Index
  dense.py       Encoder protocol, SentenceEncoder, OllamaEncoder, fingerprint, DenseIndex
  ranking.py     top_k, reciprocal_rank_fusion, normalize, linear_fusion, fuse
  engine.py      SearchEngine (build, load, rank, search), SearchResult, SearchResponse
  evaluate.py    query_metrics, evaluate (with the holdout guard), paired_bootstrap
  service.py     FastAPI application factory
  cli.py         argparse entry point for the `linuxlens` command
app/streamlit_app.py   web UI
run.sh                 one-command setup and start
```

Dependencies point one way: `cli`, `service` and the UI depend on `engine`; `engine` depends on
`bm25`, `dense`, `ranking`, `preprocess` and `data`; all of them read `config`. Heavy imports
(PyTorch, Sentence Transformers, FastAPI, uvicorn) happen inside functions, so
`linuxlens --help` and the unit tests start quickly.

### 4.1 `config.py`

Holds every path and default in one place.

- **Paths.** `ROOT` is the repository root (override: `LINUXLENS_ROOT`). Below it are
  `data/raw`, `data/processed`, `data/splits`, the index directory `indexes/` (override:
  `LINUXLENS_INDEX_DIR` or the `--index-dir` option) and the model cache `models/cache`.
- **Pinned revisions** of the two datasets (section 2.1) and the URL template for result links
  (`https://unix.stackexchange.com/questions/{doc_id}`).
- **Three dataclasses** whose defaults are the frozen settings:

| Dataclass | Fields and defaults |
|---|---|
| `BM25Config` | `k1=2.0`, `b=1.0`, `stopwords=False`, `stem=True`, `split_compounds=True`, `title_weight=3` |
| `DenseConfig` | `model="sentence-transformers/all-MiniLM-L6-v2"`, `revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"`, `max_tokens=256`, `batch_size=128` |
| `HybridConfig` | `method="rrf"`, `rrf_k=1`, `depth=100`, `bm25_weight=0.1`, `dense_weight=1.0` |

`HybridConfig` rejects an unknown fusion method at construction. Each configuration is saved as
JSON next to the index it describes, so a loaded index always runs with the settings it was built
with, whatever the current defaults are.

### 4.2 `data.py`

- `download_raw(force=False)` downloads the five pinned files with `urllib`, writing to a `.part`
  file first and renaming it, so an interrupted download never leaves a truncated file that looks
  complete. Existing files are skipped unless `force` is set. It then writes
  `data/manifest.json`.
- `convert_raw()` converts the corpus and query Parquet files to JSONL with `pyarrow`.
- `load_corpus()` returns the documents in file order. This order defines the row order of both
  indexes.
- `load_queries()`, `load_split_ids(split)`, `load_qrels(split)` load queries and the project
  splits. `load_qrels` returns, for each query id, the set of relevant document ids.

All files are read and written as UTF-8 explicitly; relying on the platform default broke setup
on Windows early in the project.

### 4.3 `preprocess.py`

Text handling shared by indexing, display and querying.

- **Duplicate-notice removal**: `has_duplicate_cue`, `strip_duplicate_notice`, `search_text`
  (section 3).
- **HTML**: `strip_html` removes tags and unescapes entities.
- **Excerpts**: `snippet(text, limit=300)` flattens whitespace and cuts at a word boundary. The
  engine applies it to the post body with the duplicate notice removed.
- **`Tokenizer`**, used for BM25 on both documents and queries:
  - Lowercases, then extracts tokens with a regular expression.
  - Without `split_compounds`, the pattern keeps command and path tokens such as `/etc/fstab`,
    `apt-get`, `python3.12` or `c++` together. With `split_compounds` (the default
    configuration), tokens are maximal runs of `[a-z0-9_]`, so `/etc/fstab` becomes `etc`,
    `fstab`, as Lucene's standard analyzer would do. Splitting won on dev: a query that mentions
    `fstab` should match a document that mentions `/etc/fstab`.
  - Optional stopword removal (scikit-learn's English list). It is off by default: it did not
    help on dev, where queries are short question titles.
  - Optional Snowball English stemming through PyStemmer (a C implementation). Only purely
    alphabetic tokens are stemmed, so tokens with digits or underscores (`ext4`, `x86_64`) are
    matched literally. Stems are cached per token, which makes tokenizing the corpus fast.

### 4.4 `bm25.py`

BM25 is implemented directly on SciPy sparse matrices; there is no external search library.

**`TermCounts`** holds the raw term-frequency matrix (documents × vocabulary, CSR) and the
vocabulary. `from_texts` tokenizes each document's indexed text. *Title weighting* is done at
this stage: the indexed text already contains the title once, and with `title_weight = w` each
title term's count is increased by a further `w − 1`, so title terms count `w` times in total.
The weighted counts also enter the document length.

**`TermCounts.weights(k1, b)`** turns counts into a matrix in which each cell is the complete
BM25 contribution of one (document, term) pair:

```
weight(d, t) = idf(t) * tf(d, t) * (k1 + 1) / (tf(d, t) + k1 * (1 - b + b * len(d) / avglen))
idf(t)       = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
```

where `len(d)` is the sum of the document's (title-weighted) term counts. The result is stored in
CSC (column-oriented) form.

**`BM25Index.scores(query)`** tokenizes the query, keeps its distinct terms that are in the
vocabulary, and sums the corresponding columns. The result is a score for every document. Each
distinct query term counts once.

Design choices:

- **Precomputed weights.** All per-document arithmetic is done at build time, so a query costs
  one sparse column slice and sum. This is why BM25 answers in under a millisecond (section 7).
- **Counts kept separate from weights.** Because `TermCounts` is independent of `k1` and `b`, the
  tuning script tokenizes the corpus once per tokenizer and title weight and then re-weights for
  each (k1, b) pair, which made a 500-configuration grid practical.
- **Correctness check.** `tests/test_ranking.py::test_bm25_matches_formula` compares the matrix
  scores with a direct evaluation of the formula, and the pilot implementation was checked
  against an independent scalar implementation (`scripts/check_lexical_reference.py`).

`save` and `load` store the matrix (`bm25_matrix.npz`), the vocabulary and the configuration.

### 4.5 `dense.py`

**`Encoder` protocol.** Anything with `encode(texts) -> array` that returns one L2-normalized
float32 row per text can be used as an encoder. There are two implementations, and the tests add
a third (section 8).

**`SentenceEncoder`** wraps a Sentence Transformers model.

- The model is loaded lazily on first use, at the **pinned revision** from `DenseConfig`, with
  `trust_remote_code=False`, and with the maximum sequence length set to `max_tokens` (256).
  Longer inputs are truncated by the model's tokenizer.
- The device is chosen automatically: CUDA if available, otherwise Apple MPS, otherwise CPU.
- The Hugging Face cache is directed to `models/cache` inside the project (unless `HF_HOME` is
  already set), so the model download does not touch the user's global cache.
- Embeddings are L2-normalized, so the inner product equals cosine similarity.

**`OllamaEncoder`** obtains embeddings from a local Ollama server (`/api/embed`). It is selected
by a model name of the form `ollama:<name>` and was added for the BGE-M3 comparison (section 7.5).
It is not used by the default configuration.

- `DenseConfig.revision` holds the Ollama model digest. Before encoding, the digest of the
  locally pulled model is read from `/api/tags` and compared; a mismatch is an error. Queries are
  therefore never encoded with a different model than the index.
- Corpus-sized inputs are checkpointed: each finished batch is saved under
  `models/ollama_batches/`, keyed by model, digest, context length and batch text, so an
  interrupted run resumes where it stopped. Single queries are never cached.
- Requests bypass any system proxy, since the server is local. Malformed, non-finite or zero
  vectors are rejected. An unreachable server or missing model gives a clear error message.

`make_encoder(cfg)` picks the backend from the model name, so a saved index always loads the
encoder it was built with. `default_revision(model)` supplies the recorded MiniLM commit or the
local Ollama digest when `--revision` is not given, and refuses any other Hugging Face model
without an explicit revision: every index must be pinned.

**Fingerprint-based reuse.** Encoding the corpus is by far the slowest step of setup.
`fingerprint(cfg, texts)` is a SHA-256 over the dense configuration (model, revision, maximum
tokens, batch size) and every indexed text. It is stored in `dense_config.json` next to the
embeddings. `SearchEngine.build` recomputes the fingerprint and re-encodes only if it differs.
Consequently:

- changing BM25 or fusion settings rebuilds the index without re-encoding;
- changing the model, its revision or token limit, or anything in the text cleaning that alters
  the indexed text, invalidates the embeddings automatically. Stale vectors cannot be paired with
  new text by mistake.

**`DenseIndex`** stores the embedding matrix (47,382 × 384 for MiniLM, as a `.npy` file).
`scores(query)` encodes the query and computes one matrix–vector product, which gives the exact
inner product with every document. We use exact search and no approximate nearest-neighbour
index: at this corpus size it takes a few milliseconds, has no recall loss, and keeps results
deterministic.

### 4.6 `ranking.py`

**`top_k(scores, doc_ids, k)`** returns the indices of the `k` best documents. It partitions to
find the k-th best score, keeps every document that scores at least that much (so a tie at the
boundary cannot drop a document arbitrarily), and sorts the candidates by descending score and
then ascending document id.

**Deterministic tie-breaking** by document id is applied everywhere: in `top_k`, in RRF and in
linear fusion. Ties are common in BM25 (short documents with the same matching terms) and their
order would otherwise depend on the sorting algorithm and platform. With the tie-break, the same
index gives the same ranking on every machine, apart from floating-point near-ties in the dense
scores: when the frozen configuration was rebuilt on a second machine, BM25 rankings were
identical on 214/214 dev queries and dense and hybrid on 213/214, with one swap at ranks 93–94
(`docs/ROADMAP.md`).

**Fusion.** `fuse(sparse_scores, dense_scores, doc_ids, cfg)` takes the top `cfg.depth`
documents of each branch and combines them by one of three methods:

| Method | Formula | Uses |
|---|---|---|
| `rrf` | `score(d) = Σ_i w_i / (rrf_k + rank_i(d))`, ranks starting at 1; a document missing from a branch gets nothing from it | ranks only |
| `minmax` | `score(d) = Σ_i w_i · minmax(s_i(d))` over the union of both candidate lists | raw scores, rescaled to [0, 1] |
| `zscore` | `score(d) = Σ_i w_i · zscore(s_i(d))` over the union of both candidate lists | raw scores, standardized |

For `minmax` and `zscore`, the normalization statistics are computed on the candidate union only,
and a branch whose candidate scores are all equal contributes zero. Only the ratio of the two
weights affects the ranking.

The frozen setting is RRF with `rrf_k = 1`, BM25 weight 0.1 and dense weight 1.0. It is worth
spelling out what this does. The dense branch contributes 1/2, 1/3, 1/4, … for ranks 1, 2, 3, …,
while the BM25 branch contributes at most 0.1/2 = 0.05. The gaps between the first three dense
contributions (0.167 and 0.083) are larger than that, so the two best dense results always keep
their positions; further down, where neighbouring dense contributions are close, a good BM25 rank
can move a document up a few places. The hybrid mode is thus dense retrieval with a small lexical
adjustment, which is what the tuning showed to be the best use of BM25 on this task (section 7.4).

### 4.7 `engine.py`

`SearchEngine` owns the document ids, titles and bodies, the two indexes and the hybrid
configuration.

**`SearchEngine.build(directory, ...)`**

1. Loads the corpus and the query texts, and builds the set of known titles.
2. Calls `search_text` for every document to get the indexed text and its status (section 3).
3. Builds and saves the BM25 index.
4. Computes the dense fingerprint; loads the stored embeddings if it matches, otherwise encodes
   the corpus and saves the embeddings with the new fingerprint.
5. Writes `doc_ids.json`, `hybrid_config.json` and `build_stats.json` (document count, status
   counts, vocabulary size, timings).

The corpus, query texts and encoder can be passed in, which is how the tests build an index from
five synthetic documents.

**`SearchEngine.load(directory)`** reads the indexes and the corpus. Titles and bodies are taken
from `data/processed/corpus.jsonl` and are not duplicated in the index, so the data directory
must be present at query time. `load` verifies that the corpus ids match `doc_ids.json` in order
and raises an error otherwise, so an index cannot be used with a different corpus. A missing
index raises `FileNotFoundError` with the instruction to run `linuxlens build-index`.

**`rank(query, mode, k)`** returns document indices, scores and per-stage timings:

- `bm25` and `dense`: score all documents with the branch, then `top_k`.
- `hybrid`: score with both branches, then `fuse`. The timings report `bm25`, `dense` and
  `fusion` separately.

**`search(query, mode, k)`** wraps `rank` and returns a `SearchResponse` (query, mode, total
latency, timings, and a list of `SearchResult` with rank, document id, title, excerpt, score and
URL). `to_dict()` gives the JSON form used by the service, the UI and `linuxlens search --json`.
Scores are comparable only within one mode: BM25 scores are unbounded sums, dense scores are
cosine similarities, hybrid scores are fused values.

**`warmup()`** runs one hybrid query so that model loading is paid at start-up and not by the
first user query.

### 4.8 `evaluate.py`

- `query_metrics(ranked_ids, relevant)` computes nDCG@10, MRR@10, Recall@10 and Recall@100 for
  one query with binary relevance.
- `evaluate(engine, split, modes, depth=100, allow_holdout=False, warmup=3)` scores every query
  of a split. It contains the holdout guard (section 2.3), runs three untimed warm-up queries,
  then ranks each query to depth 100 in each mode, timing each call. It returns mean metrics and
  p50/p95 latency per mode, the per-query metrics, and the full rankings (`runs`), so that later
  analyses (bootstrap, failure analysis) need no re-run.
- `paired_bootstrap(a, b, samples=10000, seed=410)` returns the mean per-query difference and a
  95% percentile interval (section 6.3).

### 4.9 `service.py`

`create_app(engine=None, index_dir=...)` returns a FastAPI application.

- A lifespan handler loads the engine once (or uses the one passed in) and calls `warmup()`
  before the service accepts requests.
- `GET /health` returns the status, the number of indexed documents and the available modes.
- `GET /search?q=&mode=&k=` validates its parameters through FastAPI (`mode` must be `bm25`,
  `dense` or `hybrid`, default `hybrid`; `k` from 1 to 100, default 10), rejects an empty or
  whitespace-only `q` with HTTP 422, and returns `SearchResponse.to_dict()`.
- A lock lets one query run at a time, because the encoder is not guaranteed to be thread-safe.
  With queries taking around 10 ms this is not a bottleneck for a demonstration service.

FastAPI generates interactive documentation at `/docs`. `linuxlens serve` loads the engine first,
so a missing index fails immediately with a clear message, and then starts uvicorn.

### 4.10 `cli.py`

An `argparse` program with five subcommands. Each handler imports what it needs when it runs.

| Subcommand | What it does |
|---|---|
| `download` | `data.download_raw` and `data.convert_raw` |
| `build-index` | `SearchEngine.build`; every field of the three configuration dataclasses is an option, with the frozen settings as defaults |
| `search` | Loads the engine, runs one query in one mode or all three; `--snippets` prints excerpts, `--json` prints machine-readable output |
| `evaluate` | `evaluate.evaluate` on `dev` (default) or `holdout` (requires `--allow-holdout`), prints a table, optionally writes the full report with `--output` |
| `serve` | Starts the HTTP service with uvicorn |

The global option `--index-dir` goes before the subcommand. Expected errors (missing data or
index, locked holdout, invalid values, unreachable Ollama) are caught in `main`, printed as one
line and turned into exit status 1. `python -m linuxlens` is equivalent to the `linuxlens`
command.

### 4.11 `app/streamlit_app.py`

A single-page Streamlit application.

- **Controls.** A query box; in the sidebar, a mode selector (**Compare all three**, `bm25`,
  `dense`, `hybrid`; compare is the default) and a slider for the number of results per mode
  (3 to 20, default 10).
- **Two ways to search.** If `LINUXLENS_API_URL` is set, each search is an HTTP request to the
  service. Otherwise the app loads a `SearchEngine` in its own process, cached with
  `st.cache_resource` so the model and indexes load once per server process and not on every
  interaction.
- **Results.** One column per mode with the latency reported by the engine, and for each result
  the rank, the title linked to the original post, the score and the excerpt. Titles and excerpts
  are escaped so that post text containing Markdown characters is shown literally.
- **Dev relevance marks.** If the query equals a dev query (ignoring case and extra whitespace),
  the page says so, shows how many judged-relevant documents each mode retrieved, and marks those
  documents with a check mark. Only dev judgments are loaded; holdout labels are never read by
  the UI.
- **Errors.** A missing index or an unreachable service produces an explanatory message instead
  of a traceback.

`.streamlit/config.toml` turns off Streamlit's file watcher, which is not needed to run the app.

### 4.12 `run.sh`

A bash script that takes a fresh clone to a running UI. Each step is skipped when its result
already exists, so the script is safe to re-run:

1. Find the virtual environment's Python (`.venv/bin/python`, or `.venv/Scripts/python.exe` under
   Git Bash on Windows); create `.venv` if there is none.
2. Install `requirements.txt` and the package if `linuxlens` or `streamlit` cannot be imported.
3. Run `linuxlens download` if `data/processed/corpus.jsonl` is missing.
4. Run `linuxlens build-index` if the index directory has no `doc_ids.json`.
5. Start Streamlit. Extra arguments are passed on to Streamlit.

With `--service`, step 5 instead starts `linuxlens serve` in the background (port
`LINUXLENS_PORT`, default 8000), polls `/health` for up to about five minutes, starts the UI with
`LINUXLENS_API_URL` pointing at the service, and stops the service when the UI exits. If the
service process dies during start-up (for example because the port is in use), the script reports
it and exits.

### 4.13 Scripts

The scripts in `scripts/` produced the research results; they are not needed to run the system.

| Script | Purpose | Output |
|---|---|---|
| `audit_data.py` | Data audit and the dev/holdout split | `research/data_audit.json`, `data/splits/` |
| `tune_bm25.py` | BM25 grid and split-half check on dev | `results/bm25_tuning.json` |
| `tune_fusion.py` | Fusion grid, smoothing and split-half check on dev | `results/fusion_tuning.json` |
| `compare_runs.py` | Paired bootstrap for one mode across two reports (e.g. two encoders) | printed table |
| `compare_modes.py` | Paired bootstrap between modes within one report | `results/holdout_bootstrap.json` |
| `analyze_failures.py` | Failure analysis of an evaluation report | `results/failure_analysis_dev.json` |
| `try_ollama_bge.py`, `run_pilot.py`, `verify_pilot.py`, `check_lexical_reference.py`, `download_data.py` | October pilot and early trials, kept for the record | `experiments/` |

## 5. Index files

`linuxlens build-index` writes the following to `indexes/` (not committed; regenerated locally):

| File | Content |
|---|---|
| `bm25_matrix.npz` | Sparse BM25 weight matrix (documents × vocabulary) |
| `bm25_vocab.json` | Term → column number |
| `bm25_config.json` | `BM25Config` used for the build |
| `dense_embeddings.npy` | Embedding matrix, float32 |
| `dense_config.json` | `DenseConfig`, the fingerprint and the matrix shape |
| `hybrid_config.json` | `HybridConfig` used by the hybrid mode |
| `doc_ids.json` | Document ids in row order |
| `build_stats.json` | Document count, duplicate-notice status counts, vocabulary size, build timings |

Because the fusion settings are stored with the index, changing them means running `build-index`
again with the new options; the embeddings are reused, so this does not re-encode the corpus.

## 6. Evaluation method

### 6.1 Metrics

All metrics use binary relevance and are averaged over queries.

| Metric | Definition |
|---|---|
| nDCG@10 | DCG of the top 10 (gain 1 for a relevant document, discount `1/log2(rank + 1)`), divided by the DCG of an ideal ranking with `min(number of relevant documents, 10)` hits. The primary metric, as in BEIR. |
| MRR@10 | Reciprocal rank of the first relevant document in the top 10, or 0 |
| Recall@10, Recall@100 | Fraction of the query's relevant documents found in the top 10 / top 100 |
| p50 / p95 latency | Median and 95th percentile of the time for one `rank` call to depth 100: query encoding, scoring all documents and top-k selection. Model start-up and the UI are excluded. |

### 6.2 Tuning on dev with split-half checks

Every setting was chosen on the 214 dev queries. Because a grid search over a few hundred
configurations on 214 queries will find some configurations that are good by chance, both tuning
scripts include a split-half check: the dev queries are divided into two halves (seed 410), the
best configuration is chosen on one half, and it is scored on the other.

- **BM25** (`research/BM25_Tuning.md`): a configuration chosen on one half lost 0.02–0.04 nDCG@10
  on the other half. We therefore did not take the best single cell (0.2044) but an interior
  point of the region that was consistently good (0.1982).
- **Fusion** (`research/Fusion_Tuning.md`): the best single cell overfitted by 0.008–0.009, more
  than its apparent gain over dense. The script also applies a smoothed rule, the mean score of a
  cell and its grid neighbours, which is more stable.

The purpose of these checks was to keep us from reporting a tuned number that would not hold on
unseen queries.

### 6.3 Paired bootstrap

To compare two systems we use a paired bootstrap over queries (`evaluate.paired_bootstrap`): take
the per-query difference in a metric, resample the queries with replacement 10,000 times
(seed 410), and report the mean difference with the 2.5th and 97.5th percentiles of the resampled
means as a 95% interval. Pairing matters because query difficulty varies far more than the
difference between systems.

### 6.4 Freeze and single holdout run

1. **Freeze.** The configuration in section 1 was fixed and recorded in `docs/ROADMAP.md`
   (*Frozen configuration*), and the commit was tagged `freeze` on November 27, 2026. No
   retrieval code or setting had changed since November 15. Before freezing, an index rebuilt
   from that commit reused the stored embeddings (fingerprint unchanged) and reproduced the dev
   metrics in `results/dev_fusion_tuned.json` exactly.
2. **One run.** The holdout was then scored once, from the tagged commit with a clean working
   tree:

   ```bash
   linuxlens evaluate --split holdout --allow-holdout --output results/holdout_final.json
   python scripts/compare_modes.py results/holdout_final.json --output results/holdout_bootstrap.json
   ```

3. **After the freeze**, only display-level changes were allowed (for example, how result
   excerpts are shown). Ranking behaviour is unchanged.

Do not re-run the holdout evaluation to "check" the numbers; the committed files
`results/holdout_final.json` (metrics, per-query scores and all rankings) and
`results/holdout_bootstrap.json` are the record. `linuxlens evaluate --split dev` can be run
freely and should reproduce the dev table in section 7.2.

## 7. Results

### 7.1 Holdout (final)

858 holdout queries, full corpus, frozen settings, Apple M1 Max with MPS. Source:
`results/holdout_final.json`, [`research/Holdout_Results.md`](../research/Holdout_Results.md).

| Mode | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| BM25 | 0.2425 | 0.2343 | 0.3246 | 0.5228 | 0.7 | 0.9 |
| Dense (MiniLM) | 0.3688 | 0.3511 | 0.5007 | 0.7830 | 9.7 | 13.0 |
| Hybrid (RRF, BM25 weight 0.1) | **0.3707** | **0.3519** | **0.5063** | 0.7830 | 10.4 | 13.8 |

Paired bootstrap differences with 95% intervals (`results/holdout_bootstrap.json`):

| Comparison | nDCG@10 | MRR@10 | Recall@10 | Recall@100 |
|---|---|---|---|---|
| dense − BM25 | +0.126 [+0.105, +0.148] | +0.117 [+0.093, +0.141] | +0.176 [+0.146, +0.206] | +0.260 [+0.230, +0.291] |
| hybrid − dense | +0.002 [+0.000, +0.004] | +0.001 [−0.000, +0.002] | +0.006 [−0.000, +0.012] | 0.000 [−0.006, +0.006] |
| hybrid − BM25 | +0.128 [+0.107, +0.150] | +0.118 [+0.094, +0.142] | +0.182 [+0.153, +0.211] | +0.260 [+0.230, +0.290] |

Interpretation:

- **Dense retrieval is clearly better than BM25** on this task: +0.126 nDCG@10, with an interval
  far from zero. Dense finds a relevant post in the top 10 for 486 of the 858 queries, BM25 for
  318. Duplicate questions often describe the same problem in different words, which is the case
  lexical matching cannot handle (section 7.6).
- **The tuned hybrid matches dense and is not meaningfully better.** It differs from dense on
  only 35 of 858 queries (21 better, 14 worse). The nDCG@10 gain of +0.002 has an interval that
  only just excludes zero, and the intervals of the other three metrics include zero. We read
  this as no practical difference, which is what the dev tuning predicted.
- **BM25 is not useless.** It beats dense on 92 holdout queries, and it is more than ten times
  faster. This is why the UI offers a side-by-side comparison of the three modes.
- **The method ranking is the same on dev and holdout.** Absolute scores moved by 0.02–0.05
  (BM25 0.198 → 0.243, dense 0.389 → 0.369, hybrid 0.389 → 0.371), which is within the sampling
  variation expected from 214 dev queries. The components tuned hardest on dev (BM25 and fusion)
  did not lose ground on the holdout, so there is no sign that the dev choices overfitted.

### 7.2 Dev

214 dev queries, full corpus. Source: `results/dev_fusion_tuned.json`,
`results/dev_bm25_tuned.json`, `results/dev_baseline_pilot_config.json`.

| Mode | nDCG@10 | MRR@10 | Recall@10 | Recall@100 |
|---|---|---|---|---|
| BM25 (tuned) | 0.1982 | 0.1845 | 0.2794 | 0.5564 |
| Dense (MiniLM) | 0.3887 | 0.3666 | 0.5422 | 0.8009 |
| Hybrid (tuned RRF) | 0.3890 | 0.3668 | 0.5422 | 0.7994 |
| Hybrid (equal-weight RRF, before fusion tuning) | 0.3224 | 0.2894 | 0.4890 | 0.7546 |

For reference, the October pilot (plain tokenizer, k1 = 1.2, b = 0.75, title-only for flagged
documents, equal-weight RRF with rrf_k = 60) scored nDCG@10 0.1315 for BM25, 0.3807 for dense and
0.2368 for hybrid. The package reproduces these numbers when given the pilot settings.

The dev latencies in `results/dev_fusion_tuned.json` were measured on a Windows laptop with CUDA
and are not comparable with the holdout latencies above.

### 7.3 BM25 tuning

Source: [`research/BM25_Tuning.md`](../research/BM25_Tuning.md), `results/bm25_tuning.json`.

The grid had 500 configurations: 5 tokenizers × title weight {1, 2, 3, 5} × k1 {0.9, 1.2, 1.5, 2,
3} × b {0.4, 0.6, 0.75, 0.9, 1.0}. With the new text cleaning, the pilot settings score 0.1398
nDCG@10; the chosen settings score 0.1982. The consistent winners were stemming, compound
splitting, no stopword removal, a title counted 3–5 times, high `b` (0.9–1.0) and `k1` of 2–3.
Queries are short question titles, so title matches and strong length normalization help.

### 7.4 Fusion tuning

Source: [`research/Fusion_Tuning.md`](../research/Fusion_Tuning.md), `results/fusion_tuning.json`.

The grid had 432 cells over method (`rrf`, `minmax`, `zscore`), BM25 weight (0 to 1.0, with dense
weight 1.0), `rrf_k` (1 to 100, RRF only) and depth (10 to 200). Best nDCG@10 on dev for each
BM25 weight:

| BM25 weight | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.7 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| rrf | 0.3887 | 0.3891 | 0.3869 | 0.3866 | 0.3795 | 0.3762 | 0.3687 | 0.3510 |
| minmax | 0.3887 | 0.3900 | 0.3893 | 0.3848 | 0.3775 | 0.3756 | 0.3612 | 0.3388 |
| zscore | 0.3887 | 0.3895 | 0.3866 | 0.3841 | 0.3803 | 0.3779 | 0.3622 | 0.3396 |

Quality falls steadily as BM25 gets more weight. The best cell is only +0.0013 above dense alone,
while the split-half check shows 0.008–0.009 overfitting, and the smoothed rule picks BM25 weight
0 (dense alone) for all three methods. No fusion setting reliably beats dense. We chose the best
smoothed cell that still uses BM25 (RRF, BM25 weight 0.1, rrf_k 1, depth 100) so that the hybrid
mode remains a real hybrid; on dev it differs from dense by +0.0003 nDCG@10, 95% interval
[−0.0002, +0.0009]. Equal-weight RRF, our proposal-stage setting, scores 0.3224 on dev against
0.3887 for dense: a weak branch given equal weight pulls down a strong one.

### 7.5 BGE-M3 comparison

Source: [`research/BGE_Full_Corpus.md`](../research/BGE_Full_Corpus.md),
`results/dev_bge_m3_st.json`, `results/dev_bge_m3_ollama.json`, `results/fusion_tuning_bge_m3.json`.

We encoded the full corpus with BGE-M3 (1,024 dimensions, 512 tokens), a larger and newer model
than MiniLM (384 dimensions, 256 tokens), through both Sentence Transformers and Ollama.

| Encoder | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| MiniLM | 0.3887 | 0.3666 | 0.5422 | 0.8009 | 5.1 | 7.2 |
| BGE-M3, Sentence Transformers | 0.3202 | 0.3051 | 0.4204 | 0.7339 | 14.5 | 18.9 |
| BGE-M3, Ollama | 0.3218 | 0.3059 | 0.4250 | 0.7339 | 20.4 | 30.6 |

BGE-M3 is worse on dev by 0.0685 nDCG@10 (95% interval [−0.1124, −0.0256]) and slower, so MiniLM
stayed the default. The two BGE-M3 backends agree (nDCG@10 changes on 3 of 214 queries), which
confirms that the Ollama backend is a faithful implementation. Fusion helps BGE-M3 more than
MiniLM (best cell +0.0167 over BGE-M3 dense), but its best hybrid, 0.3369, is still below MiniLM
dense alone. A larger general-purpose encoder is not automatically better on a specific domain.

### 7.6 Failure analysis

Source: [`research/Failure_Analysis.md`](../research/Failure_Analysis.md),
`results/failure_analysis_dev.json`. All numbers are on dev. A rerun of the scripted counts on
holdout (December 10) is in section 5 of the same file; the main findings hold.

- **Outcomes.** A relevant post is in the top 10 of both BM25 and dense for 53 queries, of dense
  only for 73, of BM25 only for 13, and of neither for 75 (32 of which have none in either
  top 100).
- **Word overlap explains most of the gap.** Grouping the 333 relevant pairs by the share of the
  query's content words that occur in the relevant post:

  | Word overlap | Pairs | BM25 in top 10 | Dense in top 10 |
  |---|---|---|---|
  | below 1/3 | 148 | 3 (2%) | 34 (23%) |
  | 1/3 to 2/3 | 132 | 36 (27%) | 71 (54%) |
  | 2/3 or more | 53 | 33 (62%) | 44 (83%) |

- **Truncation matters less than expected.** 45 relevant posts (13.5%) exceed 256 MiniLM tokens
  (28.4% of the whole corpus does). MiniLM ranks 33% of them in the top 10 against 47% of the
  shorter ones, so passage-level encoding could help at most these 45 of 333 pairs.
- **Command-style queries do not favour BM25.** Of 87 queries that mention a command, path, flag
  or file extension, BM25 is better on 10 and dense on 42.
- **Why both fail.** We labelled the 75 queries with no relevant post in either top 10: same
  problem in different wording (45), a different question with the same answer (13), general
  against specific question (7), vague query title (5), relevant post indexed as title only (5).
- **Ceiling for fusion.** Choosing the better of BM25 and dense for each query with perfect
  knowledge gives nDCG@10 0.4258, only 0.037 above dense. Fusion has little to gain here.
- **Labels are incomplete.** In a blind check of 150 top-3 dense results, 5 of the 124 results
  not labelled relevant ask the same question as the query, and 56 more are closely related. All
  reported scores therefore somewhat underestimate what a user would experience.

## 8. Testing

Run the suite with `.venv/bin/python -m pytest` (Windows: `python -m pytest` in the activated
environment). It finishes in a few seconds and needs no data, no index, no model download and no
network, because of two fixtures in `tests/conftest.py`:

- **A synthetic corpus** of five short documents, one of which carries a
  "Possible Duplicate" notice that quotes another document's title, and one of which contains
  HTML.
- **A fake encoder**, `HashEncoder`, a bag-of-words encoder that hashes each word to one of 64
  dimensions and L2-normalizes. It satisfies the `Encoder` protocol, so the whole
  engine, service and UI can be exercised without PyTorch loading a model.

| File | What it covers |
|---|---|
| `test_preprocess.py` | Tokenizer behaviour (paths and commands kept together, compound splitting, stemming skips non-alphabetic tokens, stopwords), notice stripping with matched and unmatched titles, document statuses, URL and HTML removal, excerpt truncation |
| `test_ranking.py` | `top_k` tie-breaking by document id, RRF scores and weights, BM25 matrix scores against the formula, title weighting, BM25 save/load, the four metrics on known rankings, paired bootstrap on a constant difference, min-max and z-score normalization, linear fusion, `fuse` with zero BM25 weight reproducing dense, rejection of an unknown fusion method |
| `test_dense.py` | Backend selection by model name; the Ollama encoder against a fake Ollama server: batching and normalization, resuming from checkpoints, no caching of single queries, digest mismatch, missing model, unreachable server; default revisions; the CLI defaults keeping the MiniLM fingerprint (so a default build never re-encodes needlessly) |
| `test_engine.py` | Search in every mode, the duplicate notice not being indexed or shown in excerpts, every fusion method surviving a save/load round trip, unknown mode, embedding reuse on rebuild, rejection of a mismatched corpus, the holdout lock |
| `test_service.py` | `/health`, `/search` in every mode, default mode, an expected BM25 hit, HTTP 422 for bad requests (FastAPI `TestClient`) |
| `test_app.py` | The Streamlit page through `streamlit.testing`: empty query prompt, three columns in compare view, single-mode view, dev-query relevance marks, missing-index error |
| `test_cli.py` | `build-index --fusion` option, evaluation report written as UTF-8 |

Beyond unit tests, two end-to-end checks are recorded in `docs/ROADMAP.md`:

- **Regression against the pilot.** With the pilot settings the package reproduces the October
  pilot results exactly (`results/dev_baseline_pilot_config.json`).
- **Clean-machine install tests.** Fresh clones were installed and run by following the README on
  macOS (Apple M1 Max, Python 3.12.9) and on two Windows 11 laptops (CPU only, Python 3.14.0
  and 3.12.16): `run.sh`, `run.sh --service`, all modes in the UI, and the test suite all
  passed. First-run time was 3 min 40 s, 50 min 25 s and 7 min 34 s respectively.

## 9. Known limitations

- **Not comparable with published BEIR scores.** We remove the duplicate-notice leak
  (section 3), so our scores are lower than leaderboard numbers for this subset.
- **Incomplete relevance labels.** Unlabelled duplicates and near-duplicates exist (section 7.6),
  so all methods are underestimated to some degree.
- **The hybrid mode adds almost nothing over dense.** This is a finding, not a defect, but it
  means the hybrid mode should not be presented as an improvement.
- **Documents are truncated at 256 tokens** for the dense encoder; 28.4% of posts are longer.
  There is no passage-level indexing.
- **87 documents are searchable by title only**, because their duplicate notice could not be
  delimited.
- **Failure analysis is fuller on dev.** The scripted counts were repeated on the holdout
  rankings; the reason labels and the relevance check were done on dev only.
- **The bootstrap comparisons are not corrected for multiple testing** (four metrics per pair).
- **Exact search over in-memory matrices.** This is the right choice for 47,382 documents but
  does not scale to millions; that would need an inverted-index engine and an approximate
  nearest-neighbour index. The index is static: adding documents means rebuilding.
- **The service is a demonstration service.** It handles one query at a time, has no
  authentication, caching or rate limiting, and binds to `127.0.0.1` by default.
- **Questions only.** The corpus contains question titles and bodies, not answers. LinuxLens
  finds the existing question and links to it; it does not extract or generate an answer.
- **`run.sh` needs bash.** On Windows it runs under Git Bash or WSL; the README gives the
  equivalent manual steps for Command Prompt and PowerShell.
- **Latency figures depend on hardware** and were measured on different machines for different
  reports; compare them only within one table.

## 10. Further reading

| Document | Content |
|---|---|
| [`README.md`](../README.md) | Installation and usage |
| [`research/BM25_Tuning.md`](../research/BM25_Tuning.md) | Leakage analysis, notice stripping, BM25 grid |
| [`research/Fusion_Tuning.md`](../research/Fusion_Tuning.md) | Fusion grid, split-half and smoothing |
| [`research/BGE_Full_Corpus.md`](../research/BGE_Full_Corpus.md) | BGE-M3 against MiniLM, Ollama backend check |
| [`research/Failure_Analysis.md`](../research/Failure_Analysis.md) | Outcome counts, factors, labelled failures, relevance check |
| [`research/Holdout_Results.md`](../research/Holdout_Results.md) | Final holdout results and bootstrap intervals |
| [`docs/ROADMAP.md`](ROADMAP.md) | Plan, decisions, frozen configuration, install-test records |
| [`docs/CONTRIBUTIONS.md`](CONTRIBUTIONS.md) | Contribution log |
| `results/*.json` | Machine-readable reports behind every number in this document |
