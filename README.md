# LinuxLens

Hybrid retrieval for Unix troubleshooting questions — CS410 Fall 2026 course project.

LinuxLens searches the 47,382 questions of the BEIR CQADupStack **Unix** subset and compares three
retrieval modes on the same corpus:

| Mode | Method |
|---|---|
| `bm25` | Okapi BM25 over a command-aware tokenizer |
| `dense` | Pinned `all-MiniLM-L6-v2` sentence embeddings, exact inner-product search |
| `hybrid` | Reciprocal rank fusion (RRF) of the top 100 from each branch |

> Status (October 2026): core package, CLI and tests are in place. Retrieval tuning, the
> search service/UI, holdout evaluation and full documentation are in progress.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/linuxlens download          # pinned BEIR files from Hugging Face (~26 MB)
.venv/bin/linuxlens build-index       # BM25 + dense embeddings (~2 min on Apple MPS)
.venv/bin/linuxlens search "how to mount a usb drive" --mode all -k 5
.venv/bin/linuxlens evaluate --split dev
```

Indexes are written to `indexes/` (override with `--index-dir` or `LINUXLENS_INDEX_DIR`).
Dense embeddings are only re-encoded when the model settings or indexed text change.

## Evaluation protocol

The 1,072 judged queries are split by the project (seed 410, grouped so related queries never
cross the split) into **214 development** and **858 holdout** queries (`data/splits/`). This is a
project split of BEIR test, not an official BEIR dev set. All tuning uses dev only;
`linuxlens evaluate --split holdout` refuses to run without `--allow-holdout`, which is used once
after settings are frozen.

Documents whose body contains a "possible duplicate" notice or a link to another question are
indexed by title only (351 documents), so explicit label cues are not searchable.

## Layout

```
linuxlens/      package: data, preprocess, bm25, dense, ranking, engine, evaluate, cli
tests/          pytest unit tests (synthetic corpus, no model download)
data/splits/    fixed dev/holdout query ids and qrels
results/        evaluation reports written by `linuxlens evaluate --output`
experiments/    October pilot records (reproduced exactly by the package)
scripts/        original pilot and data-audit scripts
research/       data audit and BGE-M3 trial notes
```

## Tests

```bash
.venv/bin/python -m pytest
```

## Data and licensing

Data: [BeIR/cqadupstack](https://huggingface.co/datasets/BeIR/cqadupstack) (pinned revisions in
`linuxlens/config.py`). Corpus text is downloaded at setup time and is not redistributed in this
repository. Result links point to the original posts on unix.stackexchange.com.
