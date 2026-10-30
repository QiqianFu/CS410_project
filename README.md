# LinuxLens

Hybrid retrieval for Unix troubleshooting questions — CS410 Fall 2026 course project.

LinuxLens searches the 47,382 questions of the BEIR CQADupStack **Unix** subset and compares three
retrieval modes on the same corpus:

| Mode | Method |
|---|---|
| `bm25` | Okapi BM25 with Snowball stemming and title weighting (tuned on dev) |
| `dense` | Pinned `all-MiniLM-L6-v2` sentence embeddings, exact inner-product search |
| `hybrid` | Weighted RRF of the top 100 from each branch (BM25 weight 0.1, rrf_k 1, tuned on dev) |

> Status (October 2026): core package, CLI, tests, BM25 and fusion tuning are done. The search
> service/UI, holdout evaluation and full documentation are in progress.
> **Team members: start with [`docs/ROADMAP.md`](docs/ROADMAP.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).**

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

**Duplicate-notice leakage.** 351 posts start with a "Possible Duplicate: > <title>" notice, and
330 of them are relevant documents whose notice often quotes the query itself. LinuxLens strips
these notices (and question URLs) before indexing, keeping the rest of the body; 87 notices that
cannot be delimited fall back to title-only. Scores are therefore lower than, and not directly
comparable with, published BEIR numbers. See `research/BM25_Tuning.md`.

## Layout

```
linuxlens/      package: data, preprocess, bm25, dense, ranking, engine, evaluate, cli
tests/          pytest unit tests (synthetic corpus, no model download)
data/splits/    fixed dev/holdout query ids and qrels
results/        evaluation reports written by `linuxlens evaluate --output`
experiments/    October pilot records (reproduced exactly by the package)
scripts/        pilot, data-audit and dev tuning scripts
research/       data audit, BM25 and fusion tuning, leakage analysis, BGE-M3 trial, proposal-stage notes
docs/           roadmap (plan, deadlines, decisions, open tasks) and contribution log
deliverables/   submitted proposal text, progress report draft, design notes
```

## Tests

```bash
.venv/bin/python -m pytest
```

## Data and licensing

Data: [BeIR/cqadupstack](https://huggingface.co/datasets/BeIR/cqadupstack) (pinned revisions in
`linuxlens/config.py`). Corpus text is downloaded at setup time and is not redistributed in this
repository. Result links point to the original posts on unix.stackexchange.com.
