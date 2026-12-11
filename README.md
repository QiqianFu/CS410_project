# LinuxLens

Hybrid retrieval for Unix troubleshooting questions — CS410 Fall 2026 course project.

LinuxLens searches the 47,382 questions of the BEIR CQADupStack **Unix** subset and compares three
retrieval modes on the same corpus:

Tutorial video: https://mediaspace.illinois.edu/media/t/1_hax0cjaw 

| Mode | Method |
|---|---|
| `bm25` | Okapi BM25 with Snowball stemming and title weighting (tuned on dev) |
| `dense` | Pinned `all-MiniLM-L6-v2` sentence embeddings, exact inner-product search |
| `hybrid` | Weighted RRF of the top 100 from each branch (BM25 weight 0.1, rrf_k 1, tuned on dev) |

> Status (December 2026): the project is complete. The retrieval settings were frozen on
> November 27 (git tag `freeze`), the holdout set was evaluated once, and the results are in the
> [Results](#results) section below.

**Documentation**

- This README is the usage guide: installation, the CLI, the search service and the web UI.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) is the implementation document: data, modules,
  design choices, evaluation method, results, testing and known limitations.
- [`research/`](research/) holds the detailed experiment notes, and
  [`docs/ROADMAP.md`](docs/ROADMAP.md) the plan, decisions and frozen configuration.

Team: Qiqian Fu (qiqianf2, coordinator), Abuzar Hussain Mohammad (ahm7), Zixuan Ling (zling9).
Contribution log: [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md).

## Requirements

- **Python 3.10 or newer** on your `PATH`. We tested 3.12 on macOS and 3.14 on Windows 11.
- **About 2 GB of free disk space** for the virtual environment (PyTorch is most of it), the
  embedding model, the data and the indexes.
- **Internet access on the first run**, to install the packages and to download the dataset
  (~26 MB) and the embedding model from Hugging Face.
- No GPU is needed. Apple Silicon (MPS) is used automatically. An NVIDIA GPU (CUDA) is used only
  if the installed PyTorch build supports it: on Windows, `pip install -r requirements.txt`
  installs the CPU-only build, so the index is built on CPU. A GPU makes the one-time index
  build much faster.
- No account, API key or paid service is needed.

### How long the first run takes

The first run installs PyTorch, downloads the data and model, and then **encodes all 47,382
documents with the embedding model**. This last step is the long one. It happens once.

| Machine | First run, total (install + data + index) | Later runs |
|---|---|---|
| Apple M1 Max, GPU via MPS | about 4 minutes (3 min 40 s) | start in 7 s |
| Windows 11 laptop, CPU only | about 50 minutes (50 min 25 s) | start in 10 s |
| Windows 11 laptop (Intel Core Ultra 9 275HX), CPU only | about 8 minutes (7 min 34 s) | not timed |

These are our measured clean-install times (see the WP9 table in
[`docs/ROADMAP.md`](docs/ROADMAP.md)). The macOS run installed most packages from a local pip
cache, so allow a few more minutes for package downloads on a machine without one.

**On a CPU-only machine the index build can take most of an hour. It has not hung.**
While it runs you will see `Encoding 47,382 documents with sentence-transformers/all-MiniLM-L6-v2`
followed by a `Batches` progress bar that advances slowly. Let it finish; if you interrupt it,
run the same command again (the encoding then starts over). When it is done it prints
`Index written to ...`, and every later start reuses the stored embeddings and takes seconds.

## Quick start

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/linuxlens download          # pinned BEIR files from Hugging Face (~26 MB)
.venv/bin/linuxlens build-index       # BM25 + dense embeddings (~2 min on Apple MPS; much longer on CPU, see above)
.venv/bin/linuxlens search "how to mount a usb drive" --mode all -k 5
.venv/bin/linuxlens evaluate --split dev
```

Indexes are written to `indexes/`. To use another directory, set `LINUXLENS_INDEX_DIR` or put
`--index-dir DIR` **before** the subcommand (`linuxlens --index-dir DIR build-index`).
Dense embeddings are only re-encoded when the model settings or indexed text change.

**Windows (Command Prompt)**

```bash
py -3 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
pip install -e .
linuxlens download                    # pinned BEIR files from Hugging Face (~26 MB)
linuxlens build-index                 # BM25 + dense embeddings (slower on CPU than on Apple MPS; see "How long the first run takes")
linuxlens search "how to mount a usb drive" --mode all -k 5
linuxlens evaluate --split dev
```

Activation lasts only for the current terminal, so activate again in any new one. In PowerShell the activate line is
`.venv\Scripts\Activate.ps1`, and in Git Bash it is `source .venv/Scripts/activate`. If `linuxlens`
is not recognized, run `python -m linuxlens ...` instead.

### What you should see

`search --mode all` prints three ranked lists (`bm25`, `dense`, `hybrid`), each with its latency
and, per result, the score, the title and the link to the original post. `evaluate --split dev`
scores the 214 development queries, which takes seconds once the index exists, and should print
these metrics (latency columns vary by machine):

```
dev split, 214 queries
mode         nDCG@10      MRR@10   Recall@10  Recall@100
bm25          0.1982      0.1845      0.2794      0.5564
dense         0.3887      0.3666      0.5422      0.8009
hybrid        0.3890      0.3668      0.5422      0.7994
```

### Command reference

| Command | Purpose | Main options |
|---|---|---|
| `linuxlens download` | Download the pinned BEIR files and convert them to JSONL in `data/` | `--force` re-downloads existing files |
| `linuxlens build-index` | Build the BM25 and dense indexes | The defaults are the frozen settings; `linuxlens build-index --help` lists the BM25, encoder and fusion options |
| `linuxlens search "QUERY"` | Run one query | `--mode bm25\|dense\|hybrid\|all` (default `hybrid`), `-k N` (default 10), `--snippets` prints an excerpt under each result, `--json` prints JSON |
| `linuxlens evaluate` | Score a query split against the relevance judgments | `--split dev` (default), `--mode` (default `all`), `--output FILE.json` writes metrics, per-query scores and rankings |
| `linuxlens serve` | Start the HTTP search service | `--host` (default `127.0.0.1`), `--port` (default 8000) |

Every command accepts `--help`. Use `evaluate` with `--split dev`; the holdout split is locked
(see [Evaluation protocol](#evaluation-protocol)).

## Web UI and search service

### One-command start

```bash
./run.sh
```

Then open <http://localhost:8501>. The script is safe to re-run: it creates `.venv` if missing,
installs the requirements, downloads the data, builds the index if `indexes/` is empty, and starts
the Streamlit app. Requirements: Python 3.10+ on your `PATH` (`python3` or `python`). The first run
downloads PyTorch and builds the index: about 4 minutes on an Apple M1 Max, 8 to 50 minutes on a
CPU-only laptop (see [How long the first run takes](#how-long-the-first-run-takes)). The terminal
shows `Building indexes ...` and an encoding progress bar during the long step; the browser page
is not available until it finishes. Later runs start in seconds. Stop the app with Ctrl+C.

To run the full architecture (UI backed by the HTTP search service), use:

```bash
./run.sh --service
```

This starts `linuxlens serve` in the background (port 8000, or `LINUXLENS_PORT`), waits until
`/health` answers, starts the UI with `LINUXLENS_API_URL` pointing at it, and stops the service when
you quit the UI. Plain `./run.sh` skips the service and loads the engine inside the UI process.

On Windows, run it from Git Bash or WSL (`bash run.sh`). Without bash, do the Quick start steps
above and then:

```bash
python -m streamlit run app/streamlit_app.py
```

The UI has a query box, a mode selector (`bm25`, `dense`, `hybrid`) and a **Compare all three** view
that shows the three result lists side by side. Each result shows the title (linked to
unix.stackexchange.com), an excerpt of the post body (with any "Possible Duplicate" notice
removed), the score, and the per-mode latency. The sidebar slider sets the number of results per
mode (3 to 20). If the query text exactly matches a **dev** query (ignoring case and extra spaces),
the page says so and marks documents that are judged relevant with a ✅. Holdout labels are never
loaded by the UI.

### Search service (HTTP API)

```bash
linuxlens serve                       # http://127.0.0.1:8000  (--host, --port to change)
curl "http://127.0.0.1:8000/search?q=mount+usb+drive&mode=hybrid&k=5"
curl http://127.0.0.1:8000/health
```

| Endpoint | Description |
|---|---|
| `GET /search?q=&mode=&k=` | `mode` is `bm25`, `dense` or `hybrid` (default `hybrid`); `k` is 1–100 (default 10). Returns the ranked results with title, snippet, score, URL and latency as JSON. Invalid input returns HTTP 422. |
| `GET /health` | Service status, number of indexed documents and the available modes. |

These commands assume an activated environment; on macOS/Linux without one, use
`.venv/bin/linuxlens serve`. Stop the service with Ctrl+C. Interactive API docs are served at
<http://127.0.0.1:8000/docs>. The engine and model load once at startup. By default the UI loads the engine itself and does not need the service; to make the UI
call a running service instead, set `LINUXLENS_API_URL=http://127.0.0.1:8000` before starting it.

## Evaluation protocol

The 1,072 judged queries are split by the project (seed 410, grouped so related queries never
cross the split) into **214 development** and **858 holdout** queries (`data/splits/`). This is a
project split of BEIR test, not an official BEIR dev set. All tuning uses dev only;
`linuxlens evaluate --split holdout` refuses to run without `--allow-holdout`, which was used
once, after the settings were frozen (November 27, git tag `freeze`). **Please do not re-run the
holdout evaluation**; its committed output is `results/holdout_final.json`. To check the software,
use `linuxlens evaluate --split dev`.

**Duplicate-notice leakage.** 351 posts start with a "Possible Duplicate: > <title>" notice, and
330 of them are relevant documents whose notice often quotes the query itself. LinuxLens strips
these notices (and question URLs) before indexing, keeping the rest of the body; 87 notices that
cannot be delimited fall back to title-only. Scores are therefore lower than, and not directly
comparable with, published BEIR numbers. See `research/BM25_Tuning.md`.

## Results

Final evaluation on the 858 holdout queries over the full corpus, with the frozen settings, run
once (Apple M1 Max, MPS; `results/holdout_final.json`):

| Mode | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | p50 latency | p95 latency |
|---|---|---|---|---|---|---|
| `bm25` | 0.2425 | 0.2343 | 0.3246 | 0.5228 | 0.7 ms | 0.9 ms |
| `dense` | 0.3688 | 0.3511 | 0.5007 | 0.7830 | 9.7 ms | 13.0 ms |
| `hybrid` | **0.3707** | **0.3519** | **0.5063** | 0.7830 | 10.4 ms | 13.8 ms |

Dense retrieval is clearly better than BM25 on this duplicate-question task: +0.126 nDCG@10, with
a 95% paired-bootstrap interval of [+0.105, +0.148]. Duplicate questions often share few words,
which lexical matching cannot bridge. The tuned hybrid matches dense but is not meaningfully
better (+0.002 nDCG@10, interval [+0.000, +0.004]; it changes the result on only 35 of 858
queries), as the dev tuning had predicted. BM25 is more than ten times faster and still beats
dense on 92 queries, which is why the UI shows the three modes side by side.

Details: [`research/Holdout_Results.md`](research/Holdout_Results.md) (holdout tables and
bootstrap intervals) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#7-results) (dev results,
BM25 and fusion tuning, the BGE-M3 comparison and the failure analysis).

## Layout

```
linuxlens/        package: config, data, preprocess, bm25, dense, ranking, engine, evaluate, service, cli
app/              Streamlit web UI (streamlit_app.py)
run.sh            one-command start for the web UI (--service also starts the search service)
tests/            pytest tests (synthetic corpus and fake encoder, no data or model download)
data/             manifest.json (source URLs, revisions, checksums) and splits/ (fixed dev/holdout query ids and qrels)
results/          evaluation reports (`linuxlens evaluate --output`), tuning grids, holdout results and bootstrap
research/         experiment notes: data audit, leakage and BM25 tuning, fusion tuning, BGE-M3 comparison,
                  failure analysis, holdout results
docs/             ARCHITECTURE.md (implementation), ROADMAP.md (plan, decisions, frozen configuration),
                  CONTRIBUTIONS.md (contribution log)
scripts/          data audit, dev tuning, run comparison (bootstrap), failure analysis and pilot scripts
experiments/      October pilot records (reproduced exactly by the package)
deliverables/     submitted proposal text, progress report, tutorial slides, script and demo
requirements.txt  pinned versions used for the recorded runs; pyproject.toml defines the package
CONTRIBUTING.md   workflow and rules for team members
.streamlit/       Streamlit configuration
```

Created locally and not committed: `.venv/`, `data/raw/` and `data/processed/` (downloaded data),
`indexes/` (BM25 matrix and embeddings) and `models/` (embedding model cache).

## Tests

```bash
.venv/bin/python -m pytest
```

On Windows, run `python -m pytest` in the activated environment. The suite takes a few seconds
and needs no data, index or model download: it uses a five-document synthetic corpus and a fake
encoder. It also covers the search service (`tests/test_service.py`) and the UI (`tests/test_app.py`).
Those tests need `fastapi`, `httpx` and `streamlit`, which are in `requirements.txt`.

## Data and licensing

Data: [BeIR/cqadupstack](https://huggingface.co/datasets/BeIR/cqadupstack) (pinned revisions in
`linuxlens/config.py`). Corpus text is downloaded at setup time and is not redistributed in this
repository. Result links point to the original posts on unix.stackexchange.com.
