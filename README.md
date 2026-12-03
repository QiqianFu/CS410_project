# LinuxLens

Hybrid retrieval for Unix troubleshooting questions — CS410 Fall 2026 course project.

LinuxLens searches the 47,382 questions of the BEIR CQADupStack **Unix** subset and compares three
retrieval modes on the same corpus:

| Mode | Method |
|---|---|
| `bm25` | Okapi BM25 with Snowball stemming and title weighting (tuned on dev) |
| `dense` | Pinned `all-MiniLM-L6-v2` sentence embeddings, exact inner-product search |
| `hybrid` | Weighted RRF of the top 100 from each branch (BM25 weight 0.1, rrf_k 1, tuned on dev) |

> Status (November 2026): core package, CLI, tests, BM25 and fusion tuning, the search service
> and the web UI are in place. Holdout evaluation and full documentation are in progress.
> **Team members: start with [`docs/ROADMAP.md`](docs/ROADMAP.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).**

## Quick start

**macOS / Linux**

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

**Windows (Command Prompt)**

```bash
py -3 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
pip install -e .
linuxlens download                    # pinned BEIR files from Hugging Face (~26 MB)
linuxlens build-index                 # BM25 + dense embeddings (slower on CPU than on Apple MPS)
linuxlens search "how to mount a usb drive" --mode all -k 5
linuxlens evaluate --split dev
```

Activation lasts only for the current terminal, so activate again in any new one. In PowerShell the activate line is
`.venv\Scripts\Activate.ps1`, and in Git Bash it is `source .venv/Scripts/activate`. If `linuxlens`
is not recognized, run `python -m linuxlens ...` instead.

## Web UI and search service

### One-command start

```bash
./run.sh
```

Then open <http://localhost:8501>. The script is safe to re-run: it creates `.venv` if missing,
installs the requirements, downloads the data, builds the index if `indexes/` is empty, and starts
the Streamlit app. Requirements: Python 3.10+ on your `PATH` (`python3` or `python`). The first run
downloads PyTorch and builds the index, so expect it to take a while; later runs start in seconds.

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
unix.stackexchange.com), an excerpt, the score, and the per-mode latency. If the query text exactly
matches a **dev** query (ignoring case and extra spaces), the page says so and marks documents that
are judged relevant with a ✅. Holdout labels are never loaded by the UI.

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

Interactive API docs are served at <http://127.0.0.1:8000/docs>. The engine and model load once at
startup. By default the UI loads the engine itself and does not need the service; to make the UI
call a running service instead, set `LINUXLENS_API_URL=http://127.0.0.1:8000` before starting it.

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
linuxlens/      package: data, preprocess, bm25, dense, ranking, engine, evaluate, service, cli
app/            Streamlit web UI (streamlit_app.py)
run.sh          one-command start for the web UI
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

The tests also cover the search service (`tests/test_service.py`) and the UI (`tests/test_app.py`).
They need `fastapi`, `httpx` and `streamlit`, which are in `requirements.txt`.

## Data and licensing

Data: [BeIR/cqadupstack](https://huggingface.co/datasets/BeIR/cqadupstack) (pinned revisions in
`linuxlens/config.py`). Corpus text is downloaded at setup time and is not redistributed in this
repository. Result links point to the original posts on unix.stackexchange.com.
