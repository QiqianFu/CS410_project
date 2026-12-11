# LinuxLens roadmap and project status

Last updated: December 10, 2026 (WP9 table complete, holdout failure analysis added). Coordinator: Qiqian Fu (qiqianf2).
Team: Qiqian Fu (qiqianf2), Abuzar Hussain Mohammad (ahm7), Zixuan Ling (zling9).

This file is the single place for the plan, deadlines, decisions and open tasks. If something
is decided in chat or on a call, write it here.

## Course deadlines (CS410 Fall 2026)

| Date | Deliverable | Grade weight (of project) | Notes |
|---|---|---|---|
| Sep 20 | Project idea pitch on TextData | 5% | **Done.** Submitted for the original four-person team |
| Oct 11 | Proposal on TextData | 5% | **Done.** Submitted text: `deliverables/LinuxLens_Final_Proposal_2026-10-11.txt` |
| Nov 22 | Progress report added to the TextData proposal post, tag `#progress` | 5% | **Done (posted Nov 19).** Posted text: `deliverables/LinuxLens_Progress_Report_DRAFT.txt` |
| **Dec 10** | Source code + documentation in a repository, link added to TextData | 65% (45% code, 20% docs) | Docs must cover how to *use* the software and how it is *implemented* |
| **Dec 10** | Tutorial presentation on Illinois Media Space, link added to TextData | 20% | 10% completion and 10% graders testing the software. Then add `#report` to the post |

Every member needs at least **20 hours** of quality work for the whole team to receive the
same grade. Log your work in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

## Timeline

| Dates | Phase | Status |
|---|---|---|
| Oct 22–28 | 1. Package the pilot into `linuxlens/`, CLI, tests | **Done** |
| Oct 29–Nov 15 | 2. Retrieval tuning on dev: BM25, fusion, BGE-M3 comparison | **Done** |
| **by Nov 15** | Internal target: work packages below have a first working version, so the progress report has content | |
| by Nov 22 | 3. Progress report posted on TextData | **Done** (Nov 19) |
| Nov 13–24 | 4. Search service (FastAPI) and Streamlit UI | **Done** (Nov 12) |
| Nov 25 | **Freeze all settings** (no more tuning after this) | **Done** (Nov 27, tag `freeze`) |
| Nov 25–30 | 5. Single holdout evaluation, bootstrap CIs, failure analysis | Evaluation **done** (Nov 27); holdout failure analysis **done** (Dec 10) |
| Nov 20–Dec 3 | **Everyone:** clean install and test on your own machine (WP9) | **Done** (Dec 10) |
| Dec 1–5 | 6. Documentation | **Done** (Dec 7); team review welcome |
| Dec 5–9 | 7. Tutorial slides, script, recording, upload (one member records, chosen after WP9) | **Done** (Dec 8): https://mediaspace.illinois.edu/media/t/1_hax0cjaw |
| Dec 10 | Submit links on TextData, add `#report` | Repository public since Dec 7: https://github.com/QiqianFu/CS410_project. Links and `#report` added Dec 8 (**done**) |

## Frozen configuration (Nov 27, 2026)

Settings for the final holdout evaluation. The code is unchanged since commit `a7ab3e1`; the git
tag `freeze` marks the commit that records this freeze. No
retrieval code or setting changed after Nov 15. Do not change ranking behaviour after this
point; display-only changes (e.g. result excerpts) are fine.

| component | setting |
|---|---|
| Indexed text | title + body; duplicate notices stripped (264), title-only fallback (87) |
| BM25 | Snowball stemming, compound splitting, no stopword removal, title ×3, k1 = 2.0, b = 1.0 |
| Dense | `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243…`, 256 tokens, L2-normalized, exact inner product |
| Hybrid | RRF, rrf_k = 1, depth 100 per branch, BM25 weight 0.1, dense weight 1.0 |

Check before freezing: a rebuild from this commit reused the stored embeddings (fingerprint
unchanged), and dev metrics matched `results/dev_fusion_tuned.json` exactly (rankings identical on
214/214 queries for BM25 and 213/214 for dense and hybrid, where one near-tie at ranks 93–94
swapped between machines).

## Open work packages

Pick one, put your name next to it here (via PR), and open a branch. "Done" means merged with
tests passing.

### WP1. Fusion tuning (dev only), owner: Zixuan Ling
Equal-weight RRF (nDCG@10 0.322) currently trails dense (0.389).
- Add `scripts/tune_fusion.py` modelled on `scripts/tune_bm25.py`. Grid over `bm25_weight`,
  `dense_weight`, `rrf_k` and `depth` (`HybridConfig`). Optionally add a score-normalized
  linear fusion (min-max or z-score) as a fourth mode.
- Use the same split-half check and pick an interior point of the good region, not the max.
- Output `results/fusion_tuning.json` and a short `research/Fusion_Tuning.md`. Update
  `HybridConfig` defaults.
- It is a valid finding if dense alone is best. Report it honestly.
- **Done (Oct 30).** Dense alone is best on dev. Hybrid default is now RRF, BM25 weight 0.1,
  rrf_k 1. See `research/Fusion_Tuning.md`.

### WP2. Full-corpus BGE-M3 comparison (optional), owner: Zixuan Ling
- Implement an `OllamaEncoder` that satisfies the `Encoder` protocol in `linuxlens/dense.py`.
  Use the local Ollama `/api/embed` endpoint; see `scripts/try_ollama_bge.py` for working code.
- Encode all 47,382 documents (expect a few hours) into a separate index directory and compare
  with MiniLM on dev. Previous reduced-pool trial: `research/BGE_Local_Trial.txt`.
- **Done (Nov 15).** BGE-M3 trails MiniLM on dev. Dense nDCG@10: 0.320 vs 0.389. Both the Ollama
  and Sentence Transformers builds give the same result. MiniLM remains the default. Details in
  `research/BGE_Full_Corpus.md`.

### WP3. Search service, owner: Abuzar Hussain Mohammad
- `linuxlens/service.py` with FastAPI: `GET /search?q=&mode=bm25|dense|hybrid&k=10` returns
  `SearchResponse.to_dict()`, and `GET /health`. Load `SearchEngine` once at startup and call
  `warmup()`.
- Add a CLI subcommand `linuxlens serve`. Add tests with FastAPI's `TestClient` and the
  fake encoder in `tests/conftest.py`.
- **Done (Nov 12).** `linuxlens serve`; `./run.sh --service` runs the UI through it.

### WP4. Streamlit UI, owner: Abuzar Hussain Mohammad
- `app/streamlit_app.py`: query box, mode selector, and a "compare all three modes" view with
  side-by-side columns. Show the title linked to unix.stackexchange.com, the excerpt, the score
  and latency.
- If the query exactly matches a dev query, mark judged-relevant results. Never do this for holdout.
- One-command start, e.g. `run.sh`. Graders will test this, so it must work from a clean clone
  following the README.
- **Done (Nov 12).** `./run.sh` sets up everything and starts the UI. Result excerpts no longer show
  the raw "Possible Duplicate: …" notice (display-only fix, Dec 7).

### WP5. Failure analysis (dev now, holdout after freeze), owner: Zixuan Ling
- Use `results/dev_bm25_tuned.json` (per-query metrics and rankings) to find queries where
  BM25 wins, dense wins, and fusion helps or hurts.
- Categories to check: vocabulary mismatch, long posts truncated by the 256-token encoder
  (28% of posts), command/path-heavy queries.
- Output `research/Failure_Analysis.md` with examples and counts.
- **Dev part done (Nov 15).** See `research/Failure_Analysis.md`.
- **Holdout part done (Dec 10).** `scripts/analyze_failures.py` rerun on
  `results/holdout_final.json` (output `results/failure_analysis_holdout.json`). The dev
  findings hold; see section 5 of `research/Failure_Analysis.md`.

### WP6. Holdout evaluation, owner: coordinator, after Nov 25 freeze
`linuxlens evaluate --split holdout --allow-holdout --output results/holdout_final.json`, run
**once**. Then add paired bootstrap CIs (`linuxlens.evaluate.paired_bootstrap`).
- **Done (Nov 27).** Run once at tag `freeze`. Holdout nDCG@10: BM25 0.243, dense 0.369, hybrid
  0.371. Dense beats BM25 by +0.126 [+0.105, +0.148]; hybrid vs dense +0.002 [+0.000, +0.004], no
  practical difference. See `research/Holdout_Results.md`, `results/holdout_final.json` and
  `results/holdout_bootstrap.json`. WP5 holdout part can now run on `results/holdout_final.json`.

### WP7. Documentation, owner: everyone for their module
README: installation, usage (CLI, service, UI), implementation overview, evaluation results.
Add `docs/ARCHITECTURE.md`.
- **Done (Dec 7).** `README.md` is the usage guide (requirements, first-run times, commands,
  results); `docs/ARCHITECTURE.md` is the implementation document. Please read the parts about
  your own module and fix anything inaccurate.

### WP8. Tutorial presentation, owner: one member, chosen after WP9
Slides plus a recorded demo: install, build the index, search in the UI, compare modes,
evaluation results. Upload to Illinois Media Space. Everyone reviews the slides and video
before upload.

### WP9. Clean-machine install test, owner: **everyone** (all three members), by Dec 3
Graders will install and run the software, so it must work on every member's computer, not
just the developer's. Each member, on their own machine:

1. Clone the repository into a new folder (do not reuse an existing `.venv`, `data/` or
   `indexes/`).
2. Follow the README *Quick start* exactly, then run `./run.sh` (Windows: Git Bash or WSL)
   and try a few searches in every mode, including **Compare all three**.
3. Run `./run.sh --service` once, and `python -m pytest`.
4. Add a row below, and fix the README or open an issue for anything that did not work.

| Member | OS | Python | CPU / GPU | First-run time (install + index) | run.sh | --service | pytest | Problems |
|---|---|---|---|---|---|---|---|---|
| Qiqian Fu | macOS 26.6 (Apple M1 Max) | 3.12.9 (Miniconda) | CPU + Apple MPS | 3 min 40 s on Nov 27 (install 50 s, mostly from the local pip cache; data 15 s; index 2 min 15 s incl. model download). Second run starts in 7 s | Pass: all modes, Compare all three, dev-query ✅ marks, results slider | Pass: UI searches go through the service; service stops when the UI exits; `/docs` works; bad input returns 422 | 66 passed | Dev metrics identical to `results/dev_fusion_tuned.json`. Cosmetic: excerpts show the raw "Possible Duplicate" notice (known); a harmless "leaked semaphore" warning when the service shuts down |
| Abuzar Hussain Mohammad | Windows 11 Pro (OS build: 26200.9974) | 3.14.0 | CPU | 50 min 25 s (installing requirements, downloading data, building index and searching queries by running run.sh); second run : 10 secs | Pass: all modes, Compare all three, dev-query ✅ marks, results slider | Pass: UI searches go through the service; service stops when the UI exits; `/docs` works; bad input returns 422 | 66 passed | Readme.md needs to be updated with windows equivalent command to create a virtual python environment |
| Zixuan Ling | Windows 11 Pro (OS build: 26300) | 3.12.16 (venv created from a conda Python) | CPU (Intel Core Ultra 9 275HX) | 7 min 34 s on Dec 10 (install 2 min 26 s; data 7 s; index 5 min incl. model download, encoding 293 s) | Pass (Git Bash): all modes, Compare all three, dev-query ✅ marks | Pass: UI works with the service running; service stops when the UI exits; `/docs` works; bad input returns a validation error | 69 passed | README said an NVIDIA GPU is used automatically, but on Windows `pip install -r requirements.txt` installs the CPU-only PyTorch build (`torch 2.14.1+cpu`), so the index is built on CPU; README corrected. Dev metrics identical to `results/dev_fusion_tuned.json`. Cosmetic: Hugging Face symlink warning during the model download |

## Decisions so far (and why)

1. **Corpus and split.** BEIR CQADupStack Unix: 47,382 docs, 1,072 queries, 1,693 positive
   qrels. Project split (seed 410, grouped so related queries never cross): 214 dev and
   858 holdout. All tuning is on dev. Holdout is locked in code (`--allow-holdout`).
2. **Duplicate-notice leakage.** 330 of the 351 posts with a "Possible Duplicate:" notice are
   relevant documents, and the notice often quotes the query. We strip the notice and keep the
   body (264 docs); 87 docs fall back to title-only. Published BEIR scores on this subset include
   this leak, so ours are lower and not directly comparable (e.g., Anserini BM25 flat 0.2749
   without the fix). Details: `research/BM25_Tuning.md`.
3. **BM25 settings.** Snowball stemming, compound splitting (`/etc/fstab` becomes `etc fstab`),
   no stopword removal, title ×3, k1=2.0, b=1.0. This is an interior point of the best region
   from a 500-config dev grid, not the single best cell, because split-half checks show
   0.02–0.04 overfitting.
4. **Dense encoder.** `all-MiniLM-L6-v2`, pinned revision. 256 tokens, exact inner product.
   BGE-M3 on the full corpus ran 0.068 nDCG@10 lower on dev (WP2). Keeping MiniLM. Full details in
   `research/BGE_Full_Corpus.md`.
5. **Regression baseline.** The package reproduces the October pilot exactly with pilot settings
   (`results/dev_baseline_pilot_config.json`).
6. **Repository content.** Raw data, processed JSONL, indexes, embeddings and the model cache are
   not committed; `linuxlens download` and `linuxlens build-index` regenerate them. Corpus text
   comes from Stack Exchange posts; do not commit bulk post text.
7. **Fusion settings.** RRF, BM25 weight 0.1, dense weight 1.0, rrf_k 1, depth 100. No cell in a
   432-cell dev grid reliably beats dense (best +0.0013 nDCG@10; split-half overfitting
   0.008–0.009). Details: `research/Fusion_Tuning.md`.

## Current dev results (214 queries, full corpus)

| mode | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | p95 latency |
|---|---|---|---|---|---|
| bm25 | 0.1982 | 0.1845 | 0.2794 | 0.5564 | 1.0 ms |
| dense | 0.3887 | 0.3666 | 0.5422 | 0.8009 | 7.2 ms |
| hybrid (tuned RRF) | 0.3890 | 0.3668 | 0.5422 | 0.7994 | 7.5 ms |
| hybrid (equal RRF, before) | 0.3224 | 0.2894 | 0.4890 | 0.7546 | 11.3 ms |

Latency: Windows laptop with CUDA (`results/dev_fusion_tuned.json`); the equal-RRF row is the
earlier Apple MPS run.

Pilot (October, for reference): bm25 0.1315, dense 0.3807, hybrid 0.2368.
