# Contribution log

The course requires at least 20 hours of quality work per member. Add a row for each work
session: date, member, hours, what you did, and the link (commit, PR or file).

| Date | Member | Hours | Work | Link |
|---|---|---|---|---|
| Sep–Oct 11 | Qiqian Fu | 5 | Project idea, data download and audit, dev/holdout split, pilot experiments (BM25, MiniLM, RRF), BGE-M3 trial, proposal writing and TextData submission | `experiments/`, `research/`, `deliverables/` |
| Sep–Oct 11 | Zixuan Ling | 3 | Project idea stage: developed an alternative idea (map-style browsing interface); team discussion of the topic and the task split | team discussion |
| Oct 22 | Qiqian Fu | 2.5 | Packaged the pilot into `linuxlens/` with CLI and tests; reproduced pilot rankings exactly | commit "Package LinuxLens retrieval code with CLI and tests" |
| Oct 22 | Qiqian Fu | 2.5 | Found and fixed the duplicate-notice label leakage; BM25 tuning on dev | commit "Strip duplicate notices and tune BM25 on dev", `research/BM25_Tuning.md` |
| Oct 22–23 | Qiqian Fu | 1.5 | Progress report draft, roadmap, repository setup | `docs/ROADMAP.md` |
| Oct 25 | Zixuan Ling | 2 | Read the roadmap, proposal and package code; took WP1 and WP2 | commit "Claim WP1 and WP2 in ROADMAP.md" |
| Oct 30 | Zixuan Ling | 2 | Windows/CUDA setup; fixed UTF-8 file encoding so setup works on Windows; reproduced dev baseline | commit "Read and write data files as UTF-8 so setup works on Windows" |
| Oct 30 | Zixuan Ling | 4 | WP1: min-max/z-score fusion, 10 tests, 432-cell fusion grid, new hybrid defaults | commits "Add score-normalized linear fusion as a hybrid method", "Tune hybrid fusion on dev"; `research/Fusion_Tuning.md` |
| Nov 2 | Abuzar Hussain Mohammad | 3 | Read roadmap, proposal and design WP3/WP4 | "docs/ARCHITECTURE.md" |
| Nov 12 | Abuzar Hussain Mohammad | 5 | WP3 and tests | commits "WP3 and WP4 implementation" |
| Nov 12 | Abuzar Hussain Mohammad | 5 | WP4 and testing web app with different queries | commits "WP3 and WP4 implementation" |
| Nov 12 | Abuzar Hussain Mohammad | 1 | update readme and cleanup | commits "WP3 and WP4 implementation" |
| Nov 12 | Abuzar Hussain Mohammad | 2 | make run.sh executable and fix streamlit warning issue upon service startup  | commits "WP3 and WP4 implementation" |
| Nov 12 | Abuzar Hussain Mohammad | 1 | add --service to run.sh | commits "WP3 and WP4 implementation" |
| Nov 15 | Zixuan Ling | 4 | WP2: Ollama encoder backend with checkpointed encoding, 12 tests; full-corpus BGE-M3 comparison (Sentence Transformers and Ollama) and a fusion grid on the BGE-M3 index; restored the `--fusion` flag and UTF-8 report encoding in the CLI | commit "Add Ollama encoder, full-corpus BGE-M3 comparison and dev failure analysis"; `research/BGE_Full_Corpus.md` |
| Nov 15 | Zixuan Ling | 4 | WP5 (dev): failure analysis script, word-overlap and length breakdown, reason labels for 75 failed queries, relevance check of 150 top-3 results | `scripts/analyze_failures.py`, `research/Failure_Analysis.md` |
| Nov 12–19 | Qiqian Fu | 1.5 | Team coordination; reviewed and merged teammates' work (WP1, WP2, WP3, WP4, WP5) and checked their results; updated the progress report with everyone's results and posted it on TextData; made the clean install test (WP9) everyone's task | `deliverables/LinuxLens_Progress_Report_DRAFT.txt`, `docs/ROADMAP.md` |
| Nov 27 | Qiqian Fu | 1 | WP9: clean install test on macOS (fresh clone, run.sh, --service, CLI, pytest) | `docs/ROADMAP.md` WP9 table |
| Nov 27 | Qiqian Fu | 2 | Froze settings (tag `freeze`); WP6 single holdout evaluation, paired bootstrap, write-up | `research/Holdout_Results.md`, `scripts/compare_modes.py` |
| Dec 3 | Abuzar Hussain Mohammad | 3 | WP9: clean install test on windows (fresh clone, run.sh, --service, CLI, pytest) | `docs/ROADMAP.md` WP9 table |
| Dec 3 | Abuzar Hussain Mohammad | 1 | Update readme.md file to include windows specific documentation | commit "update windows quick start instructions" |
| Dec 7 | Qiqian Fu | 2 | Cleaned result excerpts (duplicate notices hidden); WP7: implementation document and README results, requirements and first-run guidance | `docs/ARCHITECTURE.md`, `README.md` |
| Dec 7 | Qiqian Fu | 3.5 | WP8: tutorial video — slides, narration script, scripted demo walkthrough (`demo.sh`, `demo.py`), recording and voice-over | `deliverables/tutorial/` |
| Dec 7 | Qiqian Fu | 0.5 | Release preparation: skipped Streamlit's first-run email prompt, removed working notes, made the repository public | `.streamlit/config.toml`, `docs/ROADMAP.md` |
| Dec 7 | Abuzar Hussain Mohammad | 0.5 | check video tutorial 1st run and identify issues | `deliverables/tutorial/` |
| Dec 10 | Zixuan Ling | 2 | WP9: clean install test on Windows (fresh clone, Quick start, run.sh, --service, CLI, pytest); corrected the README note on GPU use and added the measured first-run time | `docs/ROADMAP.md` WP9 table, `README.md` |
| Dec 10 | Zixuan Ling | 1 | WP5 (holdout): reran the failure analysis script on the 858 holdout queries and compared the result with dev; checked the implementation document against the fusion, encoder and failure-analysis code | `research/Failure_Analysis.md` section 5, `results/failure_analysis_holdout.json`, `docs/ARCHITECTURE.md` |
