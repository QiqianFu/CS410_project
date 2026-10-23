# Working on LinuxLens

1. Read [`docs/ROADMAP.md`](docs/ROADMAP.md). Pick an open work package and put your name on it.
2. Set up your environment (see README *Quick start*). `linuxlens download` and
   `linuxlens build-index` create the data and indexes locally; they are not in git.
3. Work on a branch: `git checkout -b wp4-streamlit-ui`.
4. Run the tests before pushing: `.venv/bin/python -m pytest`. Add tests for new code.
   Tests use a synthetic corpus and a fake encoder, so they need no data or model download.
5. Open a pull request into `main` and describe what changed and how you checked it.
6. Log your hours in [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md).

## Rules

- **Never tune on the holdout split.** Use `--split dev`. Holdout is run once, after the
  Nov 25 freeze.
- Do not commit data, indexes, embeddings, model files or large outputs (see `.gitignore`).
- Write code, comments and documentation in English.
- Record decisions in `docs/ROADMAP.md`, not only in chat.
