#!/usr/bin/env bash
# One-command start for the LinuxLens web UI. Safe to re-run: each step is skipped if done.
#   ./run.sh             UI loads the search engine itself (one process, simplest)
#   ./run.sh --service   also starts the HTTP search service and sends the UI's searches to it
#                        (port: $LINUXLENS_PORT, default 8000). Other args go to Streamlit.
set -euo pipefail
cd "$(dirname "$0")"

SERVICE=0
if [ "${1:-}" = "--service" ]; then SERVICE=1; shift; fi

# The venv's Python lives in .venv/bin (macOS/Linux) or .venv/Scripts (Windows Git Bash).
find_py() { for p in .venv/bin/python .venv/Scripts/python.exe; do [ -x "$p" ] && { echo "$p"; return; }; done; return 0; }
PY="$(find_py)"
if [ -z "$PY" ]; then
  python3 -m venv .venv 2>/dev/null || python -m venv .venv
  PY="$(find_py)"
fi

if ! "$PY" -c "import linuxlens, streamlit" 2>/dev/null; then
  echo "Installing dependencies..."
  "$PY" -m pip install -r requirements.txt
  "$PY" -m pip install -e .
fi

if [ ! -f data/processed/corpus.jsonl ]; then
  echo "Downloading data..."
  "$PY" -m linuxlens download
fi

if [ ! -f "${LINUXLENS_INDEX_DIR:-indexes}/doc_ids.json" ]; then
  echo "Building indexes (a few minutes on first run)..."
  "$PY" -m linuxlens build-index
fi

if [ "$SERVICE" = 0 ]; then
  exec "$PY" -m streamlit run app/streamlit_app.py "$@"
fi

# --service: start the API in the background, wait until /health answers, then run the UI.
PORT="${LINUXLENS_PORT:-8000}"
URL="http://127.0.0.1:${PORT}"
echo "Starting search service on ${URL} ..."
"$PY" -m linuxlens serve --port "$PORT" &
SERVICE_PID=$!
cleanup() { kill "$SERVICE_PID" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_for_health() {
  for _ in $(seq 1 300); do   # up to ~5 minutes: loading the model and index is slow
    if ! kill -0 "$SERVICE_PID" 2>/dev/null; then
      echo "The search service exited during startup (is port ${PORT} already in use?)." >&2
      return 1
    fi
    "$PY" -c "import urllib.request; urllib.request.urlopen('${URL}/health', timeout=2)" \
      2>/dev/null && return 0
    sleep 1
  done
  echo "Timed out waiting for the search service at ${URL}/health." >&2
  return 1
}
if ! wait_for_health; then exit 1; fi

echo "Service ready. Starting the UI; its searches go through ${URL}."
LINUXLENS_API_URL="$URL" "$PY" -m streamlit run app/streamlit_app.py "$@"
