#!/usr/bin/env bash
# Scripted walkthrough for the tutorial video. Start LinuxLens first (./run.sh --service), then:
#   deliverables/tutorial/demo.sh          UI walkthrough, then service and results (3 min 18 s)
#   deliverables/tutorial/demo.sh ui       UI walkthrough only (1 min 55 s)
#   deliverables/tutorial/demo.sh service  service and results only (1 min 23 s)
#   deliverables/tutorial/demo.sh intro    opening slides: title and overview (42 s, slides only)
#   deliverables/tutorial/demo.sh team     closing slide: team contributions (55 s, slides only)
# A Chrome window opens on a "ready" page; start recording, click the page and press Space.
# Needs Google Chrome. The helper environment lives in .demo-venv next to this file.
set -euo pipefail
cd "$(dirname "$0")"

PY=.demo-venv/bin/python
if [ ! -x "$PY" ] || ! "$PY" -c "import playwright" 2>/dev/null; then
  echo "Setting up the demo helper (one time)..."
  python3 -m venv .demo-venv
  "$PY" -m pip install --quiet playwright
fi
exec "$PY" demo.py "$@"
