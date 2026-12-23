#!/usr/bin/env bash
# Clean, isolated Mac installation and executable preflight. No training or
# modification of the legacy environment, existing recordings, or checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv-bc/bin/python ]]; then
  if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x .venv/bin/python ]] && .venv/bin/python -c 'import sys; raise SystemExit(not (sys.version_info >= (3,10)))'; then
      PYTHON_BIN=.venv/bin/python
    else
      PYTHON_BIN="$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)"
    fi
  fi
  "$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ required (3.10–3.12 recommended)"'
  "$PYTHON_BIN" -m venv .venv-bc
fi
PY=.venv-bc/bin/python
"$PY" -m pip install -r pixel_bc/requirements.txt
"$PY" -m pip check
"$PY" -m playwright install chromium
"$PY" -m unittest discover -s tests -p "test_pixel_bc*.py" -v
PYTHONPATH=. "$PY" tests/smoke_pixel_bc_pipeline.py
if [[ "${BC_SKIP_LIVE_PROBE:-0}" == 1 ]]; then exit 0; fi
output="results/bc-preflight-$(date +%Y%m%d-%H%M%S)"
echo "Opening the real game for live capture verification: $output"
"$PY" -m pixel_bc probe --headed --seconds "${BC_PROBE_SECONDS:-20}" --output "$output"
echo "Preflight passed. Inspect $output/summary.json before recording."
