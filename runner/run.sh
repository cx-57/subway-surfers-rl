#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: bash runner/run.sh [--episodes N] [--baseline-episodes N] [--seconds S] [--device auto|cpu|mps|cuda] [--imgsz N] [--min-survival S]"
  exit 0
fi
bash runner/setup.sh
exec "${YOLO_VENV:-.venv-yolo}/bin/python" -m runner.workflow "$@"
