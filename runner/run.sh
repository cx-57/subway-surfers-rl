#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: bash runner/run.sh [--policy reactive|dqn] [--train-episodes N] [--train-seconds S] [--model FILE | --resume FILE] [--episodes N] [--baseline-episodes N] [--seconds S] [--device auto|cpu|mps|cuda] [--imgsz N] [--min-survival S]"
  exit 0
fi
for arg in "$@"; do
  case "$arg" in
    dqn|--policy=dqn) export YOLO_DQN=1 ;;
  esac
done
bash runner/setup.sh
exec "${YOLO_VENV:-.venv-yolo}/bin/python" -m runner.workflow "$@"
