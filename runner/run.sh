#!/usr/bin/env bash
set -euo pipefail
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
cd "$(dirname "$0")/.."
check=0
args=()
while (( $# )); do
  case "$1" in
    --help|-h)
      echo "Usage: bash runner/run.sh [--check-only] [--policy reactive|dqn] [--executable PATH]"
      echo "  [--train-episodes N] [--train-seconds S] [--model FILE | --resume FILE]"
      echo "  [--episodes N] [--baseline-episodes N] [--seconds S] [--device auto|cpu|mps|cuda] [--imgsz N] [--min-survival S]"
      exit 0 ;;
    --check-only) check=1; shift; continue ;;
    --executable) export YOLO_BROWSER="${2:?--executable requires a path}" ;;
    --executable=*) export YOLO_BROWSER="${1#*=}" ;;
    --device) export YOLO_CHECK_DEVICE="${2:?--device requires a value}" ;;
    --device=*) export YOLO_CHECK_DEVICE="${1#*=}" ;;
    --imgsz) export YOLO_CHECK_SIZE="${2:?--imgsz requires a size}" ;;
    --imgsz=*) export YOLO_CHECK_SIZE="${1#*=}" ;;
    --policy) if [[ "${2:-}" == dqn ]]; then export YOLO_DQN=1; fi ;;
    --policy=dqn) export YOLO_DQN=1 ;;
  esac
  args+=("$1")
  shift
done
bash runner/setup.sh
if (( check )); then exit 0; fi
exec "${YOLO_VENV:-.venv-yolo}/bin/python" -m runner.workflow ${args[@]+"${args[@]}"}
