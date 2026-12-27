#!/usr/bin/env bash
set -euo pipefail
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
cd "$(dirname "$0")/.."
VENV="${YOLO_VENV:-.venv-yolo}"
if [[ ! -x "$VENV/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)}"
  "$PYTHON_BIN" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), "Use Python 3.10–3.12 (set PYTHON_BIN)"'
  "$PYTHON_BIN" -m venv "$VENV"
fi
PY="$VENV/bin/python"
"$PY" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), "Select a compatible Python via YOLO_VENV and PYTHON_BIN"'
# Linux CPU wheels must both come from the CPU index; macOS uses native wheels.
if [[ "$(uname -s)" == Linux ]]; then
  "$PY" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.2,<3' 'torchvision>=0.17,<1'
fi
if [[ "${YOLO_DQN:-0}" == 1 ]]; then
  set -- --dqn
  "$PY" -m pip install -r runner/requirements.txt 'stable-baselines3>=2.4,<3' 'psutil>=5.9'
  "$PY" -m unittest discover -s tests -p 'test_yolo_dqn.py' -v
else
  set --
  "$PY" -m pip install -r runner/requirements.txt
fi
"$PY" -m pip check
"$PY" -c 'import torch,torchvision; print(torchvision.ops.nms(torch.tensor([[0.,0.,1.,1.]]),torch.ones(1),.5))'
if [[ -n "${YOLO_BROWSER:-}" ]]; then
  if [[ ! -f "$YOLO_BROWSER" || ! -x "$YOLO_BROWSER" ]]; then
    echo "Cannot execute browser: $YOLO_BROWSER" >&2
    exit 1
  fi
  set -- "$@" --executable "$YOLO_BROWSER"
else
  "$PY" -m playwright install chromium
fi
"$PY" -m unittest discover -s tests -p 'test_yolo_handoff.py' -v
"$PY" -m unittest discover -s tests -p 'test_yolo_latency.py' -v
"$PY" -m unittest discover -s tests -p 'test_yolo_input.py' -v
"$PY" -m unittest discover -s tests -p 'test_yolo_rounds.py' -v
"$PY" -m unittest discover -s tests -p 'test_yolo_runner.py' -v
# Real local weights, not downloading or retraining.
"$PY" -m runner.check --device "${YOLO_CHECK_DEVICE:-auto}" --imgsz "${YOLO_CHECK_SIZE:-0}"
PYTHONPATH=. "$PY" tests/smoke_yolo_runner.py "$@"
