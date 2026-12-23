#!/usr/bin/env bash
# One command: dependency install, software tests, live preflight, real expert
# recording (only if needed), CNN training, and autonomous evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: bash pixel_bc/run.sh [workflow options]"
  echo "Installs/test dependencies; then prompts for live human demonstrations if needed."
  echo "Options: --record-seconds N --max-new-sessions N --episodes N --eval-seconds N --min-survival N --data PATH"
  exit 0
fi
BC_SKIP_LIVE_PROBE=1 bash pixel_bc/setup.sh
exec .venv-bc/bin/python -m pixel_bc.workflow "$@"
