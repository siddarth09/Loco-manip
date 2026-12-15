#!/usr/bin/env bash
# evals/run.sh <boxcarry|fridge> [evals/run.py args]. PYTHONPATH as the skill's play.sh.
set -euo pipefail
S2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
skill="${1:?usage: evals/run.sh <boxcarry|fridge> --ckpt <model.pt> [--condition C] ...}"; shift
export PYTHON="${PYTHON:-python}"
source "$S2/skills/$skill/$skill/scripts/env.sh"
export EVALS_CWD="$PWD"
cd "$S2"
exec env -u PYTHONPATH PYTHONPATH="$S2:$REPO:$PLUTO_PARENT" "$PY" -m evals.run --skill "$skill" "$@"
