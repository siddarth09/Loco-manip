#!/usr/bin/env bash
# evals/run.sh <boxcarry|fridge|fridge_student> [evals/run.py args]. PYTHONPATH as the skill's play.sh.
set -euo pipefail
S2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
skill="${1:?usage: evals/run.sh <boxcarry|fridge|fridge_student> --ckpt <model.pt> [--condition C] ...}"; shift
export PYTHON="${PYTHON:-python}"
skill_dir="${skill%_student}"
source "$S2/skills/$skill_dir/$skill_dir/scripts/env.sh"
export EVALS_CWD="$PWD"
cd "$S2"
extra=""
[[ "$skill" == *_student ]] && extra=":$S2/student"   # depth student package
exec env -u PYTHONPATH PYTHONPATH="$S2:$REPO:$PLUTO_PARENT$extra" "$PY" -m evals.run --skill "$skill" "$@"
