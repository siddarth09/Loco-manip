#!/usr/bin/env bash
# evals/run.sh <boxcarry|fridge|fridge_student|multi_student_fridge|multi_student_boxcarry> [evals/run.py args].
# PYTHONPATH as the skill's play.sh; student adapters add the student package (multi_*: both skills).
set -euo pipefail
S2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
skill="${1:?usage: evals/run.sh <skill> --ckpt <model.pt> [--condition C] ...}"; shift
export PYTHON="${PYTHON:-python}"
skill_dir="${skill%_student}"
skill_dir="${skill_dir#multi_student_}"
source "$S2/skills/$skill_dir/$skill_dir/scripts/env.sh"
export EVALS_CWD="$PWD"
cd "$S2"
extra=""
[[ "$skill" == *_student ]] && extra=":$S2/student"   # depth student package
[[ "$skill" == multi_student_* ]] && extra=":$S2/student:$S2/skills/fridge:$S2/skills/boxcarry"
exec env -u PYTHONPATH PYTHONPATH="$S2:$REPO:$PLUTO_PARENT$extra" "$PY" -m evals.run --skill "$skill" "$@"
