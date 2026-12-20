#!/usr/bin/env bash
# scripts/run.sh <python args...>: runs Python with System 1 (both skills, evals, PLUTO) and s2sys on PYTHONPATH.
set -euo pipefail
SYS2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SYS1="$(cd "$SYS2/../system1" && pwd)"
export PYTHON="${PYTHON:-python}"
source "$SYS1/skills/fridge/fridge/scripts/env.sh"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
cd "$SYS2"
exec env -u PYTHONPATH PYTHONPATH="$SYS2:$SYS1:$SYS1/skills/fridge:$SYS1/skills/boxcarry:$PLUTO_PARENT" "$PY" "$@"
