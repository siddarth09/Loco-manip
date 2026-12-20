#!/usr/bin/env bash
# scripts/live.sh [eval] [args]: live kitchen demo (live.py) or its scripted eval (live_eval.py).
# PYTHONPATH: system2 + system1 evals + both skills + PLUTO's parent dir (as system1/evals/run.sh).
# PYTHON: interpreter (default: python on PATH). PLUTO_PARENT: dir containing pluto/.
set -euo pipefail
SYS2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
S1="$SYS2/../system1"
S1="$(cd "$S1" && pwd)"
PY="${PYTHON:-python}"
if [[ -z "${PLUTO_PARENT:-}" ]]; then
  if [[ -d "$S1/../external/pluto" ]]; then
    PLUTO_PARENT="$(cd "$S1/../external" && pwd)"
  else
    d="$S1"
    while [[ "$d" != "/" && ! -d "$d/pluto" ]]; do d="$(dirname "$d")"; done
    PLUTO_PARENT="$d"
  fi
fi
script="$SYS2/scripts/live.py"
if [[ "${1:-}" == "eval" ]]; then script="$SYS2/scripts/live_eval.py"; shift; fi
# Headless (eval, --viewer none/viser) renders through EGL; the native viewer needs GLFW.
if [[ -z "${MUJOCO_GL:-}" ]]; then
  if [[ "$script" == *live_eval.py || " $* " == *" --viewer none "* || " $* " == *" --viewer viser "* || -z "${DISPLAY:-}" ]]; then
    export MUJOCO_GL=egl
  fi
fi
exec env -u PYTHONPATH \
  PYTHONPATH="$SYS2:$S1:$S1/skills/fridge:$S1/skills/boxcarry:$PLUTO_PARENT" \
  "$PY" "$script" "$@"
