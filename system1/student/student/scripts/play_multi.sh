#!/usr/bin/env bash
# Play a two-skill depth student. Args: see student/scripts/play_multi.py.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
GL=(); [[ " $* " == *" --video "* ]] && GL=(MUJOCO_GL=egl)
exec env -u PYTHONPATH PYTHONPATH="$STUDENT_MULTI_PYTHONPATH" "${GL[@]}" \
  "$PY" -m student.scripts.play_multi "$@"
