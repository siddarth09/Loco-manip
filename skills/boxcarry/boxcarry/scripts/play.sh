#!/usr/bin/env bash
# Play a boxcarry checkpoint. Args: see boxcarry/scripts/play.py.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$REPO"
GL=(); [[ " $* " == *" --video "* ]] && GL=(MUJOCO_GL=egl)
exec env -u PYTHONPATH PYTHONPATH="$REPO:$PLUTO_PARENT" "${GL[@]}" \
  "$PY" -m boxcarry.scripts.play "$@"
