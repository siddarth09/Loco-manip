#!/usr/bin/env bash
# Play a fridge checkpoint. Args: see fridge/scripts/play.py.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$REPO"
echo "python: $(command -v "$PY" || echo "$PY") ($("$PY" -c 'import sys; print(sys.executable)' 2>/dev/null || echo not found))"
GL=(); [[ " $* " == *" --video "* ]] && GL=(MUJOCO_GL=egl)
exec env -u PYTHONPATH PYTHONPATH="$REPO:$PLUTO_PARENT" "${GL[@]}" \
  "$PY" -m fridge.scripts.play "$@"
