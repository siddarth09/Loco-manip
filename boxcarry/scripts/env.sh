# Sourced by train.sh / play.sh. Sets REPO, PLUTO_PARENT, PY.
# PLUTO_PARENT: directory containing pluto/ (external/ from `pixi run setup`, else the repo's parent).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${PLUTO_PARENT:-}" ]]; then
  if [[ -d "$REPO/external/pluto" ]]; then PLUTO_PARENT="$REPO/external"; else PLUTO_PARENT="$(dirname "$REPO")"; fi
fi
[[ -d "$PLUTO_PARENT/pluto" ]] || { echo "pluto not found in $PLUTO_PARENT (run: pixi run setup)"; exit 1; }
PY="${PYTHON:-python}"
