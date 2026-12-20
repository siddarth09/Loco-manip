# Sourced by train.sh / play.sh. Sets REPO, PLUTO_PARENT, PY.
# PLUTO_PARENT: directory containing pluto/ (external/ from `pixi run setup`, else the first parent dir with pluto/).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${PLUTO_PARENT:-}" ]]; then
  if [[ -d "$REPO/external/pluto" ]]; then
    PLUTO_PARENT="$REPO/external"
  else
    d="$REPO"
    while [[ "$d" != "/" && ! -d "$d/pluto" ]]; do d="$(dirname "$d")"; done
    PLUTO_PARENT="$d"
  fi
fi
[[ -d "$PLUTO_PARENT/pluto" ]] || { echo "pluto not found (run: pixi run setup, or set PLUTO_PARENT)"; exit 1; }
PY="${PYTHON:-python}"
