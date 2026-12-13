# Sourced by train.sh / play.sh. Sets REPO, PLUTO_PARENT, PY.
# PLUTO_PARENT: directory containing pluto/ (default: walk up from the repo until one has pluto/).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${PLUTO_PARENT:-}" ]]; then
  d="$REPO"
  while [[ "$d" != "/" && ! -d "$d/pluto" ]]; do d="$(dirname "$d")"; done
  PLUTO_PARENT="$d"
fi
[[ -d "$PLUTO_PARENT/pluto" ]] || { echo "pluto not found (set PLUTO_PARENT to the directory containing pluto/)"; exit 1; }
PY="${PYTHON:-python}"
