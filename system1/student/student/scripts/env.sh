# Sourced by the student scripts. Sets STUDENT_ROOT, S2_ROOT, FRIDGE_ROOT, PY and
# STUDENT_PYTHONPATH (student package + teacher skill packages + pluto).
STUDENT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
S2_ROOT="$(dirname "$STUDENT_ROOT")"
FRIDGE_ROOT="$S2_ROOT/skills/fridge"
source "$FRIDGE_ROOT/fridge/scripts/env.sh"   # PLUTO_PARENT, PY
STUDENT_PYTHONPATH="$STUDENT_ROOT:$FRIDGE_ROOT:$PLUTO_PARENT"
# Two-skill student (student.multi): also the box-carry skill package.
BOXCARRY_ROOT="$S2_ROOT/skills/boxcarry"
STUDENT_MULTI_PYTHONPATH="$STUDENT_PYTHONPATH:$BOXCARRY_ROOT"
