"""Two-skill depth student on box carry (Boxcarry-G1-MultiStudent-Eval).

Evaluates distill_multi.py checkpoints. Same env, recorder, success, phases
and summary as adapters/boxcarry.py; the policy is the two-skill student
with its box-carry one-hot.
"""

from __future__ import annotations

from evals.adapters import boxcarry as _boxcarry
from evals.adapters import multi_student as _multi
# Re-exported adapter interface, shared with the teacher adapter.
from evals.adapters.boxcarry import (  # noqa: F401
    FAILURE_TERMS,
    PHASES,
    PHYSICS_KEYS,
    SUCCESS_TERM,
    Recorder,
    clip_names,
    label,
    step_cap,
    summarize,
)
from evals.core.conditions import Condition
import student.multi  # noqa: F401  Registers the multi-student tasks.

NAME = "multi_student_boxcarry"
SKILL = "boxcarry"
DEFAULT_TASK = "Boxcarry-G1-MultiStudent-Eval"
PERCEPTION_TERMS: dict[str, str] = {}


def configure(cfg, cond: Condition, opts: dict) -> None:
    """Teacher-adapter configure plus the depth ablation."""
    _boxcarry.configure(cfg, cond, opts)
    _multi.configure_depth(cfg, cond, opts)


def corruption_terms(cfg, cond: Condition, step_dt: float) -> dict:
    """No corrupted obs terms: the student has no object observations."""
    return {}


def load_policy(w, ckpt, device: str):
    """Loads the student (see multi_student.load_policy)."""
    return _multi.load_policy(SKILL, w, ckpt, device)
