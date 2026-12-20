"""Two-skill depth student on the fridge (Fridge-G1-MultiStudent-Eval).

Evaluates distill_multi.py checkpoints. Same env, recorder, success, phases
and summary as adapters/fridge.py; the policy is the two-skill student with
its fridge one-hot.
"""

from __future__ import annotations

from evals.adapters import fridge as _fridge
from evals.adapters import multi_student as _multi
# Re-exported adapter interface, shared with the teacher adapter.
from evals.adapters.fridge import (  # noqa: F401
    AFTER_OPEN_CAUSES,
    FALL_TERMS,
    PHASES,
    PHYSICS_KEYS,
    TRACKING_TERMS,
    Recorder,
    after_open_cause,
    clip_names,
    label,
    step_cap,
    summarize,
)
from evals.core.conditions import Condition
import student.multi  # noqa: F401  Registers the multi-student tasks.

NAME = "multi_student_fridge"
SKILL = "fridge"
DEFAULT_TASK = "Fridge-G1-MultiStudent-Eval"
PERCEPTION_TERMS: dict[str, str] = {}


def configure(cfg, cond: Condition, opts: dict) -> None:
    """Teacher-adapter configure plus the depth ablation."""
    _fridge.configure(cfg, cond, opts)
    _multi.configure_depth(cfg, cond, opts)


def corruption_terms(cfg, cond: Condition, step_dt: float) -> dict:
    """No corrupted obs terms: the student has no object observations."""
    return {}


def load_policy(w, ckpt, device: str):
    """Loads the student (see multi_student.load_policy)."""
    return _multi.load_policy(SKILL, w, ckpt, device)
