"""Fridge depth-student adapter (Fridge-G1-Student-Eval).

Evaluates student/scripts/train.py checkpoints. Same env, recorder, success,
phases and summary as adapters/fridge.py; the policy is the student (CNN on
head depth + MLP), loaded from its own checkpoint format. The student has no object
observations, so noise/delay conditions are rejected; freeze/zero apply to the
depth input (depth ablation: first frame of the episode held / all zeros).
"""

from __future__ import annotations

from evals.adapters import fridge as _fridge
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
import student  # noqa: F401  Registers the student tasks.

NAME = "fridge_student"
DEFAULT_TASK = "Fridge-G1-Student-Eval"
PERCEPTION_TERMS: dict[str, str] = {}


def configure(cfg, cond: Condition, opts: dict) -> None:
    """Teacher-adapter configure plus the depth ablation.

    Raises:
        ValueError: For noise or delay conditions.
    """
    if cond.noise_pos_m > 0 or cond.delay_ms > 0:
        raise ValueError("noise/delay corrupt object-pose obs; the student "
                         "has none (use freeze/zero = depth ablation)")
    groups = list(cfg.observations)
    assert "depth" in groups and "student" in groups, groups
    _fridge.configure(cfg, cond, opts)
    p = cfg.observations["depth"].terms["depth"].params
    assert p["noise_std_m"] == 0.0 and p["dropout_prob"] == 0.0, p
    if cond.ablation:
        p["ablation"] = cond.ablation
        opts["depth_ablation"] = cond.ablation


def corruption_terms(cfg, cond: Condition, step_dt: float) -> dict:
    """No corrupted obs terms: the student has no object observations."""
    return {}


def load_policy(w, ckpt, device: str):
    """Loads the student; checks its obs layout and student.yaml match."""
    import torch

    from student.env_cfg import student_yaml
    from student.policy import check_obs_layout, load_student

    obs = w.get_observations()
    model, ck = load_student(obs, ckpt, device)
    check_obs_layout(obs, ck, student_yaml())

    def policy(o):
        with torch.no_grad():
            return model(o)

    return policy
