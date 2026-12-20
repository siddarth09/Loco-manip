"""Shared parts of the two-skill depth-student adapters.

Used by multi_student_fridge and multi_student_boxcarry: each evaluates one
distill_multi.py checkpoint on its skill's Eval task with that skill's
recorder, success and phases. The student has no object observations, so
noise/delay conditions are rejected; freeze/zero apply to the depth input.
"""

from __future__ import annotations

from evals.core.conditions import Condition


def configure_depth(cfg, cond: Condition, opts: dict) -> None:
    """Rejects object-pose corruption; installs the depth ablation.

    Call after the skill adapter's configure.

    Raises:
        ValueError: For noise or delay conditions.
    """
    if cond.noise_pos_m > 0 or cond.delay_ms > 0:
        raise ValueError("noise/delay corrupt object-pose obs; the student "
                         "has none (use freeze/zero = depth ablation)")
    groups = list(cfg.observations)
    assert {"depth", "student", "skill"} <= set(groups), groups
    p = cfg.observations["depth"].terms["depth"].params
    assert p["noise_std_m"] == 0.0 and p["dropout_prob"] == 0.0, p
    assert not cfg.observations["student"].enable_corruption
    if cond.ablation:
        p["ablation"] = cond.ablation
        opts["depth_ablation"] = cond.ablation


def load_policy(skill: str, w, ckpt, device: str):
    """Loads the student; checks obs layout, skill one-hot and yaml match.

    Args:
        skill: Skill this eval env runs.
        w: Wrapped eval env.
        ckpt: distill_multi.py checkpoint.
        device: Torch device.

    Returns:
        obs -> mean student action.
    """
    import torch

    from student.multi.env_cfg import STUDENT_TERMS, multi_yaml
    from student.policy import check_obs_layout, load_student

    obs = w.get_observations()
    student, ck = load_student(obs, ckpt, device)
    check_obs_layout(obs, ck, multi_yaml())
    assert ck["student_terms"] == list(STUDENT_TERMS), ck["student_terms"]
    index = ck["skills"].index(skill)
    assert bool((obs["skill"].argmax(-1) == index).all()), skill
    assert list(w.unwrapped.observation_manager.active_terms["student"]) == (
        ck["student_terms"])

    env = w.unwrapped

    def policy(o):
        with torch.no_grad():
            # Recurrent students: zero the state of envs that just reset.
            student.reset(env.episode_length_buf == 0)
            return student(o)

    return policy
