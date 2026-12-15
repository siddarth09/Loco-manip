"""Fridge-G1-Teacher env cfg: mjlab G1 tracking cfg + identified robot + fixed fridge + ParaHome clips.

Built like boxcarry/tasks/env_cfg.py, values from fridge/tasks/config/fridge.yaml.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

from fridge.tasks.cfg.command import set_motion_command
from fridge.tasks.cfg.common import TASK_YAML, task_yaml
from fridge.tasks.cfg.events import add_events
from fridge.tasks.cfg.metrics import set_metrics
from fridge.tasks.cfg.observations import set_observations
from fridge.tasks.cfg.rewards import set_rewards
from fridge.tasks.cfg.scene import add_contact_sensors, set_scene
from fridge.tasks.cfg.terminations import set_terminations

__all__ = ["TASK_YAML", "fridge_env_cfg", "task_yaml"]


def fridge_env_cfg(subset: str | None = None, nominal: bool = False, play: bool = False) -> ManagerBasedRlEnvCfg:
    """nominal: no DR, no pushes, no obs noise, no mid-task starts, no placement offset, fixed delay.
    play: nominal + unbounded episode length (motion_end still ends episodes)."""
    y = task_yaml()
    subset = subset or y["clips"]["subset"]
    nominal = nominal or play
    cfg = unitree_g1_flat_tracking_env_cfg(has_state_estimation=False, play=play)

    set_scene(cfg, y, tuple(y["eval"]["delay_steps"] if nominal else y["dr"]["delay_steps"]))
    set_motion_command(cfg, y, nominal, subset)
    add_contact_sensors(cfg)
    set_observations(cfg, y)
    set_rewards(cfg, y)
    set_terminations(cfg, y)
    set_metrics(cfg, y)
    if nominal:
        cfg.events = {}
        cfg.observations["actor"].enable_corruption = False
        for t in ("handle_pose_b", "door_angle"):
            cfg.observations["actor"].terms[t].noise = None
    else:
        add_events(cfg, y)

    # Episode end (motion_end) is part of the task, not a truncation: no value bootstrap at it.
    cfg.is_finite_horizon = True
    cfg.sim.nconmax = int(y["sim"]["nconmax"])
    cfg.sim.njmax = int(y["sim"]["njmax"])
    cfg.episode_length_s = int(1e9) if play else float(y["episode_length_s"])
    cfg.scene.num_envs = int(y["num_envs"])
    return cfg
