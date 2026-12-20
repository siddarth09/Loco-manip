"""Fridge-G1-Teacher env cfg.

mjlab G1 tracking cfg + identified robot + fixed fridge + ParaHome clips,
values from fridge/tasks/config/fridge.yaml.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import (
    unitree_g1_flat_tracking_env_cfg,
)

from fridge.tasks.cfg.command import set_motion_command
from fridge.tasks.cfg.common import task_yaml
from fridge.tasks.cfg.events import add_events
from fridge.tasks.cfg.metrics import set_metrics
from fridge.tasks.cfg.observations import set_observations
from fridge.tasks.cfg.rewards import set_rewards
from fridge.tasks.cfg.scene import add_contact_sensors, set_scene
from fridge.tasks.cfg.terminations import set_terminations


def fridge_env_cfg(subset: str | None = None, nominal: bool = False,
                   play: bool = False) -> ManagerBasedRlEnvCfg:
    """Builds the fridge env cfg.

    Args:
        subset: split.yaml subset (train | eval); None = yaml clips.subset.
        nominal: No DR, no pushes, no obs noise, no mid-task starts, no
            placement offset, fixed delay.
        play: nominal + unbounded episode length (motion_end still ends
            episodes).

    Returns:
        The env cfg.
    """
    task_cfg = task_yaml()
    subset = subset or task_cfg["clips"]["subset"]
    nominal = nominal or play
    cfg = unitree_g1_flat_tracking_env_cfg(has_state_estimation=False,
                                           play=play)

    delay_cfg = task_cfg["eval"] if nominal else task_cfg["dr"]
    set_scene(cfg, tuple(delay_cfg["delay_steps"]))
    set_motion_command(cfg, task_cfg, nominal, subset)
    add_contact_sensors(cfg)
    set_observations(cfg, task_cfg)
    set_rewards(cfg, task_cfg)
    set_terminations(cfg, task_cfg)
    set_metrics(cfg, task_cfg)
    if nominal:
        cfg.events = {}
        actor = cfg.observations["actor"]
        actor.enable_corruption = False
        for term in ("handle_pose_b", "door_angle"):
            actor.terms[term].noise = None
    else:
        add_events(cfg, task_cfg)

    # motion_end is part of the task, not a truncation: no value bootstrap.
    cfg.is_finite_horizon = True
    cfg.sim.nconmax = int(task_cfg["sim"]["nconmax"])
    cfg.sim.njmax = int(task_cfg["sim"]["njmax"])
    cfg.episode_length_s = (int(1e9) if play
                            else float(task_cfg["episode_length_s"]))
    cfg.scene.num_envs = int(task_cfg["num_envs"])
    return cfg
