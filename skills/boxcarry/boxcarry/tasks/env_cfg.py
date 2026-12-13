"""Boxcarry-G1-Teacher env cfg: mjlab G1 tracking cfg + identified robot + box + DiPLO clips.

Built like pluto/mimic/env_cfgs.py (unitree_g1_flat_tracking_env_cfg, has_state_estimation=False),
values from boxcarry/tasks/config/boxcarry.yaml. Each part is built in boxcarry/tasks/cfg/.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

from boxcarry.tasks.cfg.command import motion_files, set_motion_command
from boxcarry.tasks.cfg.common import BOX_CONTACT_SENSOR, TASK_YAML, task_yaml
from boxcarry.tasks.cfg.curriculum import set_mass_curriculum
from boxcarry.tasks.cfg.events import (
    LEG_JOINTS_RE,
    PLUTO_BUGGY_GAIN_TERMS,
    WAIST_JOINTS_RE,
    add_events,
    gain_ranges,
)
from boxcarry.tasks.cfg.metrics import set_metrics
from boxcarry.tasks.cfg.observations import set_observations
from boxcarry.tasks.cfg.rewards import set_rewards
from boxcarry.tasks.cfg.scene import add_box_contact_sensor, box_spec, set_scene
from boxcarry.tasks.cfg.terminations import set_terminations

__all__ = [
    "BOX_CONTACT_SENSOR", "LEG_JOINTS_RE", "PLUTO_BUGGY_GAIN_TERMS", "TASK_YAML",
    "WAIST_JOINTS_RE", "box_spec", "boxcarry_env_cfg", "gain_ranges", "motion_files",
    "task_yaml",
]


def boxcarry_env_cfg(play: bool = False, subset: str | None = None) -> ManagerBasedRlEnvCfg:
    """play: no DR, no reset noise, no carry starts, unbounded episode. subset: split.yaml key."""
    y = task_yaml()
    subset = subset or y["clips"]["subset"]
    cfg = unitree_g1_flat_tracking_env_cfg(has_state_estimation=False, play=play)

    set_scene(cfg, y)
    set_motion_command(cfg, y, play, subset)
    add_box_contact_sensor(cfg)
    set_observations(cfg, y)
    set_rewards(cfg, y)
    set_terminations(cfg, y)
    set_metrics(cfg, y)
    if not play:
        curriculum = subset == "train"
        add_events(cfg, y, curriculum)
        if curriculum:
            set_mass_curriculum(cfg, y)

    cfg.sim.nconmax = int(y["sim"]["nconmax"])
    cfg.sim.njmax = int(y["sim"]["njmax"])
    cfg.episode_length_s = int(1e9) if play else float(y["episode_length_s"])
    cfg.scene.num_envs = int(y["num_envs"])
    return cfg
