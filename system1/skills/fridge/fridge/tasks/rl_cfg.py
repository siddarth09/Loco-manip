"""PPO cfg: PLUTO's mimic runner cfg with fridge name, logger and interval."""

from __future__ import annotations

from mjlab.rl import RslRlOnPolicyRunnerCfg
from pluto.mimic.rl_cfg import pluto_g1_mimic_ppo_runner_cfg

EXPERIMENT = "fridge_g1_teacher"
SAVE_INTERVAL = 500


def fridge_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Returns the PPO runner cfg of the fridge teacher."""
    cfg = pluto_g1_mimic_ppo_runner_cfg()
    cfg.experiment_name = EXPERIMENT
    cfg.logger = "tensorboard"
    cfg.wandb_project = "fridge"
    cfg.save_interval = SAVE_INTERVAL
    return cfg
