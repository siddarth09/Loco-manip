"""PPO cfg: pluto/mimic/rl_cfg.py unchanged except experiment name, logger, save interval."""

from __future__ import annotations

from mjlab.rl import RslRlOnPolicyRunnerCfg

from pluto.mimic.rl_cfg import pluto_g1_mimic_ppo_runner_cfg

EXPERIMENT = "boxcarry_g1_teacher"
SAVE_INTERVAL = 500


def boxcarry_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = pluto_g1_mimic_ppo_runner_cfg()
    cfg.experiment_name = EXPERIMENT
    cfg.logger = "tensorboard"
    cfg.wandb_project = "boxcarry"
    cfg.save_interval = SAVE_INTERVAL
    return cfg
