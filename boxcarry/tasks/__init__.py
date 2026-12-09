"""Importing this module registers the boxcarry tasks.

  Boxcarry-G1-Teacher        train split, DR, delay, privileged box + contact obs.
  Boxcarry-G1-Teacher-Eval   same cfg on the held-out split (split.yaml eval).
"""

from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from boxcarry.tasks.env_cfg import boxcarry_env_cfg
from boxcarry.tasks.rl_cfg import boxcarry_ppo_runner_cfg

TEACHER_TASK = "Boxcarry-G1-Teacher"
TEACHER_EVAL_TASK = "Boxcarry-G1-Teacher-Eval"

for _task, _subset in ((TEACHER_TASK, "train"), (TEACHER_EVAL_TASK, "eval")):
    register_mjlab_task(
        task_id=_task,
        env_cfg=boxcarry_env_cfg(subset=_subset),
        play_env_cfg=boxcarry_env_cfg(play=True, subset=_subset),
        rl_cfg=boxcarry_ppo_runner_cfg(),
        runner_cls=MjlabOnPolicyRunner,
    )
