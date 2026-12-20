"""Importing this module registers the fridge tasks.

Fridge-G1-Teacher: train split, DR, pushes, mid-task starts, privileged
  door/handle obs.
Fridge-G1-Teacher-Eval: eval split, nominal physics (no DR, pushes or
  mid-task starts).
The depth student tasks are registered by the top-level `student` package.
"""

from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from fridge.tasks.env_cfg import fridge_env_cfg
from fridge.tasks.rl_cfg import fridge_ppo_runner_cfg

TEACHER_TASK = "Fridge-G1-Teacher"
TEACHER_EVAL_TASK = "Fridge-G1-Teacher-Eval"

register_mjlab_task(
    task_id=TEACHER_TASK,
    env_cfg=fridge_env_cfg(subset="train"),
    play_env_cfg=fridge_env_cfg(subset="train", play=True),
    rl_cfg=fridge_ppo_runner_cfg(),
    runner_cls=MjlabOnPolicyRunner,
)
register_mjlab_task(
    task_id=TEACHER_EVAL_TASK,
    env_cfg=fridge_env_cfg(subset="eval", nominal=True),
    play_env_cfg=fridge_env_cfg(subset="eval", play=True),
    rl_cfg=fridge_ppo_runner_cfg(),
    runner_cls=MjlabOnPolicyRunner,
)
