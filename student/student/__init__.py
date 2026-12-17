"""Depth student distilled from the skill teachers. Importing registers its tasks.

Fridge-G1-Student: Fridge-G1-Teacher + head depth + student obs groups (DAgger
  training, student/scripts/train.py).
Fridge-G1-Student-Eval: Fridge-G1-Teacher-Eval + head depth + student obs groups.
"""

from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

import fridge.tasks  # noqa: F401  Registers the teacher tasks.
from fridge.tasks.rl_cfg import fridge_ppo_runner_cfg
from student.env_cfg import fridge_student_env_cfg

STUDENT_TASK = "Fridge-G1-Student"
STUDENT_EVAL_TASK = "Fridge-G1-Student-Eval"

register_mjlab_task(
    task_id=STUDENT_TASK,
    env_cfg=fridge_student_env_cfg(subset="train"),
    play_env_cfg=fridge_student_env_cfg(subset="train", play=True),
    rl_cfg=fridge_ppo_runner_cfg(),
    runner_cls=MjlabOnPolicyRunner,
)
register_mjlab_task(
    task_id=STUDENT_EVAL_TASK,
    env_cfg=fridge_student_env_cfg(subset="eval", nominal=True),
    play_env_cfg=fridge_student_env_cfg(subset="eval", play=True),
    rl_cfg=fridge_ppo_runner_cfg(),
    runner_cls=MjlabOnPolicyRunner,
)
