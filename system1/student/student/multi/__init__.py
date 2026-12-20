"""Two-skill depth student (fridge + box carry). Importing registers its tasks.

Fridge-G1-MultiStudent[-Eval]: Fridge-G1-Teacher[-Eval] + multi-student groups.
Boxcarry-G1-MultiStudent[-Eval]: Boxcarry-G1-Teacher[-Eval] + multi-student
  groups.
"""

from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

import boxcarry.tasks  # noqa: F401  Registers the box-carry teacher tasks.
import fridge.tasks  # noqa: F401  Registers the fridge teacher tasks.
from boxcarry.tasks.rl_cfg import boxcarry_ppo_runner_cfg
from fridge.tasks.rl_cfg import fridge_ppo_runner_cfg
from student.multi.env_cfg import boxcarry_multi_env_cfg, fridge_multi_env_cfg

# Train / eval task per skill, in student_multi.yaml skill order.
TASKS = {"fridge": "Fridge-G1-MultiStudent",
         "boxcarry": "Boxcarry-G1-MultiStudent"}
EVAL_TASKS = {"fridge": "Fridge-G1-MultiStudent-Eval",
              "boxcarry": "Boxcarry-G1-MultiStudent-Eval"}

register_mjlab_task(
    task_id=TASKS["fridge"],
    env_cfg=fridge_multi_env_cfg(subset="train"),
    play_env_cfg=fridge_multi_env_cfg(subset="train", play=True),
    rl_cfg=fridge_ppo_runner_cfg(),
    runner_cls=MjlabOnPolicyRunner,
)
register_mjlab_task(
    task_id=EVAL_TASKS["fridge"],
    env_cfg=fridge_multi_env_cfg(subset="eval", nominal=True),
    play_env_cfg=fridge_multi_env_cfg(subset="eval", play=True),
    rl_cfg=fridge_ppo_runner_cfg(),
    runner_cls=MjlabOnPolicyRunner,
)
for _subset, _task in (("train", TASKS["boxcarry"]),
                       ("eval", EVAL_TASKS["boxcarry"])):
    register_mjlab_task(
        task_id=_task,
        env_cfg=boxcarry_multi_env_cfg(subset=_subset),
        play_env_cfg=boxcarry_multi_env_cfg(subset=_subset, play=True),
        rl_cfg=boxcarry_ppo_runner_cfg(),
        runner_cls=MjlabOnPolicyRunner,
    )
