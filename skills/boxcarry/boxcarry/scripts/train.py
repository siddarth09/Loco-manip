"""mjlab train with the boxcarry tasks registered; saves the task YAMLs too.

    python -m boxcarry.scripts.train Boxcarry-G1-Teacher
        --env.scene.num-envs 2048

mjlab writes params/env.yaml and params/agent.yaml (resolved cfg). This adds
params/boxcarry.yaml, params/robot.yaml and params/split.yaml verbatim, so the
source config travels with the checkpoints.
"""

from pathlib import Path
import shutil

import mjlab.scripts.train as mjlab_train

import boxcarry.tasks  # noqa: F401  Registers the tasks.
from boxcarry.tasks.env_cfg import TASK_YAML, task_yaml
from boxcarry.tasks.robot import REPO, ROBOT_YAML

_run_train = mjlab_train.run_train


def _run_train_with_yaml(task_id, cfg, log_dir: Path):
    params = Path(log_dir) / "params"
    params.mkdir(parents=True, exist_ok=True)
    shutil.copy(TASK_YAML, params / "boxcarry.yaml")
    shutil.copy(ROBOT_YAML, params / "robot.yaml")
    split_file = REPO / task_yaml()["clips"]["split_file"]
    shutil.copy(split_file, params / "split.yaml")
    return _run_train(task_id, cfg, log_dir)


mjlab_train.run_train = _run_train_with_yaml

if __name__ == "__main__":
    mjlab_train.main()
