"""mjlab train with the fridge tasks registered; also copies the task YAMLs into the run dir.

    python -m fridge.scripts.train Fridge-G1-Teacher --env.scene.num-envs 2048 ...

mjlab writes params/env.yaml + params/agent.yaml (resolved cfg). This adds params/fridge.yaml,
params/robot.yaml, params/split.yaml verbatim.
"""

import shutil
from pathlib import Path

import mjlab.scripts.train as mtrain

import fridge.tasks  # noqa: F401  registers the tasks
from fridge.tasks.env_cfg import TASK_YAML, task_yaml
from fridge.tasks.robot import REPO, ROBOT_YAML

_run_train = mtrain.run_train


def _run_train_with_yaml(task_id, cfg, log_dir: Path):
    p = Path(log_dir) / "params"
    p.mkdir(parents=True, exist_ok=True)
    shutil.copy(TASK_YAML, p / "fridge.yaml")
    shutil.copy(ROBOT_YAML, p / "robot.yaml")
    shutil.copy(REPO / task_yaml()["clips"]["split_file"], p / "split.yaml")
    return _run_train(task_id, cfg, log_dir)


mtrain.run_train = _run_train_with_yaml

if __name__ == "__main__":
    mtrain.main()
