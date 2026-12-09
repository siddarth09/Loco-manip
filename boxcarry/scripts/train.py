"""mjlab train with boxcarry tasks registered; also copies the task YAMLs into the run dir.

    python -m boxcarry.scripts.train Boxcarry-G1-Teacher --env.scene.num-envs 2048 ...

mjlab writes params/env.yaml + params/agent.yaml (resolved cfg). This adds params/boxcarry.yaml,
params/robot.yaml, params/split.yaml verbatim, so the source config travels with checkpoints.
"""

import shutil
from pathlib import Path

import mjlab.scripts.train as mtrain

import boxcarry.tasks  # noqa: F401  registers the tasks
from boxcarry.tasks.env_cfg import TASK_YAML, task_yaml
from boxcarry.tasks.robot import REPO, ROBOT_YAML

_run_train = mtrain.run_train


def _run_train_with_yaml(task_id, cfg, log_dir: Path):
    p = Path(log_dir) / "params"
    p.mkdir(parents=True, exist_ok=True)
    shutil.copy(TASK_YAML, p / "boxcarry.yaml")
    shutil.copy(ROBOT_YAML, p / "robot.yaml")
    shutil.copy(REPO / task_yaml()["clips"]["split_file"], p / "split.yaml")
    return _run_train(task_id, cfg, log_dir)


mtrain.run_train = _run_train_with_yaml

if __name__ == "__main__":
    mtrain.main()
