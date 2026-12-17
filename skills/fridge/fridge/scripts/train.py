"""mjlab train with the fridge tasks registered.

    python -m fridge.scripts.train Fridge-G1-Teacher --env.scene.num-envs 2048

mjlab writes params/env.yaml and params/agent.yaml (resolved cfg); this also
copies fridge.yaml, robot.yaml and split.yaml verbatim into params/.
"""

import shutil
from pathlib import Path

import mjlab.scripts.train as mjlab_train

import fridge.tasks  # noqa: F401  Registers the tasks.
from fridge.tasks.cfg.common import TASK_YAML, task_yaml
from fridge.tasks.robot import REPO, ROBOT_YAML

_mjlab_run_train = mjlab_train.run_train


def _run_train_with_yaml(task_id, cfg, log_dir: Path):
    params = Path(log_dir) / "params"
    params.mkdir(parents=True, exist_ok=True)
    shutil.copy(TASK_YAML, params / "fridge.yaml")
    shutil.copy(ROBOT_YAML, params / "robot.yaml")
    shutil.copy(REPO / task_yaml()["clips"]["split_file"],
                params / "split.yaml")
    return _mjlab_run_train(task_id, cfg, log_dir)


mjlab_train.run_train = _run_train_with_yaml

if __name__ == "__main__":
    mjlab_train.main()
