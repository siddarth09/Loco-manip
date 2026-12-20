"""Distills the fridge and box-carry teachers into one depth student.

    python -m student.scripts.distill_multi --run-id S2M-xxx [--num-envs N]
        [--max-iters K] [--seed 42] [--resume <run>/model_N.pt] [--wandb]

rsl_rl Distillation (DAgger): the student acts at every step, the teacher
router labels every step with the mean action of the env's skill teacher.
The fridge and box-carry envs run side by side in one process and are merged
into one VecEnv (student.multi.vec_env). Settings: student/config/
student_multi.yaml. Logs: student/logs/rsl_rl/g1_multi_student/
<stamp>_<run-id>/.
"""

from __future__ import annotations

import argparse
import copy
import os
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
import yaml
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml

from boxcarry.tasks.cfg.common import TASK_YAML as BOXCARRY_YAML
from boxcarry.tasks.robot import ROBOT_YAML as BOXCARRY_ROBOT_YAML
from fridge.tasks.cfg.common import TASK_YAML as FRIDGE_YAML
from fridge.tasks.robot import ROBOT_YAML as FRIDGE_ROBOT_YAML
from student.multi import TASKS
from student.multi.env_cfg import (
    AUX_GROUP,
    MULTI_YAML,
    STUDENT_TERMS,
    multi_yaml,
)
from student.multi.teacher import SKILL_GROUP, TEACHER_GROUP
from student.multi.vec_env import MultiSkillVecEnv
from student.paths import LOG_ROOT
from student.policy import (
    STUDENT_GROUPS,
    check_env_cfg_match,
    resolve,
    student_class_name,
    student_model_cfg,
)
from student.scripts.distill import StudentDistillationRunner

EXPERIMENT = "g1_multi_student"
TEACHER_MODEL_KEYS = ("hidden_dims", "activation", "obs_normalization",
                      "distribution_cfg")
ROUTER_CLASS = "student.multi.teacher:TeacherRouter"


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--num-envs", type=int, default=2048,
                    help="total over skills, split by env_split")
    ap.add_argument("--max-iters", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=Path,
                    help="multi-student model_N.pt; continues its iteration "
                         "counter")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--log-root", type=Path, default=LOG_ROOT / "rsl_rl")
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def split_envs(multi_cfg: dict, num_envs: int) -> dict[str, int]:
    """Envs per skill from env_split; the last skill takes the remainder."""
    skills = list(multi_cfg["skills"])
    sizes, left = {}, num_envs
    for skill in skills[:-1]:
        sizes[skill] = int(round(num_envs * float(
            multi_cfg["env_split"][skill])))
        left -= sizes[skill]
    sizes[skills[-1]] = left
    assert all(n > 0 for n in sizes.values()), sizes
    return sizes


def make_vec_env(multi_cfg: dict, sizes: dict[str, int], seed: int,
                 device: str) -> MultiSkillVecEnv:
    """Builds and merges the per-skill train envs.

    Raises:
        AssertionError: If the teachers' clip_actions differ.
    """
    clips = {load_rl_cfg(multi_cfg["teachers"][s]["task"]).clip_actions
             for s in sizes}
    assert len(clips) == 1, clips
    clip = clips.pop()
    envs = {}
    for k, (skill, n) in enumerate(sizes.items()):
        env_cfg = load_env_cfg(TASKS[skill])
        env_cfg.scene.num_envs = n
        env_cfg.seed = seed + k
        env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
        envs[skill] = RslRlVecEnvWrapper(env, clip_actions=clip)
    return MultiSkillVecEnv(envs)


def runner_cfg(multi_cfg: dict, vec_env: MultiSkillVecEnv, run_name: str,
               logger: str) -> dict:
    """rsl_rl train cfg: (Aux)Distillation, CNN[/GRU] student, teacher router."""
    distill = multi_cfg["distill"]
    aux = multi_cfg.get("aux")
    assert not aux or multi_cfg["network"].get("rnn"), "aux needs network.rnn"
    teachers = {}
    for skill in multi_cfg["skills"]:
        spec = multi_cfg["teachers"][skill]
        actor = asdict(load_rl_cfg(spec["task"]))["actor"]
        assert (actor["class_name"] == "MLPModel"
                and actor["rnn_type"] is None and actor["cnn_cfg"] is None), (
            actor)
        teachers[skill] = {"checkpoint": str(spec["checkpoint"]),
                           "obs_dim": vec_env.actor_dims[skill],
                           **{k: actor[k] for k in TEACHER_MODEL_KEYS}}
    noise = {"class_name": "GaussianDistribution",
             "init_std": float(distill["student_noise_std"]),
             "std_type": "scalar", "learn_std": False}
    return {
        "seed": None,
        "num_steps_per_env": int(distill["num_steps_per_env"]),
        "save_interval": int(distill["save_interval"]),
        "obs_groups": {"student": list(STUDENT_GROUPS),
                       "teacher": [TEACHER_GROUP, SKILL_GROUP]},
        "algorithm": {
            "class_name": ("student.aux_distillation:AuxDistillation"
                           if aux else "Distillation"),
            **({"aux_weight": float(aux["weight"]), "aux_group": AUX_GROUP}
               if aux else {}),
            "num_learning_epochs": int(distill["num_learning_epochs"]),
            "gradient_length": int(distill["gradient_length"]),
            "learning_rate": float(distill["learning_rate"]),
            "max_grad_norm": float(distill["max_grad_norm"]),
            "loss_type": distill["loss_type"],
            "optimizer": "adam",
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
        "student": {"class_name": student_class_name(multi_cfg),
                    **student_model_cfg(multi_cfg, noise)},
        "teacher": {"class_name": ROUTER_CLASS, "teachers": teachers},
        "logger": logger,
        "wandb_project": "s2_student",
        "experiment_name": EXPERIMENT,
        "run_name": run_name,
        "check_for_nan": True,
        "torch_compile_mode": None,
        "num_envs": vec_env.num_envs,
    }


def write_params(log_dir: Path, vec_env: MultiSkillVecEnv,
                 run_meta: dict) -> None:
    """Copies the configs and dumps the resolved env cfgs into params/."""
    params = log_dir / "params"
    params.mkdir(parents=True, exist_ok=True)
    shutil.copy(MULTI_YAML, params / "student_multi.yaml")
    shutil.copy(FRIDGE_YAML, params / "fridge.yaml")
    shutil.copy(FRIDGE_ROBOT_YAML, params / "fridge_robot.yaml")
    shutil.copy(BOXCARRY_YAML, params / "boxcarry.yaml")
    shutil.copy(BOXCARRY_ROBOT_YAML, params / "boxcarry_robot.yaml")
    for skill, env in vec_env.envs.items():
        dump_yaml(params / f"env_{skill}.yaml", asdict(env.cfg))
    (params / "run.yaml").write_text(yaml.safe_dump(run_meta, sort_keys=False))


def check_resume(checkpoint: dict, multi_cfg: dict) -> None:
    """Asserts the resumed run used the same skills, teachers and obs cfg."""
    check_env_cfg_match(checkpoint, multi_cfg)
    trained = checkpoint["student_cfg"]
    assert trained["skills"] == multi_cfg["skills"], trained["skills"]
    assert trained["skill_slot_dim"] == multi_cfg["skill_slot_dim"]
    for skill in multi_cfg["skills"]:
        a = trained["teachers"][skill]["checkpoint"]
        b = multi_cfg["teachers"][skill]["checkpoint"]
        assert resolve(a) == resolve(b), (skill, a, b)


def main() -> None:
    """Distills both teachers into one depth student."""
    args = _parse_args()
    multi_cfg = multi_yaml()
    torch.manual_seed(args.seed)
    sizes = split_envs(multi_cfg, args.num_envs)
    vec_env = make_vec_env(multi_cfg, sizes, args.seed, args.device)
    obs = vec_env.get_observations()

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"{stamp}_{args.run_id}"
    log_dir = args.log_root / EXPERIMENT / run_name
    cfg = runner_cfg(multi_cfg, vec_env, run_name,
                     "wandb" if args.wandb else "tensorboard")
    meta = {"student_cfg": multi_cfg,
            # Copied: rsl_rl pops class_name from the cfg dict it is given.
            "student_distribution_cfg": copy.deepcopy(
                cfg["student"]["distribution_cfg"]),
            "num_actions": vec_env.num_actions,
            "obs_shapes": {g: list(obs[g].shape[1:]) for g in STUDENT_GROUPS},
            "student_terms": list(STUDENT_TERMS),
            "skills": list(multi_cfg["skills"]),
            "teacher_obs_dims": dict(vec_env.actor_dims),
            "teacher_checkpoints": {
                s: str(multi_cfg["teachers"][s]["checkpoint"])
                for s in multi_cfg["skills"]},
            "tasks": {s: TASKS[s] for s in multi_cfg["skills"]},
            "trainer": "rsl_rl.DistillationRunner+TeacherRouter"}
    run_meta = {"run_id": args.run_id, "tasks": meta["tasks"],
                "num_envs": args.num_envs, "num_envs_per_skill": sizes,
                "seed": args.seed, "max_iters": args.max_iters,
                "teacher_checkpoints": meta["teacher_checkpoints"],
                "resume": str(args.resume) if args.resume else None,
                "trainer": meta["trainer"]}
    write_params(log_dir, vec_env, run_meta)
    dump_yaml(log_dir / "params" / "runner.yaml", cfg)
    os.environ.setdefault("WANDB_DIR", str(log_dir))

    runner = StudentDistillationRunner(vec_env, cfg, str(log_dir),
                                       args.device, meta)
    # The router loads both PPO actors in its constructor.
    runner.alg.teacher_loaded = True
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=args.device,
                                weights_only=False)
        check_resume(checkpoint, multi_cfg)
        runner.load(str(args.resume), map_location=args.device)
        # The optimizer state carries the old lr; the yaml value wins.
        for group in runner.alg.optimizer.param_groups:
            group["lr"] = runner.alg.learning_rate
    print(f"[distill_multi] envs {sizes} | log {log_dir}", flush=True)
    runner.learn(num_learning_iterations=args.max_iters)
    vec_env.close()


if __name__ == "__main__":
    main()
