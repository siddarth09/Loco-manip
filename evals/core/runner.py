"""Build the play env for a condition, load the policy, run one episode per env, save results."""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from evals.core import corruption, obs_check, recorder
from evals.core.conditions import Condition
from evals.core.stats import rate_entry

S2 = Path(__file__).resolve().parents[2]
RESULTS = S2 / "evals" / "results"


def _rel(p: Path) -> str:
    """Path relative to the s2 root when inside it."""
    try:
        return str(Path(p).resolve().relative_to(Path(__file__).resolve().parents[2]))
    except ValueError:
        return str(p)


def ckpt_id(ckpt: Path) -> str:
    run = re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_?", "", ckpt.parent.name)
    return f"{run}-{ckpt.stem}" if run else ckpt.stem


def _git_rev() -> str:
    try:
        return subprocess.run(["git", "-C", str(S2), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def build_cfg(adapter, task: str, cond: Condition, num_envs: int, seed: int, opts: dict):
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    adapter.configure(cfg, cond, opts)
    step_dt = cfg.sim.mujoco.timestep * cfg.decimation
    spec = None
    if cond.corrupts:
        terms = adapter.corruption_terms(cfg, cond, step_dt)
        corruption.install(cfg, terms, seed)
        spec = {k: {"kind": kd, **asdict(s)} for k, (kd, s) in terms.items()}
    cfg.metrics[recorder.TERM] = MetricsTermCfg(func=adapter.Recorder, params={})
    return cfg, step_dt, spec


def run(adapter, ckpt: Path, cond: Condition, num_envs: int, seed: int, task: str, out: Path,
        opts: dict, check_obs_steps: int = 0, device: str = "cuda:0") -> dict:
    cfg, step_dt, spec = build_cfg(adapter, task, cond, num_envs, seed, opts)
    events = {k: {"mode": e.mode, "func": getattr(e.func, "__name__", str(e.func))}
              for k, e in cfg.events.items()}
    agent = load_rl_cfg(task)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(w, asdict(agent), device=device)
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    env.seed(seed)
    obs, _ = w.reset()
    rec = recorder.get(env)
    rec.arm(env)
    cap = adapter.step_cap(env)
    obs_log = []
    t0 = time.time()
    steps = 0
    with torch.inference_mode():
        if check_obs_steps:
            obs_log.append({"step": 0, **obs_check.diff(env, obs)})
        for steps in range(1, cap + 1):
            obs, *_ = w.step(policy(obs))
            if steps <= check_obs_steps:
                obs_log.append({"step": steps, **obs_check.diff(env, obs)})
            if bool(rec.recorded.all()):
                break
        n_cap = rec.force_finish(env)
    wall = time.time() - t0

    df = pd.DataFrame(rec.records).sort_values("env_id").reset_index(drop=True)
    names = adapter.clip_names(env)
    df.insert(1, "clip", [names[int(i)] for i in df["clip_idx"]])
    df["fail_phase"] = df.apply(lambda r: "" if r["success"] else adapter.label(r), axis=1)
    checks = {
        "n_records": len(df),
        "one_record_per_env": bool(len(df) == num_envs and df["env_id"].is_unique),
        "all_start_precontact": bool(df["start_precontact"].all()),
        "one_label_per_failure": bool(((df["fail_phase"] != "") == ~df["success"]).all()
                                      and df.loc[~df["success"], "fail_phase"].isin(adapter.PHASES).all()),
        "episodes_hit_step_cap": n_cap,
        "episodes_ended_total": int(rec.n_ended.sum()),
    }

    n = len(df)
    summary = {
        "skill": adapter.NAME, "task": task, "ckpt": _rel(ckpt), "ckpt_id": ckpt_id(ckpt),
        "condition": cond.text, "corruption": spec, "physics": cond.physics,
        "options": opts, "num_envs": num_envs, "seed": seed, "step_dt": step_dt,
        "step_cap": cap, "steps_run": steps, "wall_s": wall, "git_rev": _git_rev(),
        "events": events, "checks": checks,
        "success": rate_entry(int(df["success"].sum()), n),
        "fail_phase": {p: rate_entry(int((df["fail_phase"] == p).sum()), n) for p in adapter.PHASES},
        "term": df["term"].value_counts().to_dict(),
        "per_clip": {c: rate_entry(int(g["success"].sum()), len(g)) for c, g in df.groupby("clip")},
    }
    summary.update(adapter.summarize(df))

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "episodes.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    if obs_log:
        pd.DataFrame(obs_log).to_csv(out / "obs_check.csv", index=False)
    w.close()
    return summary
