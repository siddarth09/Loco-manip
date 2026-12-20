"""Runs one eval condition: play env, policy, one episode per env, results."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import re
import subprocess
import time

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import pandas as pd
import torch

from evals.core import corruption, obs_check, recorder
from evals.core.conditions import Condition
from evals.core.stats import rate_entry

SYSTEM1 = Path(__file__).resolve().parents[2]
RESULTS = SYSTEM1 / "evals" / "results"


def _rel(p: Path) -> str:
    """Path relative to system1/ when inside it."""
    try:
        return str(Path(p).resolve().relative_to(SYSTEM1))
    except ValueError:
        return str(p)


def ckpt_id(ckpt: Path) -> str:
    """Run name without its timestamp, plus the ckpt stem."""
    run_name = re.sub(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_?", "",
                      ckpt.parent.name)
    return f"{run_name}-{ckpt.stem}" if run_name else ckpt.stem


def _git_rev() -> str:
    """Short git revision of the checkout, or "unknown"."""
    try:
        result = subprocess.run(
            ["git", "-C", str(SYSTEM1), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def build_cfg(
    adapter, task: str, cond: Condition, num_envs: int, seed: int, opts: dict
):
    """Play env cfg with the condition, corruption and recorder installed.

    Returns:
        (cfg, step_dt, corruption spec or None).
    """
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    adapter.configure(cfg, cond, opts)
    step_dt = cfg.sim.mujoco.timestep * cfg.decimation
    spec = None
    if cond.corrupts:
        terms = adapter.corruption_terms(cfg, cond, step_dt)
        corruption.install(cfg, terms, seed)
        spec = {name: {"kind": kind, **asdict(term_spec)}
                for name, (kind, term_spec) in terms.items()}
    cfg.metrics[recorder.TERM] = MetricsTermCfg(func=adapter.Recorder,
                                                params={})
    return cfg, step_dt, spec


def run(
    adapter,
    ckpt: Path,
    cond: Condition,
    num_envs: int,
    seed: int,
    task: str,
    out: Path,
    opts: dict,
    check_obs_steps: int = 0,
    device: str = "cuda:0",
) -> dict:
    """Runs one episode per env and writes episodes.csv and summary.json.

    Args:
        adapter: skill adapter module (evals.adapters.<skill>).
        ckpt: policy checkpoint.
        cond: eval condition.
        num_envs: envs (= episodes).
        seed: env seed; corruption RNGs derive from it.
        task: registered task id.
        out: result dir.
        opts: adapter options (start_dist, actuator_delay).
        check_obs_steps: log obs-vs-clean diffs for this many steps.
        device: torch device.

    Returns:
        The summary dict written to summary.json.
    """
    cfg, step_dt, spec = build_cfg(adapter, task, cond, num_envs, seed, opts)
    events = {name: {"mode": e.mode,
                     "func": getattr(e.func, "__name__", str(e.func))}
              for name, e in cfg.events.items()}
    agent = load_rl_cfg(task)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    if hasattr(adapter, "load_policy"):
        policy = adapter.load_policy(wrapped, ckpt, device)
    else:
        runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device=device)
        runner.load(str(ckpt), load_cfg={"actor": True}, strict=True,
                    map_location=device)
        policy = runner.get_inference_policy(device=device)

    env.seed(seed)
    obs, _ = wrapped.reset()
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
            obs, *_ = wrapped.step(policy(obs))
            if steps <= check_obs_steps:
                obs_log.append({"step": steps, **obs_check.diff(env, obs)})
            if bool(rec.recorded.all()):
                break
        n_cap = rec.force_finish(env)
    wall = time.time() - t0

    df = (pd.DataFrame(rec.records).sort_values("env_id")
          .reset_index(drop=True))
    names = adapter.clip_names(env)
    df.insert(1, "clip", [names[int(i)] for i in df["clip_idx"]])
    df["fail_phase"] = df.apply(
        lambda row: "" if row["success"] else adapter.label(row), axis=1)
    failed = ~df["success"]
    checks = {
        "n_records": len(df),
        "one_record_per_env": bool(len(df) == num_envs
                                   and df["env_id"].is_unique),
        "all_start_precontact": bool(df["start_precontact"].all()),
        "one_label_per_failure": bool(
            ((df["fail_phase"] != "") == failed).all()
            and df.loc[failed, "fail_phase"].isin(adapter.PHASES).all()),
        "episodes_hit_step_cap": n_cap,
        "episodes_ended_total": int(rec.n_ended.sum()),
    }

    n = len(df)
    summary = {
        "skill": adapter.NAME, "task": task, "ckpt": _rel(ckpt),
        "ckpt_id": ckpt_id(ckpt), "condition": cond.text,
        "corruption": spec, "physics": cond.physics, "options": opts,
        "num_envs": num_envs, "seed": seed, "step_dt": step_dt,
        "step_cap": cap, "steps_run": steps, "wall_s": wall,
        "git_rev": _git_rev(), "events": events, "checks": checks,
        "success": rate_entry(int(df["success"].sum()), n),
        "fail_phase": {p: rate_entry(int((df["fail_phase"] == p).sum()), n)
                       for p in adapter.PHASES},
        "term": df["term"].value_counts().to_dict(),
        "per_clip": {clip: rate_entry(int(g["success"].sum()), len(g))
                     for clip, g in df.groupby("clip")},
    }
    summary.update(adapter.summarize(df, ckpt))

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "episodes.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, default=float))
    if obs_log:
        pd.DataFrame(obs_log).to_csv(out / "obs_check.csv", index=False)
    wrapped.close()
    return summary
