"""Removes an actor observation term from a checkpoint.

Drops the term's actor first-layer columns, obs-normalizer entries and the
matching Adam moments; the critic is untouched. Rationale: docs/walkthrough.md.

  python -m boxcarry.scripts.drop_actor_obs <in model_N.pt> <out_dir>
      --term box_contact_forces

Create out_dir under logs/rsl_rl/boxcarry_g1_teacher/ so train.sh --resume
accepts it. The slice is read from the env built with the term enabled (the
YAML flag is overridden in memory).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import boxcarry.tasks.env_cfg as env_cfg_module

FLAG = ("observations", "actor_contact_forces")
TERM_FLAG = {"box_contact_forces": FLAG}
NORMALIZER_KEYS = (
    "obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std")


def term_slice(term: str) -> tuple[int, int, int]:
    """(start, stop, total) of term in the actor obs with the term enabled."""
    from mjlab.envs import ManagerBasedRlEnv

    original = env_cfg_module.task_yaml

    def patched() -> dict:
        y = original()
        y[TERM_FLAG[term][0]][TERM_FLAG[term][1]] = True
        return y

    env_cfg_module.task_yaml = patched
    try:
        cfg = env_cfg_module.boxcarry_env_cfg(subset="train")
    finally:
        env_cfg_module.task_yaml = original
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    om = env.observation_manager
    names = om.active_terms["actor"]
    dims = [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim["actor"]]
    env.close()
    start = sum(dims[: names.index(term)])
    return start, start + dims[names.index(term)], sum(dims)


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--term", default="box_contact_forces",
                    choices=sorted(TERM_FLAG))
    a = ap.parse_args()

    start, stop, total = term_slice(a.term)
    ckpt = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    actor = ckpt["actor_state_dict"]
    weight = actor["mlp.0.weight"]
    assert weight.shape[1] == total, (weight.shape, total)
    keep = torch.cat([torch.arange(0, start), torch.arange(stop, total)])

    for k in NORMALIZER_KEYS:
        actor[k] = actor[k][:, keep].clone()
    actor["mlp.0.weight"] = weight[:, keep].clone()

    hits = 0
    for state in ckpt["optimizer_state_dict"]["state"].values():
        exp_avg = state.get("exp_avg")
        if exp_avg is not None and tuple(exp_avg.shape) == tuple(weight.shape):
            state["exp_avg"] = state["exp_avg"][:, keep].clone()
            state["exp_avg_sq"] = state["exp_avg_sq"][:, keep].clone()
            hits += 1
    assert hits == 1, (
        f"expected 1 Adam state of shape {tuple(weight.shape)}, found {hits}")

    a.out_dir.mkdir(parents=True, exist_ok=False)
    out = a.out_dir / a.ckpt.name
    torch.save(ckpt, out)
    print(f"{a.term}: actor obs [{start}:{stop}] of {total} removed -> "
          f"{total - (stop - start)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
