"""Remove an actor observation term from a checkpoint: actor first-layer columns, obs-normalizer
entries and the matching Adam moments. Critic untouched. Rationale: docs/walkthrough.md.

  python -m boxcarry.scripts.drop_actor_obs <in model_N.pt> <out_dir> --term box_contact_forces

out_dir is created under logs/rsl_rl/boxcarry_g1_teacher/ so train.sh --resume accepts it.
The slice is read from the env built with the term enabled (yaml flag overridden in memory).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import boxcarry.tasks.env_cfg as E

FLAG = ("observations", "actor_contact_forces")
TERM_FLAG = {"box_contact_forces": FLAG}


def term_slice(term: str) -> tuple[int, int, int]:
    """(start, stop, total) of term in the concatenated actor obs with the term enabled."""
    from mjlab.envs import ManagerBasedRlEnv

    orig = E.task_yaml

    def patched() -> dict:
        y = orig()
        y[TERM_FLAG[term][0]][TERM_FLAG[term][1]] = True
        return y

    E.task_yaml = patched
    try:
        cfg = E.boxcarry_env_cfg(subset="train")
    finally:
        E.task_yaml = orig
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    om = env.observation_manager
    names = om.active_terms["actor"]
    dims = [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim["actor"]]
    env.close()
    start = sum(dims[: names.index(term)])
    return start, start + dims[names.index(term)], sum(dims)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--term", default="box_contact_forces", choices=sorted(TERM_FLAG))
    a = ap.parse_args()

    start, stop, total = term_slice(a.term)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    w = sd["mlp.0.weight"]
    assert w.shape[1] == total, (w.shape, total)
    keep = torch.cat([torch.arange(0, start), torch.arange(stop, total)])

    for k in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
        sd[k] = sd[k][:, keep].clone()
    sd["mlp.0.weight"] = w[:, keep].clone()

    hits = 0
    for st in ck["optimizer_state_dict"]["state"].values():
        if st.get("exp_avg") is not None and tuple(st["exp_avg"].shape) == tuple(w.shape):
            st["exp_avg"] = st["exp_avg"][:, keep].clone()
            st["exp_avg_sq"] = st["exp_avg_sq"][:, keep].clone()
            hits += 1
    assert hits == 1, f"expected 1 Adam state of shape {tuple(w.shape)}, found {hits}"

    a.out_dir.mkdir(parents=True, exist_ok=False)
    out = a.out_dir / a.ckpt.name
    torch.save(ck, out)
    print(f"{a.term}: actor obs [{start}:{stop}] of {total} removed -> {total - (stop - start)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
