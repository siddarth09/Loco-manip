"""Box-mass curriculum check: per-env box masses read back after resets.

Forces each level in turn, resets half the envs, and asserts their masses lie
in the level range while the other half keep the previous level's masses.
Prints subtree mass and inertia to show set_const ran.

    python -m boxcarry.scripts.checks.check_mass_curriculum
"""

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import torch

import boxcarry.tasks  # noqa: F401  Registers the tasks.

NUM_ENVS = 512
DEV = "cuda:0"


def main() -> None:
    """Entry point; see the module docstring."""
    n = NUM_ENVS
    half = n // 2
    cfg = load_env_cfg("Boxcarry-G1-Teacher")
    cfg.scene.num_envs = n
    print("box_mass mode:", cfg.events["box_mass"].mode,
          "curriculum:", list(cfg.curriculum))
    env = ManagerBasedRlEnv(cfg=cfg, device=DEV)
    term_cfg = env.curriculum_manager._term_cfgs[0]
    curriculum = term_cfg.func
    params = term_cfg.params
    levels = params["levels_kg"]

    def report(tag: str) -> None:
        m = curriculum._masses(env)
        print(f"{tag}: level {curriculum.level} range "
              f"{levels[curriculum.level]} mass min {m.min():.4f} "
              f"max {m.max():.4f} mean {m.mean():.4f} "
              f"distinct {len(torch.unique(m))}")

    env.reset()
    report("after env.reset()")
    env.extras.setdefault("log", {})
    ids = torch.arange(n, device=DEV)
    for level in range(1, len(levels)):
        curriculum.level = level
        curriculum._set_level(env, levels, params["nominal_kg"], "box_mass")
        env.common_step_counter += 1
        before = curriculum._masses(env).clone()
        env._reset_idx(ids[:half])
        m = curriculum._masses(env)
        assert torch.equal(m[half:], before[half:]), (
            "untouched envs changed mass")
        assert not torch.equal(m[:half], before[:half])
        lo, hi = levels[level]
        print(f"level {level} {levels[level]}: reset half -> reset envs mass "
              f"[{m[:half].min():.4f}, {m[:half].max():.4f}], untouched envs "
              f"[{m[half:].min():.4f}, {m[half:].max():.4f}]")
        assert (m[:half] >= lo - 1e-4).all() and (m[:half] <= hi + 1e-4).all()
        env._reset_idx(ids[half:])
    body = curriculum._box_body
    model = env.sim.model
    print("body_subtreemass box (first 4):",
          model.body_subtreemass[:4, body].tolist(),
          "mass:", model.body_mass[:4, body].tolist())
    print("body_inertia box (first 2):", model.body_inertia[:2, body].tolist())
    zero = torch.zeros(n, env.action_manager.total_action_dim, device=DEV)
    for _ in range(20):
        obs, *_ = env.step(zero)
    print("obs finite:",
          all(torch.isfinite(v).all().item() for v in obs.values()))
    print("untouched envs kept their mass exactly at every level (torch.equal)")
    print("CURRICULUM CHECK PASSED")


if __name__ == "__main__":
    main()
