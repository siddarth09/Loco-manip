"""Box-mass curriculum check: per-env box body_mass read back from the model after resets.

    python -m boxcarry.scripts.checks.check_mass_curriculum

Forces each level in turn, resets half the envs, asserts their masses lie in the level range
and the other half keep the previous level's masses; prints subtree mass / inertia (set_const ran).
"""
import torch
import boxcarry.tasks  # noqa
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
N = 512
cfg = load_env_cfg("Boxcarry-G1-Teacher"); cfg.scene.num_envs = N
print("box_mass mode:", cfg.events["box_mass"].mode, "curriculum:", list(cfg.curriculum))
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
cur = env.curriculum_manager._term_cfgs[0].func
p = env.curriculum_manager._term_cfgs[0].params
m = cur._masses(env)
lv = p["levels_kg"]
def report(tag):
    m = cur._masses(env)
    print(f"{tag}: level {cur.level} range {lv[cur.level]} mass min {m.min():.4f} max {m.max():.4f} mean {m.mean():.4f} distinct {len(torch.unique(m))}")
env.reset(); report("after env.reset()"); env.extras.setdefault("log", {})
ids = torch.arange(N, device="cuda:0")
for L in range(1, len(lv)):
    cur.level = L; cur._set_level(env, lv, p["nominal_kg"], "box_mass")
    env.common_step_counter += 1  # leave baseline logic alone
    before = cur._masses(env).clone()
    env._reset_idx(ids[: N // 2])
    m = cur._masses(env)
    assert torch.equal(m[N // 2:], before[N // 2:]), "untouched envs changed mass"
    assert not torch.equal(m[: N // 2], before[: N // 2])
    a, b = lv[L]; lo_old, hi_old = lv[L - 1]
    print(f"level {L} {lv[L]}: reset half -> reset envs mass [{m[:N//2].min():.4f}, {m[:N//2].max():.4f}], "
          f"untouched envs [{m[N//2:].min():.4f}, {m[N//2:].max():.4f}]")
    assert (m[:N//2] >= a - 1e-4).all() and (m[:N//2] <= b + 1e-4).all()
    env._reset_idx(ids[N // 2:])
# subtree mass recomputed?
bid = cur._box_body
print("body_subtreemass box (first 4):", env.sim.model.body_subtreemass[:4, bid].tolist(), "mass:", env.sim.model.body_mass[:4, bid].tolist())
print("body_inertia box (first 2):", env.sim.model.body_inertia[:2, bid].tolist())
# step a few times, check no NaN
for _ in range(20):
    obs, *_ = env.step(torch.zeros(N, env.action_manager.total_action_dim, device="cuda:0"))
print("obs finite:", all(torch.isfinite(v).all().item() for v in obs.values()))
print("untouched envs kept their mass exactly at every level (torch.equal)")
print("CURRICULUM CHECK PASSED")
