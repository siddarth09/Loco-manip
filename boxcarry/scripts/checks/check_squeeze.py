"""Unit check of bilateral_compression and the squeeze / grip wiring. Exit 1 on failure.

    python -m boxcarry.scripts.checks.check_squeeze [--env]

CPU part: synthetic forces on the box (robot frame, lateral axis u = (0, -1)) -> (c_L, c_R) and
tanh(c_L/s) tanh(c_R/s). The env part maps the same robot-frame forces to world with each env's
pelvis lateral axis.
--env: builds a 16-env task, replaces mdp.side_force_w with the synthetic forces and checks that
R.squeeze == tanh*tanh * k_xy * k_tilt * gate and R.grip == tanh*tanh * box_off_floor.
"""

from __future__ import annotations

import math
import sys

import torch

from boxcarry.tasks import mdp as M

S = 20.0
R2 = 30 / math.sqrt(2)
C30, S30 = 40 * math.cos(math.radians(30)), 40 * math.sin(math.radians(30))
# Robot frame: x forward, y left; forces on the box. Left arm inward = -y, right arm inward = +y.
CASES = {
    # name: (f_left, f_right, expected tanh*tanh)
    "down_on_top": ((0.0, 0.0, -60.0), (0.0, 0.0, -60.0), 0.0),
    "down_plus_friction_same_dir": ((3.0, 0.0, -60.0), (3.0, 0.0, -60.0), 0.0),
    "opposing_40N": ((0.0, -40.0, 0.0), (0.0, 40.0, 0.0), math.tanh(2.0) ** 2),
    "opposing_20_30N": ((0.0, -20.0, 5.0), (0.0, 30.0, -5.0), math.tanh(1.0) * math.tanh(1.5)),
    "opposing_diag_30N": ((-R2, -R2, 0.0), (R2, R2, 0.0), math.tanh(R2 / S) ** 2),
    "one_sided_40N": ((0.0, -40.0, 0.0), (0.0, 0.0, 0.0), 0.0),
    "same_dir_fwd_40N": ((40.0, 0.0, 0.0), (40.0, 0.0, 0.0), 0.0),
    "same_dir_lateral_40N": ((0.0, -40.0, 0.0), (0.0, -40.0, 0.0), 0.0),
    "perpendicular_30_30": ((30.0, 0.0, 0.0), (0.0, 30.0, 0.0), 0.0),
    "fwd30_vs_-5_30": ((30.0, 0.0, 0.0), (-5.0, 30.0, 0.0), 0.0),
    "both_+x_60deg_apart_outward": ((C30, S30, 0.0), (C30, -S30, 0.0), 0.0),
    "front_plus_side": ((-30.0, 0.0, 0.0), (0.0, 30.0, 0.0), 0.0),
    "pair_120deg_40N": ((40.0, 0.0, 0.0), (-20.0, 40 * math.sin(math.radians(120)), 0.0), 0.0),
    "zero": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0),
    # Known, pays: both arms push forward and inward (net 69.3 N forward, 20 N inward each).
    "KNOWN_both_+x_60deg_apart_inward": ((C30, -S30, 0.0), (C30, S30, 0.0), math.tanh(S30 / S) ** 2),
}


def synthetic(n: int, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    names = list(CASES)
    rep = n // len(names) + 1
    fl = torch.tensor([CASES[k][0] for k in names], device=device).repeat(rep, 1)[:n]
    fr = torch.tensor([CASES[k][1] for k in names], device=device).repeat(rep, 1)[:n]
    ex = torch.tensor([CASES[k][2] for k in names], device=device).repeat(rep)[:n]
    return fl, fr, ex


def to_world(f: torch.Tensor, u_lr: torch.Tensor) -> torch.Tensor:
    """Robot-frame (x forward, y left) forces -> world, using right = u_lr, forward = rot(-90 deg) of left."""
    fwd = torch.stack([-u_lr[:, 1], u_lr[:, 0]], -1)
    xy = f[:, :1] * fwd - f[:, 1:2] * u_lr
    return torch.cat([xy, f[:, 2:]], -1)


def check_cpu() -> bool:
    n = len(CASES)
    fl, fr, ex = synthetic(n, "cpu")
    u = torch.tensor([[0.0, -1.0]]).expand(n, 2)
    cl, cr = M.bilateral_compression(fl, fr, u)
    g = torch.tanh(cl / S) * torch.tanh(cr / S)
    ok = True
    for i, k in enumerate(CASES):
        good = abs(float(g[i]) - float(ex[i])) < 1e-5
        ok &= good
        net = torch.norm((fl[i] + fr[i])[:2])
        print(f"[{'ok' if good else 'FAIL'}] {k:34s} c_L {float(cl[i]):7.3f} c_R {float(cr[i]):7.3f} "
              f"|net_h| {float(net):6.1f} N  tanh*tanh {float(g[i]):.6f} expected {float(ex[i]):.6f}")
    return ok


def check_env() -> bool:
    import boxcarry.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    from boxcarry.rewards import box_rewards as R
    from boxcarry.tasks.links import LEFT_ARM_GRIP_BODIES

    n = 16
    cfg = load_env_cfg("Boxcarry-G1-Teacher")
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    for _ in range(30):
        env.step(torch.zeros(n, env.action_manager.total_action_dim, device="cuda:0"))
    fl, fr, ex = synthetic(n, "cuda:0")
    u = M.pelvis_lateral_axis(env)
    fl, fr = to_world(fl, u), to_world(fr, u)
    real = M.side_force_w
    M.side_force_w = lambda env, sensor_name, body_names: fl if tuple(body_names) == LEFT_ARM_GRIP_BODIES else fr
    try:
        p = cfg.rewards["squeeze"].params
        sq = R.squeeze(env, **p)
        k = (torch.exp(-torch.square(M.box_xy_error(env) / p["xy_std_m"]))
             * torch.exp(-torch.square(M.box_tilt_to_ref(env) / p["tilt_std_rad"]))
             * M.ref_grasp_phase(env, p["lifted_m"]).float())
        gp = cfg.rewards["grip"].params
        gr = R.grip(env, **gp)
        kg = M.box_off_floor(env, gp["lifted_m"]).float()
    finally:
        M.side_force_w = real
    ok = bool(torch.allclose(sq, ex * k, atol=1e-5)) and bool(torch.allclose(gr, ex * kg, atol=1e-5))
    print(f"[{'ok' if ok else 'FAIL'}] env wiring: squeeze == tanh*tanh*k_xy*k_tilt*gate, grip == tanh*tanh*off_floor "
          f"(gate open {int(M.ref_grasp_phase(env, p['lifted_m']).sum())}/{n}, off floor {int(kg.sum())}/{n})")
    return ok


if __name__ == "__main__":
    ok = check_cpu()
    if "--env" in sys.argv:
        ok &= check_env()
    print("SQUEEZE CHECK PASSED" if ok else "SQUEEZE CHECK FAILED")
    sys.exit(0 if ok else 1)
