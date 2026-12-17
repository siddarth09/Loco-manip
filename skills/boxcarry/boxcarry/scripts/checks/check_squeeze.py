"""Unit check of bilateral_compression and the squeeze/grip wiring.

Exits 1 on failure.

    python -m boxcarry.scripts.checks.check_squeeze [--env]

CPU part: synthetic forces on the box (robot frame, lateral axis u = (0, -1))
-> (c_L, c_R) and tanh(c_L/s) tanh(c_R/s). The env part maps the same
robot-frame forces to world with each env's pelvis lateral axis.
--env: builds a 16-env task, replaces mdp.side_force_w with the synthetic
forces and checks that squeeze == tanh*tanh * k_xy * k_tilt * gate and
grip == tanh*tanh * box_off_floor.
"""

from __future__ import annotations

import math
import sys

import torch

from boxcarry.tasks import mdp

S = 20.0
R2 = 30 / math.sqrt(2)
C30 = 40 * math.cos(math.radians(30))
S30 = 40 * math.sin(math.radians(30))
SIN120_40 = 40 * math.sin(math.radians(120))
# Robot frame: x forward, y left; forces on the box. Inward is -y for the left
# arm and +y for the right arm.
CASES = {
    # name: (f_left, f_right, expected tanh*tanh)
    "down_on_top": ((0.0, 0.0, -60.0), (0.0, 0.0, -60.0), 0.0),
    "down_plus_friction_same_dir": ((3.0, 0.0, -60.0), (3.0, 0.0, -60.0), 0.0),
    "opposing_40N": ((0.0, -40.0, 0.0), (0.0, 40.0, 0.0), math.tanh(2.0) ** 2),
    "opposing_20_30N": ((0.0, -20.0, 5.0), (0.0, 30.0, -5.0),
                        math.tanh(1.0) * math.tanh(1.5)),
    "opposing_diag_30N": ((-R2, -R2, 0.0), (R2, R2, 0.0),
                          math.tanh(R2 / S) ** 2),
    "one_sided_40N": ((0.0, -40.0, 0.0), (0.0, 0.0, 0.0), 0.0),
    "same_dir_fwd_40N": ((40.0, 0.0, 0.0), (40.0, 0.0, 0.0), 0.0),
    "same_dir_lateral_40N": ((0.0, -40.0, 0.0), (0.0, -40.0, 0.0), 0.0),
    "perpendicular_30_30": ((30.0, 0.0, 0.0), (0.0, 30.0, 0.0), 0.0),
    "fwd30_vs_-5_30": ((30.0, 0.0, 0.0), (-5.0, 30.0, 0.0), 0.0),
    "both_+x_60deg_apart_outward": ((C30, S30, 0.0), (C30, -S30, 0.0), 0.0),
    "front_plus_side": ((-30.0, 0.0, 0.0), (0.0, 30.0, 0.0), 0.0),
    "pair_120deg_40N": ((40.0, 0.0, 0.0), (-20.0, SIN120_40, 0.0), 0.0),
    "zero": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0),
    # Known to pay: both arms push forward and inward (net 69.3 N forward,
    # 20 N inward each).
    "KNOWN_both_+x_60deg_apart_inward": ((C30, -S30, 0.0), (C30, S30, 0.0),
                                         math.tanh(S30 / S) ** 2),
}


def synthetic(
    n: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CASES tiled to n rows: (f_left, f_right, expected)."""
    names = list(CASES)
    reps = n // len(names) + 1

    def column(i: int) -> torch.Tensor:
        return torch.tensor([CASES[k][i] for k in names], device=device)

    f_left = column(0).repeat(reps, 1)[:n]
    f_right = column(1).repeat(reps, 1)[:n]
    expected = column(2).repeat(reps)[:n]
    return f_left, f_right, expected


def to_world(f: torch.Tensor, u_lr: torch.Tensor) -> torch.Tensor:
    """Robot-frame (x forward, y left) forces to world, given right = u_lr."""
    fwd = torch.stack([-u_lr[:, 1], u_lr[:, 0]], -1)
    xy = f[:, :1] * fwd - f[:, 1:2] * u_lr
    return torch.cat([xy, f[:, 2:]], -1)


def check_cpu() -> bool:
    """Checks bilateral_compression on every case; returns True if all pass."""
    n = len(CASES)
    f_left, f_right, expected = synthetic(n, "cpu")
    u = torch.tensor([[0.0, -1.0]]).expand(n, 2)
    c_left, c_right = mdp.bilateral_compression(f_left, f_right, u)
    gain = torch.tanh(c_left / S) * torch.tanh(c_right / S)
    ok = True
    for i, name in enumerate(CASES):
        good = abs(float(gain[i]) - float(expected[i])) < 1e-5
        ok &= good
        net = torch.norm((f_left[i] + f_right[i])[:2])
        print(f"[{'ok' if good else 'FAIL'}] {name:34s} "
              f"c_L {float(c_left[i]):7.3f} c_R {float(c_right[i]):7.3f} "
              f"|net_h| {float(net):6.1f} N  tanh*tanh {float(gain[i]):.6f} "
              f"expected {float(expected[i]):.6f}")
    return ok


def check_env() -> bool:
    """Checks the squeeze and grip rewards with synthetic arm forces."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    import boxcarry.tasks  # noqa: F401  Registers the tasks.
    from boxcarry.rewards import box_rewards
    from boxcarry.tasks.links import LEFT_ARM_GRIP_BODIES

    n = 16
    cfg = load_env_cfg("Boxcarry-G1-Teacher")
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    zero = torch.zeros(n, env.action_manager.total_action_dim, device="cuda:0")
    for _ in range(30):
        env.step(zero)
    f_left, f_right, expected = synthetic(n, "cuda:0")
    u = mdp.pelvis_lateral_axis(env)
    f_left, f_right = to_world(f_left, u), to_world(f_right, u)

    def fake_side_force(env, sensor_name, body_names):
        return f_left if tuple(body_names) == LEFT_ARM_GRIP_BODIES else f_right

    real = mdp.side_force_w
    mdp.side_force_w = fake_side_force
    try:
        p = cfg.rewards["squeeze"].params
        squeeze = box_rewards.squeeze(env, **p)
        k_xy = torch.exp(-torch.square(mdp.box_xy_error(env) / p["xy_std_m"]))
        k_tilt = torch.exp(
            -torch.square(mdp.box_tilt_to_ref(env) / p["tilt_std_rad"]))
        k = k_xy * k_tilt * mdp.ref_grasp_phase(env, p["lifted_m"]).float()
        gp = cfg.rewards["grip"].params
        grip = box_rewards.grip(env, **gp)
        k_grip = mdp.box_off_floor(env, gp["lifted_m"]).float()
    finally:
        mdp.side_force_w = real
    ok = (bool(torch.allclose(squeeze, expected * k, atol=1e-5))
          and bool(torch.allclose(grip, expected * k_grip, atol=1e-5)))
    gate_open = int(mdp.ref_grasp_phase(env, p["lifted_m"]).sum())
    print(f"[{'ok' if ok else 'FAIL'}] env wiring: "
          "squeeze == tanh*tanh*k_xy*k_tilt*gate, "
          "grip == tanh*tanh*off_floor "
          f"(gate open {gate_open}/{n}, off floor {int(k_grip.sum())}/{n})")
    return ok


def main() -> int:
    """Returns the process exit code."""
    ok = check_cpu()
    if "--env" in sys.argv:
        ok &= check_env()
    print("SQUEEZE CHECK PASSED" if ok else "SQUEEZE CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
