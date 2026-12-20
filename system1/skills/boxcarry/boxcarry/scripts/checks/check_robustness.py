"""Robustness-level checks.

Covers playback rate, phase-to-frame mapping, velocity scaling, L = 0
equivalence, reset ranges, box-pose noise, curriculum stepping, the play cfg and
mass bounds.

    python -m boxcarry.scripts.checks.check_robustness [num_envs]
"""

import sys

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import torch

import boxcarry.tasks  # noqa: F401  Registers the tasks.
from boxcarry.tasks import mdp
from boxcarry.tasks.cfg.common import task_yaml
from boxcarry.tasks.cfg.events import HELDOUT_MASS_KG
from boxcarry.tasks.motion import deg2rad

DEV = "cuda:0"
Y = task_yaml()
RB, MO = Y["robustness"], Y["motion"]


def ok(cond: bool, msg: str) -> None:
    """Prints msg, or raises AssertionError(msg) if cond is false."""
    if not cond:
        raise AssertionError(msg)
    print("ok:", msg)


def check_play_cfg() -> None:
    """Play cfg: r = 1, no noise, L = 0 ranges, play delay."""
    for task in ("Boxcarry-G1-Teacher", "Boxcarry-G1-Teacher-Eval"):
        pc = load_env_cfg(task, play=True)
        m = pc.commands["motion"]
        term = pc.observations["actor"].terms["box_pose_b"]
        no_robust = (m.robust_box_offset_x is None
                     and m.robust_box_offset_y is None
                     and m.robust_box_offset_yaw is None
                     and m.robust_box_offset_away is None)
        ok(m.rate_dev == (0.0, 0.0) and no_robust,
           f"{task} play: rate_dev 0, no robust offset ranges")
        ok(term.func is mdp.box_pose_b and term.noise is None
           and not term.params, f"{task} play: box_pose_b clean, noise None")
        ok(not pc.curriculum, f"{task} play: no curriculum")
        ok(tuple(m.box_offset_x) == tuple(MO["box_offset_x_m"])
           and tuple(m.box_offset_away) == tuple(MO["box_offset_away_m"]),
           f"{task} play: L=0 offset ranges")
        actuators = pc.scene.entities["robot"].articulation.actuators
        lags = {a.delay_max_lag for a in actuators}
        ok(lags == {int(Y["dr"]["play_delay_steps"][1])},
           f"{task} play: delay max lag {lags}")
        ec = load_env_cfg(task)
        ok(ec.observations["critic"].terms["box_pose_b"].func is mdp.box_pose_b,
           f"{task}: critic box_pose_b clean")
        actor_ref = ec.observations["actor"].terms["motion_box_pose_b"]
        ok(actor_ref.func is mdp.motion_box_pose_b,
           f"{task}: motion_box_pose_b (reference) not noised")


def check_l0(env, cfg, command, n: int) -> None:
    """L = 0: r = 1, no extra RNG draws, unscaled velocities, clean obs."""
    ok(bool((command.rate == 1.0).all()), "L=0: all rates exactly 1")
    rng = torch.cuda.get_rng_state()
    r0 = command._sample_rate(n)
    noise_params = cfg.observations["actor"].terms["box_pose_b"].params
    x_noisy = mdp.box_pose_b_noisy(env, **noise_params)
    ok(torch.equal(rng, torch.cuda.get_rng_state()),
       "L=0: _sample_rate and box_pose_b_noisy draw no random numbers")
    ok(bool((r0 == 1.0).all()), "L=0: _sample_rate -> 1")
    ok(torch.equal(x_noisy, mdp.box_pose_b(env)),
       "L=0: box_pose_b_noisy == box_pose_b exactly")
    c = command.cfg
    ok(command._lerp_range(c.box_offset_x, c.robust_box_offset_x)
       == c.box_offset_x
       and command._lerp_range(c.box_offset_away, c.robust_box_offset_away)
       == c.box_offset_away,
       "L=0: offset ranges == motion.box_offset_*")
    rows = command.gidx
    ok(torch.equal(command.joint_vel, command.m_joint_vel[rows])
       and torch.equal(command.body_lin_vel_w,
                       command._xv(command.m_body_lin_vel[rows])),
       "L=0: reference velocities == raw clip velocities")
    t_before = command.time_steps.clone()
    command._update_command()
    expected = torch.minimum(t_before + 1, command.clip_len[command.clip] - 1)
    ok(torch.equal(command.time_steps, expected),
       "L=0: clock advances exactly as min(t + 1, T - 1)")


def check_rate_sampling(command) -> None:
    """Rate range at L = 1 and L = 0.5."""
    command.set_robust_level(1.0)
    r = command._sample_rate(100000)
    lo, hi = 1.0 - RB["rate_dev"][0], 1.0 + RB["rate_dev"][1]
    ok(r.min() >= lo and r.max() <= hi
       and r.min() < lo + 0.01 and r.max() > hi - 0.01,
       f"L=1: rate in [{r.min():.4f}, {r.max():.4f}] within [{lo}, {hi}], "
       f"mean {r.mean():.4f} (expected {(lo + hi) / 2:.4f})")
    command.set_robust_level(0.5)
    lo5, hi5 = command.rate_range()
    ok(abs(lo5 - (1 - 0.5 * RB["rate_dev"][0])) < 1e-12
       and abs(hi5 - (1 + 0.5 * RB["rate_dev"][1])) < 1e-12,
       f"L=0.5: rate range ({lo5}, {hi5})")


def check_phase_and_velocity(env, command, ids: torch.Tensor) -> None:
    """Phase-to-frame mapping and velocity scaling at fixed rates."""
    anchor = command.motion_anchor_body_index
    for rate in (1.0 - RB["rate_dev"][0], 0.8, 1.0, 1.25):
        env._reset_idx(ids)
        command.rate[:] = rate
        t0 = command.time_steps.clone()
        n_frames = command.clip_len[command.clip]
        for k in range(1, 121):
            command._update_command()
            expected = torch.minimum(
                torch.floor(t0.double() + k * rate + 0.5).long(), n_frames - 1)
            if not torch.equal(command.time_steps, expected):
                diff = (command.time_steps - expected).abs().max().item()
                raise AssertionError(
                    f"rate {rate} step {k}: frame mismatch, max diff {diff}")
        rows = command.gidx
        xv = command._xv
        errs = [
            command.joint_vel - rate * command.m_joint_vel[rows],
            command.body_lin_vel_w - rate * xv(command.m_body_lin_vel[rows]),
            command.body_ang_vel_w - rate * xv(command.m_body_ang_vel[rows]),
            command.anchor_lin_vel_w
            - rate * xv(command.m_body_lin_vel[rows, anchor]),
            command.anchor_ang_vel_w
            - rate * xv(command.m_body_ang_vel[rows, anchor]),
            command.box_ref_lin_vel_w - rate * xv(command.m_box_lin_vel[rows]),
            command.command[:, 29:] - rate * command.m_joint_vel[rows],
        ]
        ok(max(float(e.abs().max()) for e in errs) < 1e-5,
           f"rate {rate}: frame = min(round(t0 + k r), T-1) for 120 steps; "
           "7 reference velocity terms scaled by r")


def check_reset_ranges(env, command, robustness, ids: torch.Tensor) -> None:
    """Reset velocities scaled by r and box offset ranges at L = 1."""
    # Carry starts have nonzero reference velocities.
    command.set_robust_level(1.0)
    command._sample_rate = lambda k: torch.full((k,), 1.25, device=DEV)
    env._reset_idx(ids)
    joint_vel = command.robot.data.joint_vel
    carry = command.carry_start
    ok(torch.allclose(joint_vel[carry],
                      1.25 * command.m_joint_vel[command.gidx][carry],
                      atol=1e-4),
       f"reset joint_vel = 1.25 x reference on {int(carry.sum())} carry starts")
    del command._sample_rate

    # Curriculum index 4 so resets keep L = 1.
    robustness.idx = 4
    command.set_robust_level(1.0)
    keys = ("box_offset_x", "box_offset_y", "box_offset_yaw", "box_offset_away")
    lohi = {k: command._lerp_range(getattr(command.cfg, k),
                                   getattr(command.cfg, "robust_" + k))
            for k in keys}
    yaw = deg2rad(tuple(RB["box_offset_yaw_deg"]))
    ok(lohi["box_offset_x"] == tuple(RB["box_offset_x_m"])
       and lohi["box_offset_y"] == tuple(RB["box_offset_y_m"])
       and all(abs(a - b) < 1e-12 for a, b in zip(lohi["box_offset_yaw"], yaw))
       and lohi["box_offset_away"] == tuple(RB["box_offset_away_m"]),
       f"L=1 offset ranges {lohi}")
    away = []
    for _ in range(8):
        env._reset_idx(ids)
        away.append(command.metrics["box_offset_away_m"].clone())
    away = torch.cat(away)
    ok(away.max() <= RB["box_offset_away_m"][1] + 1e-6
       and away.max() > MO["box_offset_away_m"][1],
       f"L=1: away offset max {away.max():.3f} m "
       f"(> L=0 max {MO['box_offset_away_m'][1]})")


def check_box_pose_noise(env, cfg, command) -> None:
    """Box-pose noise std at L = 1 and 0.5."""
    p = cfg.observations["actor"].terms["box_pose_b"].params
    for level in (1.0, 0.5):
        command.set_robust_level(level)
        clean = mdp.box_pose_b(env)
        d = torch.stack(
            [mdp.box_pose_b_noisy(env, **p) - clean for _ in range(200)])
        std_pos, std_rot = float(d[..., :3].std()), float(d[..., 3:].std())
        target_pos, target_rot = level * p["pos_std_m"], level * p["rot6_std"]
        ok(abs(std_pos - target_pos) < 0.05 * target_pos
           and abs(std_rot - target_rot) < 0.05 * target_rot,
           f"L={level}: box_pose_b noise std pos {std_pos:.4f} "
           f"(target {target_pos}), rot6 {std_rot:.4f} (target {target_rot})")


def check_curriculum_stepping(
    env, command, robustness, mass, levels_kg, ids: torch.Tensor
) -> None:
    """Robustness curriculum waits for the mass top level, then advances."""
    cm = env.curriculum_manager
    robustness.idx, robustness.ema = 0, 0.0
    robustness.level_start_it, robustness.base_step = None, None
    mass.level = 0
    spi = cm._term_cfgs[cm._term_names.index("robustness")].params[
        "steps_per_iter"]
    env.common_step_counter = 1
    cm.compute(ids[:8])
    ok(robustness.idx == 0 and robustness.level_start_it is None
       and command.robust_level == 0.0,
       "mass below top: robustness inactive at L=0")
    mass.level = len(levels_kg) - 1
    mass._set_level(env, levels_kg, float(Y["box"]["mass_nominal_kg"]),
                    "box_mass")
    env.common_step_counter += 10 * spi
    cm.compute(ids[:8])
    start = robustness.level_start_it
    ok(start == 10 and robustness.idx == 0,
       f"mass at top: robustness active, counters start at it {start}")
    robustness.ema = 0.9
    env.common_step_counter += 299 * spi
    cm.compute(ids[:0])
    ok(robustness.idx == 0, "ema >= 0.4 but 299 iters: no advance")
    env.common_step_counter += 1 * spi
    cm.compute(ids[:0])
    ok(robustness.idx == 1 and command.robust_level == 0.25
       and robustness.ema == 0.0,
       "ema >= 0.4 after 300 iters: L 0 -> 0.25, ema reset")
    env.common_step_counter += 1999 * spi
    cm.compute(ids[:0])
    ok(robustness.idx == 1, "ema 0, 1999 iters: no advance")
    env.common_step_counter += 1 * spi
    cm.compute(ids[:0])
    ok(robustness.idx == 2 and command.robust_level == 0.5
       and robustness.n_fallback == 1,
       "2000 iters at level: fallback L 0.25 -> 0.5")
    for _ in range(5):
        env.common_step_counter += 2000 * spi
        cm.compute(ids[:0])
    ok(robustness.idx == 4 and command.robust_level == 1.0,
       "fallback stops at L=1")
    state = cm._curriculum_state["robustness"]
    logged = {"level", "success_ema", "rate_lo", "rate_hi", "rate_mean"}
    ok(logged <= set(state),
       f"logged keys {sorted(state)}")


def main() -> None:
    """Entry point; see the module docstring."""
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    check_play_cfg()

    levels_kg = [tuple(x) for x in Y["box"]["mass_curriculum"]["levels_kg"]]
    all_ranges = levels_kg + [tuple(Y["box"]["mass_range_kg"])]
    ok(all(HELDOUT_MASS_KG[0] < a <= b < HELDOUT_MASS_KG[1]
           for a, b in all_ranges),
       f"mass levels {levels_kg} inside held-out gap {HELDOUT_MASS_KG}")

    # Episode length vs the slowest playback.
    cfg = load_env_cfg("Boxcarry-G1-Teacher")
    assert "robustness" in cfg.curriculum, "needs robustness.enabled: true"
    # Rate checks assume r from the robustness level only.
    cfg.commands["motion"].clip_rate = {}
    cfg.commands["motion"].prelift_start_prob = 0.0
    # The level checks below start from level 0; the yaml may resume higher.
    for term in ("robustness", "box_mass"):
        if term in cfg.curriculum:
            cfg.curriculum[term].params["start_level"] = 0
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg=cfg, device=DEV)
    env.reset()
    command = mdp.cmd(env)
    cm = env.curriculum_manager
    robustness = cm._term_cfgs[cm._term_names.index("robustness")].func
    mass = cm._term_cfgs[cm._term_names.index("box_mass")].func
    rate_min = 1.0 - RB["rate_dev"][0]
    valid = command.valid_clips
    remaining = command.clip_len[valid] - 1 - command.start_lo[valid]
    steps = (remaining.float() / rate_min).ceil().max().item()
    ok(steps * env.step_dt < cfg.episode_length_s,
       f"longest pre-grasp start to clip end at r={rate_min}: "
       f"{steps * env.step_dt:.2f} s < episode_length_s "
       f"{cfg.episode_length_s}")
    ok(command.robust_level == 0.0 and robustness.idx == 0,
       "robustness level 0 after env.reset()")

    ids = torch.arange(n, device=DEV)
    check_l0(env, cfg, command, n)
    check_rate_sampling(command)
    check_phase_and_velocity(env, command, ids)
    check_reset_ranges(env, command, robustness, ids)
    check_box_pose_noise(env, cfg, command)
    check_curriculum_stepping(env, command, robustness, mass, levels_kg, ids)

    # Masses after resets at the top mass level.
    env._reset_idx(ids)
    masses = mass._masses(env)
    ok(float(masses.min()) >= levels_kg[-1][0] - 1e-3
       and float(masses.max()) <= levels_kg[-1][1] + 1e-3,
       f"top mass level: masses in [{masses.min():.3f}, {masses.max():.3f}]")

    # Rollout at L = 1 with zero action: finite obs, rates logged.
    command.set_robust_level(1.0)
    env._reset_idx(ids)
    zero = torch.zeros(n, env.action_manager.total_action_dim, device=DEV)
    for _ in range(30):
        obs, *_ = env.step(zero)
    ok(all(torch.isfinite(o).all().item() for o in obs.values()),
       "L=1 rollout: obs finite")
    ok(float(command.rate.min()) >= 1.0 - RB["rate_dev"][0] - 1e-6
       and float(command.rate.max()) <= 1.0 + RB["rate_dev"][1] + 1e-6
       and float(command.rate.std()) > 0.05,
       f"L=1 rollout: rates [{command.rate.min():.3f}, "
       f"{command.rate.max():.3f}]")
    print("ROBUSTNESS CHECK PASSED")


if __name__ == "__main__":
    main()
