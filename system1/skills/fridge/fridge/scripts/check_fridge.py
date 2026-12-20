"""CPU MuJoCo checks of the fridge asset and seal torque (no robot).

    MUJOCO_GL=egl python -m fridge.scripts.check_fridge [--no-render]

Physics: dt 0.005, implicitfast, pyramidal cone, 10 solver iterations (mjlab
tracking defaults). Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import math
import sys

import mujoco
import numpy as np

from fridge.assets import seal
from fridge.assets.fridge import (
    ASSETS,
    DOOR_BODY,
    DOOR_JOINT,
    HANDLE_SITE,
    FridgeParams,
    fridge_spec,
    handle_geom_names,
)

DT = 0.005
HAND_R = 0.035
HAND_HALF = 0.04
SETTLE_S = 0.5
RESULTS: list[tuple[str, bool, str]] = []


def build(params: FridgeParams, hook: bool) -> mujoco.MjModel:
    """Fridge + floor model; hook adds a mocap hand capsule."""
    spec = fridge_spec(params)
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[3, 3, 0.05], rgba=[0.55, 0.45, 0.35, 1])
    spec.worldbody.add_light(pos=[1.5, -1.0, 2.5], dir=[-0.5, 0.3, -1],
                             diffuse=[0.8, 0.8, 0.8])
    if hook:
        body = spec.worldbody.add_body(name="hook", mocap=True)
        body.add_geom(name="hook_capsule", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                      fromto=[0, -HAND_HALF, 0, 0, HAND_HALF, 0],
                      size=[HAND_R, 0, 0], rgba=[0.2, 0.6, 0.9, 1],
                      friction=[1.0, 0.005, 0.0001], condim=1)
    return spec.compile()


class Sim:
    """Fridge simulation with the seal torque applied every step."""

    def __init__(self, params: FridgeParams, hook: bool = False):
        self.params = params
        self.m = build(params, hook)
        self.d = mujoco.MjData(self.m)
        joint = self.m.joint(DOOR_JOINT)
        self.qadr, self.dadr = joint.qposadr[0], joint.dofadr[0]
        self.door = self.m.body(DOOR_BODY).id
        self.site = self.m.site(HANDLE_SITE).id
        mujoco.mj_forward(self.m, self.d)

    @property
    def q(self) -> float:
        return float(self.d.qpos[self.qadr])

    @property
    def qd(self) -> float:
        return float(self.d.qvel[self.dadr])

    def step(self, pull: float = 0.0) -> None:
        """One physics step; pull [N] acts at the handle site, door normal."""
        d = self.d
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[self.dadr] = seal.seal_torque(self.q)
        if pull:
            normal = d.xmat[self.door].reshape(3, 3)[:, 0]
            mujoco.mj_applyFT(self.m, d, pull * normal, np.zeros(3),
                              d.site_xpos[self.site], self.door,
                              d.qfrc_applied)
        mujoco.mj_step(self.m, d)

    def settle(self, duration: float = SETTLE_S) -> None:
        for _ in range(int(duration / DT)):
            self.step()


def report(name: str, ok: bool, msg: str) -> None:
    """Records and prints one check result."""
    RESULTS.append((name, ok, msg))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")


def _hook_start(params: FridgeParams) -> np.ndarray:
    """Hand capsule centre in the handle gap at grasp height, door frame."""
    face = params.geometry["lower_door"]["max"][0]
    return np.array([face + params.handle_gap / 2, -params.handle_dist,
                     params.grasp_z])


def measure_breakaway(params: FridgeParams,
                      rate: float = 5.0) -> tuple[float, float]:
    """Pull force [N] at which the door passes q0 and q1 under a ramp.

    Args:
        params: Fridge parameters.
        rate: Force ramp [N/s], normal to the door at the handle site.
    """
    sim = Sim(params)
    sim.settle()
    f_q0 = f_q1 = None
    t = 0.0
    while t < 30.0 and f_q1 is None:
        force = rate * t
        sim.step(pull=force)
        if f_q0 is None and sim.q > seal.Q0:
            f_q0 = force
        if f_q1 is None and sim.q > seal.Q1:
            f_q1 = force
        t += DT
    return f_q0, f_q1


def test_rest(params: FridgeParams) -> None:
    """Checks 1 and 5: the closed door stays put without jitter."""
    sim = Sim(params)
    qs, qds = [], []
    for _ in range(int(3.0 / DT)):
        sim.step()
        qs.append(sim.q)
        qds.append(sim.qd)
    qs, qds = np.array(qs), np.array(qds)
    ok = np.abs(qs).max() < math.radians(0.5)
    report("1 rest 3 s (gravity + seal)", ok,
           f"max|q|={math.degrees(np.abs(qs).max()):.4f} deg, "
           f"final q={math.degrees(qs[-1]):.4f} deg")
    tail = np.abs(qds[int(1.0 / DT):]).max()
    ok_still = tail < 1e-3 and qs.min() > -math.radians(0.5)
    report("5 no jitter/penetration at rest", ok_still,
           f"max|qvel| (t>1 s)={tail:.2e} rad/s, "
           f"min q={math.degrees(qs.min()):.4f} deg "
           f"(limit penetration), ncon={sim.d.ncon}")


def _geom_points(m: mujoco.MjModel, d: mujoco.MjData,
                 geom: int) -> tuple[np.ndarray, float]:
    """Box: 8 vertices, radius 0. Capsule: segment endpoints, radius."""
    rot = d.geom_xmat[geom].reshape(3, 3)
    size = m.geom_size[geom]
    if m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1)
                          for k in (-1, 1)])
        return d.geom_xpos[geom] + (signs * size) @ rot.T, 0.0
    axis = rot[:, 2] * size[1]
    ends = np.stack([d.geom_xpos[geom] - axis, d.geom_xpos[geom] + axis])
    return ends, size[0]


def test_clearance(params: FridgeParams) -> None:
    """Check 5b: door geoms clear the cabinet (x) and upper door (z).

    Exact for these axis-aligned static boxes.
    """
    sim = Sim(params)
    m, d = sim.m, sim.d
    cabinet, upper = m.geom("cabinet").id, m.geom("upper_door").id
    cabinet_front = d.geom_xpos[cabinet][0] + m.geom_size[cabinet][0]
    upper_bottom = d.geom_xpos[upper][2] - m.geom_size[upper][2]
    door_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == sim.door]
    dx, dz = np.inf, np.inf
    for deg in np.linspace(0, params.hinge_range_deg[1], 111):
        d.qpos[sim.qadr] = math.radians(deg)
        mujoco.mj_kinematics(m, d)
        for geom in door_geoms:
            points, radius = _geom_points(m, d, geom)
            dx = min(dx, (points[:, 0] - radius).min() - cabinet_front)
            dz = min(dz, upper_bottom - (points[:, 2] + radius).max())
    report("5b door/fridge geometric clearance over 0..110 deg",
           dx > 0 and dz > 0,
           f"min x-gap to cabinet front={dx * 1000:.1f} mm, min z-gap to "
           f"upper door={dz * 1000:.1f} mm (pair also excluded from contact)")


def test_pull(params: FridgeParams, frac: float,
              f_break: float) -> tuple[float, float | None]:
    """Constant pull of frac * f_break for 4 s.

    Returns:
        (max door angle [rad], time [s] the door first passed 60 deg or None).
    """
    sim = Sim(params)
    sim.settle()
    q_max, t60 = 0.0, None
    for i in range(int(4.0 / DT)):
        sim.step(pull=frac * f_break)
        q_max = max(q_max, sim.q)
        if t60 is None and sim.q > math.radians(60):
            t60 = (i + 1) * DT
    return q_max, t60


def _hook_contacts(sim: Sim, hook_geom: int, handle_ids: set[int],
                   panel: int, f6: np.ndarray) -> tuple[bool, bool, float]:
    """(hook-handle contact, hook-panel contact, max handle normal force)."""
    m, d = sim.m, sim.d
    on_handle = on_panel = False
    f_max = 0.0
    for k in range(d.ncon):
        con = d.contact[k]
        pair = {con.geom1, con.geom2}
        if hook_geom not in pair:
            continue
        other = (pair - {hook_geom}).pop()
        if other in handle_ids:
            on_handle = True
            mujoco.mj_contactForce(m, d, k, f6)
            f_max = max(f_max, abs(f6[0]))
        elif other == panel:
            on_panel = True
    return on_handle, on_panel, f_max


def test_hook(params: FridgeParams, render: bool) -> list[np.ndarray]:
    """Check 4: a mocap capsule hooked behind the bar swings the door open.

    The capsule moves on an arc about the hinge (30 deg/s up to 80 deg).

    Returns:
        Rendered frames at 30 fps (empty if render is False).
    """
    sim = Sim(params, hook=True)
    m, d = sim.m, sim.d
    c0 = _hook_start(params)
    hook_geom = m.geom("hook_capsule").id
    handle_ids = {m.geom(n).id for n in handle_geom_names()}
    panel = m.geom("door_panel").id

    rate = math.radians(30.0)
    phi_end = math.radians(80.0)
    duration = 4.0
    frames = []
    renderer = None
    if render:
        renderer = mujoco.Renderer(m, 360, 480)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.15, -0.3, 0.55]
        cam.distance, cam.azimuth, cam.elevation = 2.3, 150.0, -20.0
    handle_steps = panel_steps = 0
    f_max = 0.0
    hooked_at_60 = False
    q_trace = []
    f6 = np.zeros(6)
    for i in range(int(duration / DT)):
        phi = min(rate * (i * DT), phi_end)
        c, s = math.cos(phi), math.sin(phi)
        d.mocap_pos[0] = [c * c0[0] - s * c0[1], s * c0[0] + c * c0[1], c0[2]]
        d.mocap_quat[0] = [math.cos(phi / 2), 0, 0, math.sin(phi / 2)]
        sim.step()
        on_handle, on_panel, f_step = _hook_contacts(
            sim, hook_geom, handle_ids, panel, f6)
        f_max = max(f_max, f_step)
        handle_steps += on_handle
        panel_steps += on_panel
        if not hooked_at_60 and sim.q > math.radians(60) and on_handle:
            hooked_at_60 = True
        q_trace.append(sim.q)
        if renderer is not None and i % int(1 / (30 * DT)) == 0:
            renderer.update_scene(d, cam)
            frames.append(renderer.render())
    q_trace = np.array(q_trace)
    ok = q_trace.max() > math.radians(60) and hooked_at_60
    report("4 mocap capsule r=0.035 hooks handle (arc pull)", ok,
           f"max q={math.degrees(q_trace.max()):.1f} deg, "
           f"final q={math.degrees(q_trace[-1]):.1f} deg, "
           f"hook-handle contact {handle_steps * DT:.2f} s, "
           f"hook-panel contact {panel_steps * DT:.2f} s, "
           f"max normal force on handle={f_max:.1f} N, "
           f"handle contact when q>60: {hooked_at_60}")
    return frames


def test_hook_straight(params: FridgeParams) -> None:
    """Info only: pure +x capsule translation at 0.2 m/s, no arc."""
    sim = Sim(params, hook=True)
    d = sim.d
    c0 = _hook_start(params)
    q_max = 0.0
    for i in range(int(3.0 / DT)):
        d.mocap_pos[0] = c0 + np.array([0.2 * i * DT, 0, 0])
        d.mocap_quat[0] = [1, 0, 0, 0]
        sim.step()
        q_max = max(q_max, sim.q)
    print(f"[INFO] straight +x pull (no arc, fixed hand yaw): "
          f"max q={math.degrees(q_max):.1f} deg, "
          f"final q={math.degrees(sim.q):.1f} deg")


def write_video(frames: list[np.ndarray], path) -> None:
    """Writes frames as a 30 fps mp4 plus the middle frame as png."""
    import mediapy
    mediapy.write_video(str(path), frames, fps=30)
    mediapy.write_image(str(path.with_suffix(".png")), frames[len(frames) // 2])
    print(f"wrote {path} ({len(frames)} frames) and {path.with_suffix('.png')}")


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    params = FridgeParams()
    lever = params.handle_dist
    f_theory = seal.breakaway_force(lever, seal.TAU_MAX,
                                    params.hinge_frictionloss)
    print(f"seal: tau_max={seal.TAU_MAX} N*m q0={math.degrees(seal.Q0):.1f} "
          f"deg q1={math.degrees(seal.Q1):.1f} deg; hinge damping="
          f"{params.hinge_damping} frictionloss={params.hinge_frictionloss}; "
          f"door mass={params.door_mass} kg; lever arm={lever:.3f} m")
    f_q0, f_q1 = measure_breakaway(params)
    print(f"breakaway force at handle: analytic (tau_max+frictionloss)/r = "
          f"{f_theory:.1f} N; measured (5 N/s ramp, normal to door): "
          f"q>q0 at {f_q0:.1f} N, q>q1 at {f_q1:.1f} N")
    f_break = f_q0

    test_rest(params)
    test_clearance(params)
    q_max, _ = test_pull(params, 0.5, f_break)
    report("2 pull 50% of breakaway, 4 s", q_max < seal.Q0,
           f"F={0.5 * f_break:.1f} N, max q={math.degrees(q_max):.3f} deg "
           f"(q0={math.degrees(seal.Q0):.1f})")
    q_max, t60 = test_pull(params, 1.5, f_break)
    t60_str = "never" if t60 is None else f"{t60:.2f} s"
    report("3 pull 150% of breakaway, 4 s", t60 is not None and t60 < 3.0,
           f"F={1.5 * f_break:.1f} N, max q={math.degrees(q_max):.1f} deg, "
           f"t(q>60 deg)={t60_str}")
    frames = test_hook(params, render=not args.no_render)
    test_hook_straight(params)
    if frames:
        out = ASSETS / "renders"
        out.mkdir(exist_ok=True)
        write_video(frames, out / "check_hook.mp4")

    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
