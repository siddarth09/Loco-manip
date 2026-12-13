"""CPU MuJoCo checks for the fridge asset + seal torque (no robot).

  MUJOCO_GL=egl python -m fridge.scripts.check_fridge [--no-render]

Physics: dt 0.005, implicitfast, pyramidal cone, 10 solver iters (mjlab tracking defaults).
Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import math
import sys

import mujoco
import numpy as np

from fridge.assets import seal
from fridge.assets.fridge import (
    ASSETS, DOOR_BODY, DOOR_JOINT, FRIDGE_BODY, HANDLE_SITE, FridgeParams, fridge_spec,
    handle_geom_names,
)

DT = 0.005
HAND_R = 0.035
HAND_HALF = 0.04
RESULTS: list[tuple[str, bool, str]] = []


def build(p: FridgeParams, hook: bool) -> mujoco.MjModel:
    spec = fridge_spec(p)
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05],
                            rgba=[0.55, 0.45, 0.35, 1])
    spec.worldbody.add_light(pos=[1.5, -1.0, 2.5], dir=[-0.5, 0.3, -1], diffuse=[0.8, 0.8, 0.8])
    if hook:
        b = spec.worldbody.add_body(name="hook", mocap=True)
        b.add_geom(name="hook_capsule", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                   fromto=[0, -HAND_HALF, 0, 0, HAND_HALF, 0], size=[HAND_R, 0, 0],
                   rgba=[0.2, 0.6, 0.9, 1], friction=[1.0, 0.005, 0.0001], condim=1)
    return spec.compile()


class Sim:
    def __init__(self, p: FridgeParams, hook: bool = False):
        self.p = p
        self.m = build(p, hook)
        self.d = mujoco.MjData(self.m)
        j = self.m.joint(DOOR_JOINT)
        self.qadr, self.dadr = j.qposadr[0], j.dofadr[0]
        self.door = self.m.body(DOOR_BODY).id
        self.site = self.m.site(HANDLE_SITE).id
        mujoco.mj_forward(self.m, self.d)

    @property
    def q(self) -> float:
        return float(self.d.qpos[self.qadr])

    @property
    def qd(self) -> float:
        return float(self.d.qvel[self.dadr])

    def step(self, pull: float = 0.0):
        d = self.d
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[self.dadr] = seal.seal_torque(self.q)
        if pull:
            n = d.xmat[self.door].reshape(3, 3)[:, 0]
            mujoco.mj_applyFT(self.m, d, pull * n, np.zeros(3), d.site_xpos[self.site],
                              self.door, d.qfrc_applied)
        mujoco.mj_step(self.m, d)


def report(name: str, ok: bool, msg: str):
    RESULTS.append((name, ok, msg))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")


def lever_arm(p: FridgeParams) -> float:
    return p.handle_dist


def measure_breakaway(p: FridgeParams, rate: float = 5.0):
    s = Sim(p)
    for _ in range(int(0.5 / DT)):
        s.step()
    f_q0 = f_q1 = None
    t = 0.0
    while t < 30.0 and f_q1 is None:
        f = rate * t
        s.step(pull=f)
        if f_q0 is None and s.q > seal.Q0:
            f_q0 = f
        if f_q1 is None and s.q > seal.Q1:
            f_q1 = f
        t += DT
    return f_q0, f_q1


def test_rest(p: FridgeParams):
    s = Sim(p)
    qs, qds = [], []
    for _ in range(int(3.0 / DT)):
        s.step()
        qs.append(s.q)
        qds.append(s.qd)
    qs, qds = np.array(qs), np.array(qds)
    ok = np.abs(qs).max() < math.radians(0.5)
    report("1 rest 3 s (gravity + seal)", ok,
           f"max|q|={math.degrees(np.abs(qs).max()):.4f} deg, final q={math.degrees(qs[-1]):.4f} deg")
    tail = np.abs(qds[int(1.0 / DT):]).max()
    ok5 = tail < 1e-3 and qs.min() > -math.radians(0.5)
    report("5 no jitter/penetration at rest", ok5,
           f"max|qvel| (t>1 s)={tail:.2e} rad/s, min q={math.degrees(qs.min()):.4f} deg "
           f"(limit penetration), ncon={s.d.ncon}")


def _geom_points(m, d, g):
    """Box: 8 vertices. Capsule: segment endpoints (radius returned separately)."""
    R = d.geom_xmat[g].reshape(3, 3)
    sz = m.geom_size[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        return d.geom_xpos[g] + (signs * sz) @ R.T, 0.0
    ax = R[:, 2] * sz[1]
    return np.stack([d.geom_xpos[g] - ax, d.geom_xpos[g] + ax]), sz[0]


def test_clearance(p: FridgeParams):
    """Exact for these axis-aligned static boxes: door geoms vs cabinet (x) and upper door (z)."""
    s = Sim(p)
    m, d = s.m, s.d
    cab, up = m.geom("cabinet").id, m.geom("upper_door").id
    cab_front = d.geom_xpos[cab][0] + m.geom_size[cab][0]
    up_bottom = d.geom_xpos[up][2] - m.geom_size[up][2]
    door_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == s.door]
    dx, dz = np.inf, np.inf
    for deg in np.linspace(0, p.hinge_range_deg[1], 111):
        d.qpos[s.qadr] = math.radians(deg)
        mujoco.mj_kinematics(m, d)
        for g in door_geoms:
            pts, r = _geom_points(m, d, g)
            dx = min(dx, (pts[:, 0] - r).min() - cab_front)
            dz = min(dz, up_bottom - (pts[:, 2] + r).max())
    report("5b door/fridge geometric clearance over 0..110 deg", dx > 0 and dz > 0,
           f"min x-gap to cabinet front={dx * 1000:.1f} mm, min z-gap to upper door={dz * 1000:.1f} mm "
           f"(pair also excluded from contact)")


def test_pull(p: FridgeParams, frac: float, f_break: float):
    s = Sim(p)
    for _ in range(int(0.5 / DT)):
        s.step()
    qmax, t60 = 0.0, None
    for i in range(int(4.0 / DT)):
        s.step(pull=frac * f_break)
        qmax = max(qmax, s.q)
        if t60 is None and s.q > math.radians(60):
            t60 = (i + 1) * DT
    return qmax, t60


def test_hook(p: FridgeParams, render: bool):
    s = Sim(p, hook=True)
    m, d = s.m, s.d
    face = p.geometry["lower_door"]["max"][0]
    c0 = np.array([face + p.handle_gap / 2, -p.handle_dist, p.grasp_z])
    hook_geom = m.geom("hook_capsule").id
    handle_ids = {m.geom(n).id for n in handle_geom_names()}
    panel = m.geom("door_panel").id

    rate = math.radians(30.0)
    phi_end = math.radians(80.0)
    T = 4.0
    frames = []
    renderer = None
    if render:
        renderer = mujoco.Renderer(m, 360, 480)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.15, -0.3, 0.55]
        cam.distance, cam.azimuth, cam.elevation = 2.3, 150.0, -20.0
    handle_steps = panel_steps = 0
    fmax = 0.0
    q_at_contact_loss = None
    hooked_at_60 = False
    q_trace = []
    f6 = np.zeros(6)
    for i in range(int(T / DT)):
        t = i * DT
        phi = min(rate * t, phi_end)
        c, sn = math.cos(phi), math.sin(phi)
        d.mocap_pos[0] = [c * c0[0] - sn * c0[1], sn * c0[0] + c * c0[1], c0[2]]
        d.mocap_quat[0] = [math.cos(phi / 2), 0, 0, math.sin(phi / 2)]
        s.step()
        on_handle = on_panel = False
        for k in range(d.ncon):
            con = d.contact[k]
            pair = {con.geom1, con.geom2}
            if hook_geom in pair:
                other = (pair - {hook_geom}).pop()
                if other in handle_ids:
                    on_handle = True
                    mujoco.mj_contactForce(m, d, k, f6)
                    fmax = max(fmax, abs(f6[0]))
                elif other == panel:
                    on_panel = True
        handle_steps += on_handle
        panel_steps += on_panel
        if not hooked_at_60 and s.q > math.radians(60) and on_handle:
            hooked_at_60 = True
        q_trace.append(s.q)
        if renderer is not None and i % int(1 / (30 * DT)) == 0:
            renderer.update_scene(d, cam)
            frames.append(renderer.render())
    q_trace = np.array(q_trace)
    ok = q_trace.max() > math.radians(60) and hooked_at_60
    report("4 mocap capsule r=0.035 hooks handle (arc pull)", ok,
           f"max q={math.degrees(q_trace.max()):.1f} deg, final q={math.degrees(q_trace[-1]):.1f} deg, "
           f"hook-handle contact {handle_steps * DT:.2f} s, hook-panel contact {panel_steps * DT:.2f} s, "
           f"max normal force on handle={fmax:.1f} N, handle contact when q>60: {hooked_at_60}")
    return frames


def test_hook_straight(p: FridgeParams):
    """Info: pure +x mocap translation at 0.2 m/s (no arc); how far before the hook slips."""
    s = Sim(p, hook=True)
    d = s.d
    face = p.geometry["lower_door"]["max"][0]
    c0 = np.array([face + p.handle_gap / 2, -p.handle_dist, p.grasp_z])
    qmax = 0.0
    for i in range(int(3.0 / DT)):
        d.mocap_pos[0] = c0 + np.array([0.2 * i * DT, 0, 0])
        d.mocap_quat[0] = [1, 0, 0, 0]
        s.step()
        qmax = max(qmax, s.q)
    print(f"[INFO] straight +x pull (no arc, fixed hand yaw): max q={math.degrees(qmax):.1f} deg, "
          f"final q={math.degrees(s.q):.1f} deg")


def write_video(frames, path):
    import mediapy
    mediapy.write_video(str(path), frames, fps=30)
    mediapy.write_image(str(path.with_suffix(".png")), frames[len(frames) // 2])
    print(f"wrote {path} ({len(frames)} frames) and {path.with_suffix('.png')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    p = FridgeParams()
    r = lever_arm(p)
    f_theory = seal.breakaway_force(r, seal.TAU_MAX, p.hinge_frictionloss)
    print(f"seal: tau_max={seal.TAU_MAX} N*m q0={math.degrees(seal.Q0):.1f} deg "
          f"q1={math.degrees(seal.Q1):.1f} deg; hinge damping={p.hinge_damping} "
          f"frictionloss={p.hinge_frictionloss}; door mass={p.door_mass} kg; lever arm={r:.3f} m")
    f_q0, f_q1 = measure_breakaway(p)
    print(f"breakaway force at handle: analytic (tau_max+frictionloss)/r = {f_theory:.1f} N; "
          f"measured (5 N/s ramp, normal to door): q>q0 at {f_q0:.1f} N, q>q1 at {f_q1:.1f} N")
    f_break = f_q0

    test_rest(p)
    test_clearance(p)
    qmax, _ = test_pull(p, 0.5, f_break)
    report("2 pull 50% of breakaway, 4 s", qmax < seal.Q0,
           f"F={0.5 * f_break:.1f} N, max q={math.degrees(qmax):.3f} deg (q0={math.degrees(seal.Q0):.1f})")
    qmax, t60 = test_pull(p, 1.5, f_break)
    report("3 pull 150% of breakaway, 4 s", t60 is not None and t60 < 3.0,
           f"F={1.5 * f_break:.1f} N, max q={math.degrees(qmax):.1f} deg, t(q>60 deg)="
           f"{'never' if t60 is None else f'{t60:.2f} s'}")
    frames = test_hook(p, render=not args.no_render)
    test_hook_straight(p)
    if frames:
        out = ASSETS / "renders"
        out.mkdir(exist_ok=True)
        write_video(frames, out / "check_hook.mp4")

    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
