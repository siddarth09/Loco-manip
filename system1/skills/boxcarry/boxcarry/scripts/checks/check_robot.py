"""Assertions on the boxcarry robot cfg against g1.xml and PLUTO's cfg.

    python -m boxcarry.scripts.checks.check_robot
"""

from __future__ import annotations

import re

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
import mujoco
import numpy as np
from pluto.mjlab_g1.g1_identified import (
    get_g1_identified_robot_cfg,
    identified_action_scale,
)

from boxcarry.tasks.robot import (
    _base_for,
    arm_gain_dr_ranges,
    arm_gain_scale,
    arm_gain_table,
    boxcarry_action_scale,
    get_boxcarry_robot_cfg,
)

ARM_RE = re.compile(
    r"(left|right)_(shoulder_(pitch|roll|yaw)|elbow|"
    r"wrist_(roll|pitch|yaw))_joint")
DOF_FIELDS = ("force", "armature", "frictionloss", "damping")


def xml_joint_order() -> list[str]:
    """Non-free joint names of g1.xml in model order."""
    m = mujoco.MjModel.from_xml_path(str(G1_XML))
    return [
        m.joint(i).name for i in range(m.njnt)
        if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    ]


def actuator_params(m: mujoco.MjModel) -> dict[str, dict[str, np.ndarray]]:
    """Per-actuator gain/bias/force range and its dof's parameters."""
    out = {}
    for i in range(m.nu):
        a = m.actuator(i)
        assert m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
        dof = m.jnt_dofadr[m.actuator_trnid[i, 0]]
        out[a.name] = dict(
            joint=m.joint(m.actuator_trnid[i, 0]).name,
            gain=m.actuator_gainprm[i, :3].copy(),
            bias=m.actuator_biasprm[i, :3].copy(),
            force=m.actuator_forcerange[i].copy(),
            armature=np.array(m.dof_armature[dof]),
            frictionloss=np.array(m.dof_frictionloss[dof]),
            damping=np.array(m.dof_damping[dof]),
        )
    return out


def per_joint(scale: dict[str, float], joints: list[str]) -> dict[str, float]:
    """Resolves a regex-keyed map to one value per joint."""
    out = {}
    for j in joints:
        hits = [v for k, v in scale.items() if re.fullmatch(k, j)]
        assert len(hits) == 1, (j, hits)
        out[j] = hits[0]
    return out


def main() -> None:
    """Entry point; see the module docstring."""
    ours_ent = get_boxcarry_robot_cfg().build()
    pluto_ent = get_g1_identified_robot_cfg().build()
    ours, pluto = ours_ent.compile(), pluto_ent.compile()

    joints = list(ours_ent.joint_names)
    assert len(joints) == 29, len(joints)
    assert joints == xml_joint_order(), "entity joint order != g1.xml"
    assert ours.nu == pluto.nu == 29
    print(f"[ok] 29 joints, order == {G1_XML.name}")

    pa, pb = actuator_params(ours), actuator_params(pluto)
    assert set(pa) == set(pb) == set(joints)
    for n in pa:
        assert pa[n]["joint"] == n, (n, pa[n]["joint"])

    gains = arm_gain_scale()
    arms = sorted(j for j in joints if ARM_RE.fullmatch(j))
    assert sorted(gains) == arms and len(arms) == 14

    print(f"{'arm joint':<28}{'g':>7}{'kp_nom':>9}{'kp':>9}"
          f"{'kd_nom':>8}{'kd':>8}")
    for j in arms:
        base = _base_for(j)
        g = gains[j]
        kp, kd = base.stiffness * g, base.damping * g
        a, b = pa[j], pb[j]
        np.testing.assert_allclose(a["gain"][0], kp, rtol=1e-12)
        np.testing.assert_allclose(a["bias"][1:], [-kp, -kd], rtol=1e-12)
        # PLUTO's arms are nominal, so pluto kp/kd * g must equal ours.
        np.testing.assert_allclose(b["gain"][0] * g, a["gain"][0], rtol=1e-12)
        np.testing.assert_allclose(b["bias"][2] * g, a["bias"][2], rtol=1e-12)
        for f in DOF_FIELDS:
            np.testing.assert_array_equal(a[f], b[f], err_msg=f"{j} {f}")
        # Hardware chirp Kp/Kd == mjlab nominal (robot rounds to 2/3 d.p.).
        hw = arm_gain_table()[j]
        assert abs(hw["hw_kp"] - base.stiffness) < 5e-3, (
            j, hw["hw_kp"], base.stiffness)
        assert abs(hw["hw_kd"] - base.damping) < 5e-4, (
            j, hw["hw_kd"], base.damping)
        print(f"{j:<28}{g:>7.3f}{base.stiffness:>9.3f}{kp:>9.3f}"
              f"{base.damping:>8.4f}{kd:>8.4f}")
    print("[ok] arm kp,kd == nominal*g; "
          "armature/frictionloss/damping/effort == pluto")

    others = [j for j in joints if j not in gains]
    assert len(others) == 15
    for j in others:
        for f in ("gain", "bias", *DOF_FIELDS):
            np.testing.assert_array_equal(
                pa[j][f], pb[j][f], err_msg=f"{j} {f}")
    print("[ok] legs+waist actuator/dof params identical to pluto cfg")

    s_ours = per_joint(boxcarry_action_scale(), joints)
    s_pluto = per_joint(identified_action_scale(), joints)
    for j in joints:
        expect = s_pluto[j] / gains[j] if j in gains else s_pluto[j]
        np.testing.assert_allclose(s_ours[j], expect, rtol=1e-12, err_msg=j)
    print("[ok] action scale: legs/waist == pluto, arms == pluto/g")

    dr = arm_gain_dr_ranges()
    for j, (lo, hi) in dr.items():
        assert lo < 1.0 < hi, (j, lo, hi)
    gated = [j for j, v in arm_gain_table().items() if not v["credible"]]
    assert gated == ["left_wrist_roll_joint"], gated
    assert gains["left_wrist_roll_joint"] == 1.0
    print(f"[ok] arm gain DR: {sorted(set(dr.values()))}; gated: {gated}")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
