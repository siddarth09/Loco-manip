"""Canonical fridge frame F and fridge geometry from ParaHome.

F: origin on the floor below the door hinge axis, z up along the hinge axis, x the outward normal of
the closed lower door (pointing at the user), y = z × x. Door angle 0 = closed; positive = opening.

  python -m fridge.data.fridge_frame [--root data/parahome/raw] [--out fridge/data/fridge_geometry.json]
"""

import argparse
import json

import numpy as np
import trimesh

from fridge.data.audit_parahome import load


def unit(v):
    return v / np.linalg.norm(v)


def world_from_F(T_base, axis_l, pivot_l, door_verts_l, base_verts_l):
    """4x4 transform F -> world for one sequence, from the fridge base pose at a closed-door frame."""
    R, t = T_base[:3, :3], T_base[:3, 3]
    z = unit(R @ axis_l)
    if z[2] < 0:
        z = -z
    pivot_w = R @ pivot_l + t
    base_w = base_verts_l @ R.T + t
    door_w = door_verts_l @ R.T + t
    out = door_w.mean(0) - base_w.mean(0)
    x = unit(out - (out @ z) * z)
    y = np.cross(z, x)
    origin = pivot_w - (pivot_w[2] - base_w[:, 2].min()) / z[2] * z
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = origin
    return T


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/parahome/raw")
    ap.add_argument("--seq", default="s1")
    ap.add_argument("--out", default="fridge/data/fridge_geometry.json")
    args = ap.parse_args()

    info = load(f"{args.root}/joint_info.pkl")["refrigerator"]
    mesh = {p: np.asarray(trimesh.load(f"{args.root}/scan/refrigerator/simplified/{p}.obj", process=False).vertices)
            for p in ("base", "part1", "part2")}
    ot = load(f"{args.root}/seq/{args.seq}/object_transformations.pkl")
    js = load(f"{args.root}/seq/{args.seq}/joint_states.pkl")
    k = int(np.argmin([abs(js["refrigerator_part2"][i]) for i in range(len(ot))]))
    T_base = np.asarray(ot[k]["refrigerator_base"])
    T_wF = world_from_F(T_base, info["part2"]["axis"], info["part2"]["pivot"], mesh["part2"], mesh["base"])
    T_Fw = np.linalg.inv(T_wF)

    def to_F(part):
        T = np.asarray(ot[k][f"refrigerator_{part}"])
        w = mesh[part] @ T[:3, :3].T + T[:3, 3]
        return w @ T_Fw[:3, :3].T + T_Fw[:3, 3]

    geo = {}
    for part, name in (("base", "body"), ("part2", "lower_door"), ("part1", "upper_door")):
        v = to_F(part)
        geo[name] = {"min": v.min(0).round(4).tolist(), "max": v.max(0).round(4).tolist()}
    geo["frame"] = "F: origin on floor below hinge, z up (hinge), x outward normal of closed door, y = z x x"
    geo["source"] = f"ParaHome {args.seq} frame {k} (lower door angle {np.rad2deg(js['refrigerator_part2'][k]):.2f} deg)"
    with open(args.out, "w") as f:
        json.dump(geo, f, indent=2)
    print(json.dumps(geo, indent=2))


if __name__ == "__main__":
    main()
