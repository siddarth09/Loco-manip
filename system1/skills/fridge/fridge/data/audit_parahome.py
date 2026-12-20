"""Audit ParaHome 'Open refrigerator' segments.

Per segment: which door part moves, its angle range, which hand is on the handle when the door
starts moving, hand-handle distance, pelvis travel. Writes a CSV and prints a summary.

  python -m fridge.data.audit_parahome [--root data/parahome/raw] [--out docs/parahome_audit.csv]
"""

import argparse
import csv
import glob
import json
import os
import pickle

import numpy as np
import trimesh

FPS = 30
L_HAND, R_HAND = 14, 10
L_FINGERS, R_FINGERS = slice(23, 48), slice(48, 73)
PELVIS = 0


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def part_vertices(mesh_path):
    return np.asarray(trimesh.load(mesh_path, process=False).vertices)


def radial_dist(p, axis, pivot):
    a = axis / np.linalg.norm(axis)
    d = p - pivot
    return float(np.linalg.norm(d - (d @ a) * a))


def transform(T, p):
    T = np.asarray(T)
    return T[:3, :3] @ p + T[:3, 3]


def audit_segment(seq_dir, a, b, verts, info):
    js = load(f"{seq_dir}/joint_states.pkl")
    ot = load(f"{seq_dir}/object_transformations.pkl")
    J = load(f"{seq_dir}/joint_positions.pkl")
    b = min(b, len(J) - 1)

    ang = {p: np.array([js[f"refrigerator_{p}"][i] for i in range(a, b + 1)], float) for p in verts}
    part = max(ang, key=lambda p: np.ptp(ang[p]))
    q = ang[part]
    moving = np.flatnonzero(np.abs(q - q[0]) > np.deg2rad(2.0))
    start = a + (int(moving[0]) if len(moving) else 0)

    T = np.asarray(ot[start][f"refrigerator_{part}"])
    vw = verts[part] @ T[:3, :3].T + T[:3, 3]

    def nearest(fingers):
        d = np.linalg.norm(J[start, fingers][:, None, :] - vw[None], axis=2)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        return d[i, j], j

    dl, jl = nearest(L_FINGERS)
    dr, jr = nearest(R_FINGERS)
    j = jr if dr < dl else jl
    grasp_local = verts[part][j]
    hpos = vw[j]
    pel = J[a : b + 1, PELVIS, :2]

    return dict(
        part=part,
        frames=b - a + 1,
        dur_s=round((b - a + 1) / FPS, 2),
        q0_deg=round(float(np.rad2deg(q[0])), 1),
        q1_deg=round(float(np.rad2deg(q[-1])), 1),
        range_deg=round(float(np.rad2deg(np.ptp(q))), 1),
        hand="right" if dr < dl else "left",
        hand_dist_m=round(float(min(dl, dr)), 3),
        other_hand_dist_m=round(float(max(dl, dr)), 3),
        pelvis_travel_m=round(float(np.linalg.norm(pel.max(0) - pel.min(0))), 3),
        grasp_z_m=round(float(hpos[2]), 3),
        grasp_radius_m=round(radial_dist(grasp_local, info[part]["axis"], info[part]["pivot"]), 3),
        door_start_frame=start,
    )


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/parahome/raw")
    ap.add_argument("--out", default="docs/parahome_audit.csv")
    args = ap.parse_args()

    info = load(f"{args.root}/joint_info.pkl")["refrigerator"]
    verts = {p: part_vertices(f"{args.root}/scan/refrigerator/simplified/{p}.obj") for p in ("part1", "part2")}

    rows = []
    for ann in sorted(glob.glob(f"{args.root}/seq/*/text_annotation.json")):
        seq_dir = os.path.dirname(ann)
        for span, text in json.load(open(ann)).items():
            if text != "Open refrigerator":
                continue
            a, b = map(int, span.split())
            r = audit_segment(seq_dir, a, b, verts, info)
            rows.append(dict(seq=os.path.basename(seq_dir), start=a, end=b, **r))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def col(k):
        return np.array([r[k] for r in rows], float)

    print(f"segments: {len(rows)}  -> {args.out}")
    for p in ("part1", "part2"):
        print(f"  {p}: {sum(r['part'] == p for r in rows)}")
    for h in ("right", "left"):
        print(f"  hand {h}: {sum(r['hand'] == h for r in rows)}")
    for k in ("dur_s", "range_deg", "hand_dist_m", "pelvis_travel_m", "grasp_z_m", "grasp_radius_m"):
        c = col(k)
        print(f"  {k}: median {np.median(c):.3f}  p10 {np.percentile(c, 10):.3f}  p90 {np.percentile(c, 90):.3f}")
    good = [r for r in rows if r["range_deg"] >= 60 and r["hand_dist_m"] <= 0.05 and r["pelvis_travel_m"] <= 0.3]
    print(f"  usable (range>=60deg, hand<=5cm of handle at door start, pelvis travel<=0.3m): {len(good)}")


if __name__ == "__main__":
    main()
