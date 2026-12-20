"""Per-joint arm gain scale from PLUTO's arm chirp recordings.

Reads (never writes) pluto/sysid/data/arm_chirp_{0,1}{.pt,_meta.npz} and writes
boxcarry/assets/arm_gain_scale.json.

    python -m boxcarry.scripts.derive_arm_gain [--pair-shift {0,1}]

--pair-shift selects which pairing is installed (default 0); both are always
stored.
shift 0: tau[k], q[k] vs des[k] (PLUTO's convention, apply_gain_correction.py).
shift 1: tau[k], q[k] vs des[k-1]. excite_arms.py:288-321 records state k
before publishing command k, so state k was produced under command k-1.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

_PLUTO_SPEC = importlib.util.find_spec("pluto")
_PLUTO_DIR = Path(_PLUTO_SPEC.submodule_search_locations[0])
DATA = _PLUTO_DIR / "sysid" / "data"
OUT = Path(__file__).resolve().parents[1] / "assets" / "arm_gain_scale.json"
RUNS = ("arm_chirp_0", "arm_chirp_1")

# Credibility gate copied from pluto/sysid/scripts/apply_gain_correction.py:21.
MIN_R, MIN_SLOPE, MAX_SLOPE = 0.90, 0.5, 1.2


def _r4(x) -> float:
    return round(float(x), 4)


def regress(stem: str, shift: int) -> dict[str, np.ndarray]:
    """Regresses tau_est on the PD torque per joint for one chirp run.

    Args:
        stem: Run name under DATA.
        shift: Pairing shift between state and command (0 or 1).

    Returns:
        names, origin (slope through 0), affine (slope with intercept), corr,
        kp, kd.
    """
    run = torch.load(DATA / f"{stem}.pt", weights_only=False)
    meta = np.load(DATA / f"{stem}_meta.npz", allow_pickle=True)
    q, dq, des, des_v = (
        np.asarray(run[k], dtype=np.float64)
        for k in ("dof_pos", "dof_vel", "des_dof_pos", "des_dof_vel")
    )
    kp = np.asarray(run["kp"], np.float64)
    kd = np.asarray(run["kd"], np.float64)
    tau = np.asarray(meta["tau_est"], np.float64)
    assert np.allclose(kp, meta["kp"]) and np.allclose(kd, meta["kd"])
    # Zero desired velocity makes the Kd term -kd*dq, as in
    # apply_gain_correction.py.
    assert np.all(des_v == 0.0)
    if shift:
        des, q, dq, tau = des[:-shift], q[shift:], dq[shift:], tau[shift:]
    pd = kp[None] * (des - q) - kd[None] * dq
    joints = range(pd.shape[1])
    origin = np.array(
        [pd[:, i] @ tau[:, i] / (pd[:, i] @ pd[:, i]) for i in joints])
    affine = np.array([np.polyfit(pd[:, i], tau[:, i], 1)[0] for i in joints])
    corr = np.array([np.corrcoef(pd[:, i], tau[:, i])[0, 1] for i in joints])
    names = [f"{s}_joint" for s in meta["joint_names"]]
    return dict(names=names, origin=origin, affine=affine, corr=corr,
                kp=kp, kd=kd)


def summarise(shift: int) -> dict:
    """Mean regression of both runs at one pair shift, with the gate applied."""
    runs = [regress(s, shift) for s in RUNS]
    names = runs[0]["names"]
    assert all(r["names"] == names for r in runs[1:])
    for r in runs[1:]:
        assert np.array_equal(r["kp"], runs[0]["kp"])
        assert np.array_equal(r["kd"], runs[0]["kd"])
    origin = np.mean([r["origin"] for r in runs], axis=0)
    affine = np.mean([r["affine"] for r in runs], axis=0)
    corr = np.mean([r["corr"] for r in runs], axis=0)
    credible = (corr >= MIN_R) & (origin >= MIN_SLOPE) & (origin <= MAX_SLOPE)
    return dict(runs=runs, names=names, origin=origin, affine=affine,
                corr=corr, credible=credible,
                installed=np.where(credible, origin, 1.0))


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair-shift", type=int, choices=(0, 1), default=0)
    args = ap.parse_args()
    by_shift = {shift: summarise(shift) for shift in (0, 1)}
    sel = by_shift[args.pair_shift]
    names, runs = sel["names"], sel["runs"]
    assert by_shift[0]["names"] == by_shift[1]["names"]

    joints = {}
    for i, name in enumerate(names):
        entry = dict(installed=_r4(sel["installed"][i]),
                     credible=bool(sel["credible"][i]))
        for shift, summary in by_shift.items():
            per_run = {f"slope_origin_{s}": _r4(r["origin"][i])
                       for s, r in zip(RUNS, summary["runs"])}
            entry[f"shift{shift}"] = dict(
                slope_origin_mean=_r4(summary["origin"][i]),
                slope_affine_mean=_r4(summary["affine"][i]),
                corr_mean=_r4(summary["corr"][i]),
                **per_run,
                gated_value=_r4(summary["installed"][i]),
            )
        entry.update(hw_kp=float(runs[0]["kp"][i]),
                     hw_kd=float(runs[0]["kd"][i]))
        joints[name] = entry
    out = dict(
        source=[str(DATA / f"{s}{ext}")
                for s in RUNS for ext in (".pt", "_meta.npz")],
        installed_pair_shift=args.pair_shift,
        method=(
            "tau_est regressed on kp*(q_des-q)-kd*dq per joint, least squares "
            "through the origin, mean of the two runs. Gate: corr>=0.90 and "
            "0.5<=slope<=1.2, else 1.0 "
            "(pluto/sysid/scripts/apply_gain_correction.py:21). shiftN pairs "
            "state k with command k-N; installed uses installed_pair_shift."
        ),
        joints=joints,
    )
    OUT.write_text(json.dumps(out, indent=2) + "\n")

    s0, s1 = by_shift[0], by_shift[1]
    print(f"installed pair shift: {args.pair_shift}")
    print(f"{'joint':<28}{'run0':>7}{'run1':>7}{'mean':>7}{'affine':>7}"
          f"{'r':>7}{'inst':>7}{'s1mean':>8}{'s1 r':>7}{'s1-s0':>7}")
    for i, name in enumerate(names):
        print(
            f"{name:<28}{runs[0]['origin'][i]:>7.3f}"
            f"{runs[1]['origin'][i]:>7.3f}"
            f"{sel['origin'][i]:>7.3f}{sel['affine'][i]:>7.3f}"
            f"{sel['corr'][i]:>7.3f}{sel['installed'][i]:>7.3f}"
            f"{s1['origin'][i]:>8.3f}{s1['corr'][i]:>7.3f}"
            f"{s1['origin'][i] - s0['origin'][i]:>+7.3f}"
            + ("" if sel["credible"][i] else "  gated -> 1.0")
        )
    credible = sel["credible"]
    run_spread = np.abs(runs[0]["origin"] - runs[1]["origin"])[credible]
    est_spread = np.abs(sel["origin"] - sel["affine"])[credible]
    both = s0["credible"] & s1["credible"]
    shift_spread = np.abs(s1["origin"] - s0["origin"])[both]
    corr_up = int((s1["corr"] > s0["corr"]).sum())
    installed = sel["installed"][credible]
    print(f"\ncredible joints: {int(credible.sum())}/{len(credible)}")
    print(f"installed range over credible: {installed.min():.3f} .. "
          f"{installed.max():.3f}")
    print(f"max |run0-run1| over credible: {run_spread.max():.4f}  "
          f"median {np.median(run_spread):.4f}")
    print(f"max |origin-affine| over credible: {est_spread.max():.4f}")
    print("max |shift1-shift0| over joints credible in both: "
          f"{shift_spread.max():.4f}")
    print(f"joints with higher corr at shift 1: {corr_up}/{len(names)}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
