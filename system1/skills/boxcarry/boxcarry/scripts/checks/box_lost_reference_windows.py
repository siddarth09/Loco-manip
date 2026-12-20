"""Reference-only box_lost windows with the box left at its start pose.

For each threshold, counts train clips where box_lost would never fire and the
frames from reference lift (+0.10 m) to box_lost firing.

    python -m boxcarry.scripts.checks.box_lost_reference_windows
"""

from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
BOX_HALF_Z = 0.170
CLEARANCE_MARGIN = 0.02
MIN_REMAINING_FRAMES = 50
REST_TOL = 0.02
LIFT = 0.10


def main() -> None:
    """Entry point; see the module docstring."""
    split = yaml.safe_load((REPO / "boxcarry/data/split.yaml").read_text())
    motions = REPO / split["motions_dir"]
    for thr in (0.5, 0.75):
        never_all = never_win = n_win = 0
        lift_to_fire = []
        for name in split["train"]:
            clip = np.load(motions / f"{name}.npz")
            box_pos = clip["object_pos_w"]
            clearance = clip["box_clearance"]
            hit = np.nonzero(clearance <= CLEARANCE_MARGIN)[0]
            first_contact = int(hit[0]) if len(hit) else len(clearance)
            first_contact = min(
                first_contact, len(clearance) - MIN_REMAINING_FRAMES)
            window = np.nonzero(
                box_pos[:max(first_contact, 0), 2] < BOX_HALF_Z + REST_TOL)[0]
            t0 = int(window[0]) if len(window) else 0
            dist = np.linalg.norm(box_pos - box_pos[t0], axis=1)
            fires = (dist > thr).any()
            never_all += not fires
            if len(window):
                n_win += 1
                never_win += not fires
                lift = np.nonzero(box_pos[:, 2] > BOX_HALF_Z + LIFT)[0]
                if fires and len(lift):
                    first_fire = int(np.nonzero(dist > thr)[0][0])
                    lift_to_fire.append(first_fire - int(lift[0]))
        print(
            f"box_lost {thr} m, box left at start pose: never fires in "
            f"{never_all}/112 train dirs (start = frame 0 if no window); "
            f"{never_win}/{n_win} sampled dirs; lift->fire frames "
            f"min/median/max {min(lift_to_fire)}/{np.median(lift_to_fire)}/"
            f"{max(lift_to_fire)} (n={len(lift_to_fire)})")


if __name__ == "__main__":
    main()
