"""find_objects: local VLM on rendered kitchen views, matched to sim ids.

The views come from fixed room cameras (not aimed at the objects). The VLM
(s2sys.perception.vlm.OllamaVLM) returns categories and 2D boxes; positions
come from projecting box bottoms onto the floor. Each ground-truth object
(fridge_0, box_0) takes the nearest VLM detection of its category within
MATCH_RADIUS_M; a missed object falls back to ground truth, labelled. The
skills themselves always act on simulation state.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import PIL.Image

MATCH_RADIUS_M = 1.5
FOVY_DEG = 60.0
VIEW_SIZE = (800, 600)
# Room cameras: (name, position, lookat), kitchen frame.
VIEWS = (
    ("cam_door_left", (0.4, -0.5, 2.2), (3.4, -3.4, 0.5)),
    ("cam_door_right", (0.4, -4.8, 2.2), (3.6, -2.2, 0.5)),
)


def _orbit(pos, lookat) -> tuple[float, float, float]:
    d = np.subtract(lookat, pos)
    dist = float(np.linalg.norm(d))
    az = math.degrees(math.atan2(d[1], d[0]))
    el = math.degrees(math.asin(d[2] / dist))
    return dist, az, el


def render_views(display, out_dir: Path) -> tuple[list[Path], list[dict]]:
    """Renders VIEWS from the display's current state to PNG files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fovy = display.model.vis.global_.fovy
    display.model.vis.global_.fovy = FOVY_DEG
    images, cameras = [], []
    try:
        for name, pos, lookat in VIEWS:
            dist, az, el = _orbit(pos, lookat)
            img = display.render_view(lookat, dist, az, el, VIEW_SIZE)
            path = out_dir / f"{name}.png"
            PIL.Image.fromarray(img).save(path)
            images.append(path)
            cameras.append({"name": name, "pos": list(pos),
                            "lookat": list(lookat), "fovy": FOVY_DEG,
                            "width": VIEW_SIZE[0], "height": VIEW_SIZE[1]})
    finally:
        display.model.vis.global_.fovy = fovy
    return images, cameras


def match(vlm_scene: dict[str, Any], truth: dict[str, Any]) -> list[dict]:
    """Ground-truth objects with their matched VLM detection (or none)."""
    pred = vlm_scene.get("fixtures", []) + vlm_scene.get("objects", [])
    out = []
    for gt in truth["objects"]:
        cands = [(math.dist(p["position"][:2], gt["position"][:2]), p)
                 for p in pred if p["category"] == gt["category"]]
        cands = [c for c in cands if c[0] <= MATCH_RADIUS_M]
        entry = dict(gt)
        if cands:
            err, p = min(cands, key=lambda c: c[0])
            entry["position"] = [round(float(v), 2) for v in p["position"]]
            entry["position_source"] = "vlm"
            entry["vlm_error_m"] = round(err, 2)
        else:
            entry["position_source"] = "ground truth (vlm missed it)"
        out.append(entry)
    return out


class VlmPerceiver:
    """Callable for LiveSkills(perceive=...)."""

    def __init__(self, skills, display, out_dir: Path, vlm=None,
                 before=None):
        self.before = before
        self.skills = skills
        self.display = display
        self.out_dir = out_dir
        self.vlm = vlm
        self.last: dict[str, Any] | None = None

    def __call__(self) -> dict[str, Any]:
        if self.vlm is None:
            from s2sys.perception.vlm import OllamaVLM

            self.vlm = OllamaVLM()
        images, cameras = render_views(self.display, self.out_dir)
        if self.before is not None:
            self.before()
        scene = self.vlm.describe(images, cameras)
        truth = self.skills.ground_truth()
        objects = match(scene, truth)
        n_vlm = sum(o["position_source"] == "vlm" for o in objects)
        self.last = {"vlm_scene": scene, "cameras": cameras,
                     "usage": getattr(self.vlm, "last_usage", None)}
        (self.out_dir / "vlm_scene.json").write_text(
            json.dumps(self.last, indent=2, default=str))
        return {
            "source": f"{scene.get('source', 'vlm')} on {len(images)} room "
                      f"views ({n_vlm}/{len(objects)} objects found by the "
                      "VLM); skills act on simulation state",
            "objects": objects,
            "vlm_detections": sorted(
                {e["category"] for e in scene.get("fixtures", [])
                 + scene.get("objects", [])}),
        }
