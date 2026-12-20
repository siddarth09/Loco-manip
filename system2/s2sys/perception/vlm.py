"""Scene understanding: RGB views -> scene description JSON.

ClaudeVLM asks Claude (vision, structured output) for the scene; OllamaVLM
asks a local open-weights VLM served by Ollama for per-view detections and
places them in the world by floor-plane projection; MockVLM returns a
ground-truth scene.json. score_scene compares a scene with ground truth.
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable
import urllib.error
import urllib.request

import numpy as np

from s2sys.planner.claude_planner import FALLBACK_BETA, MODEL

_ENTRY = {"id": {"type": "string"}, "category": {"type": "string"},
          "position": {"type": "array", "items": {"type": "number"}}}
VLM_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "fixtures": {"type": "array", "items": {
            "type": "object",
            "properties": {**_ENTRY, "yaw": {"type": "number"},
                           "door_open": {"anyOf": [{"type": "boolean"},
                                                   {"type": "null"}]}},
            "required": ["id", "category", "position", "yaw", "door_open"],
            "additionalProperties": False}},
        "objects": {"type": "array", "items": {
            "type": "object",
            "properties": {**_ENTRY, "on": {"type": "string"}},
            "required": ["id", "category", "position", "on"],
            "additionalProperties": False}},
    },
    "required": ["fixtures", "objects"],
    "additionalProperties": False,
}

PROMPT = """\
These are rendered views of one simulated kitchen. List the fixtures \
(fridge, counter, table, sink, stove, cabinet, dishwasher, microwave, ...) \
and the movable objects you can see.
- category: a lowercase singular noun, e.g. "fridge", "counter", "box".
- id: <category>_<n>, numbered from 0 per category.
- position: [x, y, z] in the world frame in metres, estimated from the \
camera poses below; rough estimates are fine. For fixtures use the base \
centre on the floor (z = 0).
- yaw: fixture heading in radians (0 if unsure).
- door_open: for fixtures with a door, whether it is open; null otherwise.
- on: the id of the surface an object rests on, or "floor".
Only list what is visible; do not guess hidden objects.
Cameras:
"""

_MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg"}


def to_scene(vlm_output: dict[str, Any], source: str) -> dict[str, Any]:
    """Converts the structured VLM output to the scene description schema.

    Raises:
        ValueError: A position is not [x, y, z] or an id repeats.
    """
    entries = vlm_output["fixtures"] + vlm_output["objects"]
    ids = [e["id"] for e in entries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"VLM output has duplicate ids: {ids}")
    bad = [e["id"] for e in entries if len(e["position"]) != 3]
    if bad:
        raise ValueError(f"VLM positions not [x, y, z]: {bad}")
    fixtures = []
    for f in vlm_output["fixtures"]:
        state = {} if f["door_open"] is None else {"door_open": f["door_open"]}
        fixtures.append({"id": f["id"], "category": f["category"],
                         "position": f["position"], "yaw": f["yaw"],
                         "state": state})
    objects = [{"id": o["id"], "category": o["category"],
                "position": o["position"], "on": o["on"]}
               for o in vlm_output["objects"]]
    return {"source": source, "frame": "world, metres",
            "fixtures": fixtures, "objects": objects}


class ClaudeVLM:
    """Claude vision call with a strict JSON output schema."""

    def __init__(self, client: Any, model: str = MODEL, effort: str = "high"):
        self.client = client
        self.model = model
        self.effort = effort
        self.last_usage: dict[str, Any] | None = None

    def describe(self, images: list[Path],
                 cameras: list[dict[str, Any]]) -> dict[str, Any]:
        """Scene description for the given views.

        Args:
            images: Image files (png/jpg), one per camera.
            cameras: Camera entries from the scene (name, pos, lookat, fovy).

        Returns:
            Scene description dict.

        Raises:
            RuntimeError: Refusal or truncated output.
        """
        content: list[dict[str, Any]] = []
        for path in images:
            data = base64.standard_b64encode(Path(path).read_bytes())
            content.append({"type": "image", "source": {
                "type": "base64",
                "media_type": _MEDIA_TYPES[Path(path).suffix.lower()],
                "data": data.decode("ascii")}})
        content.append({"type": "text", "text": PROMPT + json.dumps(
            [{k: c[k] for k in ("name", "pos", "lookat", "fovy") if k in c}
             for c in cameras])})
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema",
                                      "schema": VLM_OUTPUT_SCHEMA}},
            messages=[{"role": "user", "content": content}],
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        self.last_usage = response.usage.model_dump(mode="json")
        if response.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"VLM stopped with {response.stop_reason}")
        texts = [b.text for b in response.content if b.type == "text"]
        if not texts:
            raise RuntimeError("VLM response has no text block")
        text = texts[0]
        return to_scene(json.loads(text), source=f"vlm:{response.model}")


class MockVLM:
    """Returns a fixed scene (normally the ground truth)."""

    def __init__(self, scene: dict[str, Any]):
        self.scene = scene
        self.last_usage = None

    def describe(self, images: list[Path],
                 cameras: list[dict[str, Any]]) -> dict[str, Any]:
        """Returns the fixed scene, ignoring the images."""
        out = json.loads(json.dumps(self.scene))
        out["source"] = f"mock-vlm({self.scene.get('source', '')})"
        return out


def _match(pred: list[dict], truth: list[dict],
           radius_m: float) -> dict[str, Any]:
    """Greedy nearest matching per category within radius_m (xy)."""
    per_cat: dict[str, dict[str, Any]] = {}
    errors = []
    id_map: dict[str, str] = {}
    for cat in sorted({e["category"] for e in pred + truth}):
        p = [e for e in pred if e["category"] == cat]
        t = [e for e in truth if e["category"] == cat]
        pairs = sorted(
            (math.dist(a["position"][:2], b["position"][:2]), i, j)
            for i, a in enumerate(p) for j, b in enumerate(t))
        used_p, used_t = set(), set()
        for d, i, j in pairs:
            if d <= radius_m and i not in used_p and j not in used_t:
                used_p.add(i)
                used_t.add(j)
                errors.append(d)
                id_map[p[i]["id"]] = t[j]["id"]
        per_cat[cat] = {"truth": len(t), "pred": len(p),
                        "matched": len(used_t)}
    n_t = sum(c["truth"] for c in per_cat.values())
    n_p = sum(c["pred"] for c in per_cat.values())
    n_m = sum(c["matched"] for c in per_cat.values())
    return {"per_category": per_cat,
            "recall": n_m / n_t if n_t else None,
            "precision": n_m / n_p if n_p else None,
            "mean_xy_error_m": sum(errors) / len(errors) if errors else None,
            "id_map": id_map}


def score_scene(pred: dict[str, Any], truth: dict[str, Any],
                radius_m: float = 1.0) -> dict[str, Any]:
    """Compares a predicted scene with ground truth.

    A prediction matches a ground-truth entry of the same category within
    radius_m in the horizontal plane (one-to-one, greedy by distance).

    Returns:
        Fixture and object recall/precision, per-category counts, mean xy
        error of matches, predicted -> ground-truth id maps, and whether
        every ground-truth fridge was found.
    """
    fixtures = _match(pred["fixtures"], truth["fixtures"], radius_m)
    fridge = fixtures["per_category"].get("fridge",
                                          {"truth": 0, "matched": 0})
    return {"radius_m": radius_m, "fixtures": fixtures,
            "objects": _match(pred["objects"], truth["objects"], radius_m),
            "fridge_found": fridge["truth"] > 0
            and fridge["matched"] == fridge["truth"]}


OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "qwen3-vl:4b"
BBOX_SCALE = 1000.0  # Qwen-VL grounding convention: coords normalised to 0..1000.
SURFACE_HEIGHT_M = 0.91  # Standard 36 in counter top; plane for objects not on the floor.
MERGE_RADIUS_M = 0.6
MAX_RANGE_M = 8.0  # Projections farther than this (near-horizon rays) are dropped.
EDGE_PX = 3

_DETECTION = {
    "category": {"type": "string"},
    "bbox_2d": {"type": "array", "items": {"type": "number"},
                "minItems": 4, "maxItems": 4},
}
VIEW_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "fixtures": {"type": "array", "items": {
            "type": "object",
            "properties": {**_DETECTION,
                           "door_open": {"type": ["boolean", "null"]}},
            "required": ["category", "bbox_2d", "door_open"]}},
        "objects": {"type": "array", "items": {
            "type": "object",
            "properties": {**_DETECTION, "on": {"type": "string"}},
            "required": ["category", "bbox_2d", "on"]}},
    },
    "required": ["fixtures", "objects"],
}

VIEW_PROMPT = """\
This is one rendered view of a simulated kitchen. List the fixtures \
(fridge, counter, sink, stove, cabinet, dishwasher, microwave, ...) and the \
movable objects (food, bottles, boxes, ...) you can see.
- category: a lowercase singular noun, e.g. "fridge", "counter", "box".
- bbox_2d: [x1, y1, x2, y2] box around the whole item in this image, \
coordinates normalised to 0..1000.
- door_open: for fixtures with a door, whether it is open; null otherwise.
- on: "floor" if the object stands on the floor, else the category of the \
surface it rests on (e.g. "counter").
A box standing on the floor is an object, not a fixture. List each item \
once. Only list what is visible; do not guess hidden objects.
Reply with JSON only: {"fixtures": [...], "objects": [...]}
"""

_SYNONYMS = {
    "refrigerator": "fridge", "freezer": "fridge",
    "cardboard box": "box", "carton": "box", "package": "box",
    "coffee maker": "coffee_machine", "coffee machine": "coffee_machine",
    "range": "stove", "cooktop": "stove", "oven range": "stove",
    "countertop": "counter", "kitchen counter": "counter",
    "cupboard": "cabinet", "kitchen cabinet": "cabinet",
}

HttpPost = Callable[[str, dict[str, Any], float], dict[str, Any]]


def _http_post(url: str, payload: dict[str, Any],
               timeout_s: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read())


def parse_json_reply(text: str) -> dict[str, Any]:
    """First JSON object in a model reply (handles fences and prose).

    Raises:
        ValueError: No decodable JSON object in the text.
    """
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, re.S)
    decoder = json.JSONDecoder()
    for chunk in [*fenced, text]:
        for start in [m.start() for m in re.finditer(r"\{", chunk)]:
            try:
                obj, _ = decoder.raw_decode(chunk[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError(f"no JSON object in VLM reply: {text[:200]!r}")


def normalize_category(label: str) -> str:
    """Lowercase singular snake_case category with common synonyms mapped."""
    c = re.sub(r"[^a-z ]", " ", label.lower())
    c = " ".join(c.split())
    if c in _SYNONYMS:
        return _SYNONYMS[c]
    if c.endswith(("xes", "shes", "ches")):
        c = c[:-2]
    elif c.endswith("s") and not c.endswith("ss"):
        c = c[:-1]
    return _SYNONYMS.get(c, c.replace(" ", "_"))


def camera_frame(camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray,
                                                  np.ndarray, np.ndarray]:
    """(position, forward, right, up) of a free camera with world-z up."""
    pos = np.asarray(camera["pos"], dtype=float)
    fwd = np.asarray(camera["lookat"], dtype=float) - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return pos, fwd, right, np.cross(right, fwd)


def pixel_ray(camera: dict[str, Any], u: float, v: float) -> np.ndarray:
    """Unit world ray through pixel (u, v); fovy is vertical, square pixels."""
    _, fwd, right, up = camera_frame(camera)
    w, h = camera["width"], camera["height"]
    t = math.tan(math.radians(camera["fovy"]) / 2.0)
    ray = (fwd + (2.0 * u / h - w / h) * t * right
           - (2.0 * v / h - 1.0) * t * up)
    return ray / np.linalg.norm(ray)


def project_point(camera: dict[str, Any], xyz: list[float]) -> tuple[float,
                                                                     float]:
    """Pixel (u, v) of a world point."""
    pos, fwd, right, up = camera_frame(camera)
    d = np.asarray(xyz, dtype=float) - pos
    t = math.tan(math.radians(camera["fovy"]) / 2.0)
    h = camera["height"]
    x, y = d @ right / (d @ fwd), d @ up / (d @ fwd)
    return (x / t + camera["width"] / h) * h / 2.0, (1.0 - y / t) * h / 2.0


def ray_plane(camera: dict[str, Any], u: float, v: float,
              z: float) -> np.ndarray | None:
    """World point where the pixel ray meets the plane at height z."""
    pos = np.asarray(camera["pos"], dtype=float)
    ray = pixel_ray(camera, u, v)
    if ray[2] >= -1e-6 or pos[2] <= z:
        return None
    dist = (z - pos[2]) / ray[2]
    return pos + dist * ray if dist <= MAX_RANGE_M else None


def locate(camera: dict[str, Any], bbox_px: list[float],
           plane_z: float) -> np.ndarray | None:
    """Support point of a detection: bbox bottom centre on the plane z."""
    x0, _, x1, y1 = bbox_px
    return ray_plane(camera, 0.5 * (x0 + x1), y1, plane_z)


def _bbox_px(bbox: list[float], camera: dict[str, Any]) -> list[float] | None:
    if len(bbox) != 4:
        return None
    x0, y0, x1, y1 = (float(v) for v in bbox)
    sx, sy = camera["width"] / BBOX_SCALE, camera["height"] / BBOX_SCALE
    box = [min(x0, x1) * sx, min(y0, y1) * sy, max(x0, x1) * sx,
           max(y0, y1) * sy]
    box = [min(max(b, 0.0), lim) for b, lim in
           zip(box, (camera["width"], camera["height"]) * 2)]
    return box if box[2] > box[0] and box[3] > box[1] else None


class OllamaVLM:
    """Local VLM over the Ollama HTTP API, one request per camera view.

    The model returns categories, 2D boxes, door state and support per view.
    Each box's bottom centre is projected onto the floor (or a standard
    counter-top plane for objects not on the floor) with the known camera
    pose; detections of one category closer than MERGE_RADIUS_M across
    views are fused into one entity. A small VLM cannot estimate metric
    world positions itself, so positions come from this geometry, not the
    model.
    """

    def __init__(self, model: str = OLLAMA_MODEL, host: str = OLLAMA_HOST,
                 timeout_s: float = 600.0, num_predict: int = 2048,
                 unload_after: bool = True, post: HttpPost = _http_post):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout_s = timeout_s
        self.num_predict = num_predict
        self.unload_after = unload_after
        self.post = post
        self.last_usage: dict[str, Any] | None = None
        self.last_raw: list[dict[str, Any]] = []

    def _ask(self, image: Path) -> tuple[str, dict[str, Any]]:
        payload = {
            "model": self.model, "stream": False, "think": False,
            "format": VIEW_OUTPUT_SCHEMA,
            "options": {"temperature": 0, "seed": 0,
                        "num_predict": self.num_predict, "num_ctx": 8192},
            "messages": [{"role": "user", "content": VIEW_PROMPT,
                          "images": [base64.standard_b64encode(
                              Path(image).read_bytes()).decode("ascii")]}],
        }
        t0 = time.time()
        reply = self.post(f"{self.host}/api/chat", payload, self.timeout_s)
        usage = {"prompt_eval_count": reply.get("prompt_eval_count"),
                 "eval_count": reply.get("eval_count"),
                 "wall_s": round(time.time() - t0, 2),
                 "done_reason": reply.get("done_reason")}
        message = reply.get("message", {})
        # Some Ollama builds route qwen3-vl structured output to 'thinking'.
        return message.get("content") or message.get("thinking") or "", usage

    def describe(self, images: list[Path],
                 cameras: list[dict[str, Any]]) -> dict[str, Any]:
        """Scene description for the given views.

        Args:
            images: Image files, one per camera.
            cameras: Camera entries (name, pos, lookat, fovy, width, height).

        Returns:
            Scene description dict; each entry also lists its detections
            (view, label, bbox_px).

        Raises:
            RuntimeError: No view produced a parsable reply.
        """
        detections, views, self.last_raw = [], [], []
        for image, camera in zip(images, cameras):
            text, usage = self._ask(image)
            raw = {"view": camera["name"], "text": text, **usage}
            try:
                parsed = parse_json_reply(text)
            except ValueError as e:
                raw["error"] = str(e)
                self.last_raw.append(raw)
                views.append(usage)
                continue
            self.last_raw.append(raw)
            views.append(usage)
            detections += self._view_detections(parsed, camera)
        if self.unload_after:
            # Frees VRAM for the skill episodes that follow.
            try:
                self.post(f"{self.host}/api/generate",
                          {"model": self.model, "keep_alive": 0},
                          self.timeout_s)
            except (urllib.error.URLError, OSError, TimeoutError):
                pass
        if not any("error" not in r for r in self.last_raw):
            raise RuntimeError("no VLM view reply could be parsed")
        self.last_usage = {"model": self.model, "views": views,
                           "wall_s": round(sum(v["wall_s"] for v in views),
                                           2)}
        fixtures, objects = fuse(detections)
        return {"source": f"vlm:ollama/{self.model}",
                "frame": "world, metres",
                "position_source": "bbox bottom centre projected on the "
                                   "floor / counter-top plane",
                "fixtures": fixtures, "objects": objects}

    @staticmethod
    def _view_detections(parsed: dict[str, Any],
                         camera: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        for kind in ("fixtures", "objects"):
            items = parsed.get(kind)
            for item in items if isinstance(items, list) else []:
                if not isinstance(item, dict) or "category" not in item:
                    continue
                bbox = _bbox_px(item.get("bbox_2d") or item.get("bbox_px")
                                or [], camera)
                if bbox is None:
                    continue
                on = str(item.get("on") or "floor").lower()
                on_floor = kind == "fixtures" or on == "floor"
                point = locate(camera, bbox,
                               0.0 if on_floor else SURFACE_HEIGHT_M)
                if point is None:
                    continue
                door = item.get("door_open")
                out.append({
                    "kind": kind, "label": str(item["category"]),
                    "category": normalize_category(str(item["category"])),
                    "view": camera["name"], "bbox_px": [round(b, 1)
                                                        for b in bbox],
                    "xy": point[:2].tolist(),
                    "z": 0.0 if kind == "fixtures" else float(point[2]),
                    "on": "floor" if on_floor else normalize_category(on),
                    "door_open": door if isinstance(door, bool) else None,
                    "bottom_clipped": bbox[3] >= camera["height"] - EDGE_PX,
                })
        return out


def fuse(detections: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    """Merges same-category detections across views into scene entries.

    A detection joins the nearest existing entity of its kind and category
    within MERGE_RADIUS_M (xy), else starts a new one. Positions average
    over detections whose bbox bottom is not clipped by the image edge,
    when there are any.
    """
    groups: list[dict[str, Any]] = []
    for d in detections:
        best, best_d = None, MERGE_RADIUS_M
        for g in groups:
            if g["kind"] != d["kind"] or g["category"] != d["category"]:
                continue
            if any(m["view"] == d["view"] for m in g["members"]):
                continue
            dist = math.dist(g["xy"], d["xy"])
            if dist <= best_d:
                best, best_d = g, dist
        if best is None:
            best = {"kind": d["kind"], "category": d["category"],
                    "members": []}
            groups.append(best)
        best["members"].append(d)
        good = [m for m in best["members"] if not m["bottom_clipped"]]
        pool = good or best["members"]
        best["xy"] = np.mean([m["xy"] for m in pool], axis=0).tolist()
        best["z"] = float(np.mean([m["z"] for m in pool]))
    counts: dict[str, int] = {}
    fixtures, objects = [], []
    for g in groups:
        n = counts.get(g["category"], 0)
        counts[g["category"]] = n + 1
        entry = {"id": f"{g['category']}_{n}", "category": g["category"],
                 "position": [round(v, 3) for v in (*g["xy"], g["z"])],
                 "detections": [{k: m[k] for k in ("view", "label",
                                                   "bbox_px")}
                                for m in g["members"]]}
        if g["kind"] == "fixtures":
            doors = [m["door_open"] for m in g["members"]
                     if m["door_open"] is not None]
            entry.update(yaw=0.0, state={} if not doors
                         else {"door_open": any(doors)})
            fixtures.append(entry)
        else:
            entry["on"] = g["members"][0]["on"]
            objects.append(entry)
    return fixtures, objects
