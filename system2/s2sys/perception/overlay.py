"""Draws VLM detections on the camera views."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

_PALETTE = ((230, 57, 70), (29, 120, 220), (42, 157, 90), (240, 150, 20),
            (140, 80, 200), (20, 160, 170), (200, 60, 150), (110, 110, 110))
_FOCUS = {"fridge": (29, 120, 220), "box": (230, 57, 70)}


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _colour(category: str, order: list[str]) -> tuple[int, int, int]:
    if category in _FOCUS:
        return _FOCUS[category]
    rest = [c for c in order if c not in _FOCUS]
    return _PALETTE[2 + rest.index(category) % (len(_PALETTE) - 2)]


def draw_overlays(scene: dict[str, Any], cameras: list[dict[str, Any]],
                  image_dir: Path, out_dir: Path) -> dict[str, str]:
    """Writes overlay_<view>.png per camera with the scene's detections.

    Args:
        scene: VLM scene whose entries carry 'detections'.
        cameras: Camera entries with 'name' and 'image'.
        image_dir: Directory of the camera images.
        out_dir: Output directory.

    Returns:
        {view name: overlay file name}.
    """
    entries = scene.get("fixtures", []) + scene.get("objects", [])
    order = sorted({e["category"] for e in entries})
    font = _font(15)
    written = {}
    for cam in cameras:
        image = Image.open(image_dir / cam["image"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        for e in entries:
            colour = _colour(e["category"], order)
            width = 4 if e["category"] in _FOCUS else 2
            for d in e.get("detections", []):
                if d["view"] != cam["name"]:
                    continue
                x0, y0, x1, y1 = d["bbox_px"]
                draw.rectangle((x0, y0, x1, y1), outline=colour, width=width)
                text = e["id"]
                tx0, ty0, tx1, ty1 = draw.textbbox((0, 0), text, font=font)
                ty = y0 - (ty1 - ty0) - 6 if y0 > ty1 - ty0 + 6 else y0
                draw.rectangle((x0, ty, x0 + tx1 - tx0 + 8,
                                ty + ty1 - ty0 + 6), fill=colour)
                draw.text((x0 + 4, ty + 2 - ty0), text, fill="white",
                          font=font)
        name = f"overlay_{cam['name']}.png"
        image.save(out_dir / name)
        written[cam["name"]] = name
    return written
