"""Renders a System 2 run as a step-by-step HTML page.

    python scripts/view_run.py runs/<run_dir> [--open]

Writes <run_dir>/index.html: instruction and scene, the VLM's detections and
score when the run used a VLM, each planner turn (tool call or text), each
skill result with its episode video, and the outcome.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import webbrowser
from pathlib import Path
from typing import Any

CSS = """
body{font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:2rem auto;
     padding:0 1rem;color:#1d1d1f;background:#fafafa}
h1{font-size:1.4rem;margin-bottom:.2rem} .muted{color:#666;font-size:.9rem}
.card{background:#fff;border:1px solid #ddd;border-radius:10px;
      padding:1rem 1.2rem;margin:1rem 0}
.planner{border-left:5px solid #5b6cff} .skill{border-left:5px solid #999}
.ok{border-left-color:#2e9d5b} .fail{border-left-color:#d64545}
.tag{display:inline-block;font-size:.75rem;font-weight:600;padding:.1rem .5rem;
     border-radius:99px;background:#eee;margin-right:.4rem}
pre{white-space:pre-wrap;background:#f4f4f6;padding:.7rem;border-radius:6px;
    font-size:.85rem;margin:.5rem 0 0}
code{font-size:.95em} video{width:100%;border-radius:6px;margin-top:.6rem}
.note{font-size:.85rem;color:#555;border-top:1px solid #eee;margin-top:2rem;
      padding-top:1rem}
.vlm{border-left:5px solid #e0a020}
.banner{background:#fff8e6;border:1px solid #f0d58a;border-radius:10px;
        padding:.8rem 1.1rem;margin:1rem 0;font-size:.9rem}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:.6rem;margin-top:.6rem}
.grid figure{margin:0} .grid img{width:100%;border-radius:6px;display:block}
.grid figcaption{font-size:.8rem;color:#666;text-align:center}
table{border-collapse:collapse;width:100%;font-size:.85rem;margin-top:.6rem}
th,td{text-align:left;padding:.25rem .5rem;border-bottom:1px solid #eee}
th{color:#555;font-weight:600} td.num{font-variant-numeric:tabular-nums}
.stats{display:flex;gap:.6rem;flex-wrap:wrap;margin-top:.6rem}
.stat{flex:1;min-width:120px;background:#f4f4f6;border-radius:8px;
      padding:.5rem .7rem} .stat b{display:block;font-size:1.15rem}
.stat span{font-size:.78rem;color:#666}
.hit{color:#2e9d5b;font-weight:600} .miss{color:#d64545;font-weight:600}
"""

SPLIT_NOTE = (
    "The VLM looks at renders of the RoboCasa kitchen below and the planner "
    "acts on what it reported. The skills then execute in their own mjlab "
    "training scenes: the G1 is not in this kitchen, and the skill videos "
    "show those training scenes. Results carry between the two only "
    "symbolically (ids mapped to ground truth).")


def esc(x: Any) -> str:
    """HTML-escapes str(x)."""
    return html.escape(str(x))


def turn_html(event: dict[str, Any]) -> str:
    """One planner turn: tool calls and text blocks."""
    parts = []
    for block in event.get("content", []):
        kind = block.get("type")
        if kind == "tool_use":
            args = json.dumps(block["input"])
            parts.append(f"<p>Calls <code>{esc(block['name'])}"
                         f"({esc(args)})</code></p>")
        elif kind == "text" and block.get("text"):
            parts.append(f"<pre>{esc(block['text'])}</pre>")
    usage = event.get("usage") or {}
    tokens = (f"in {usage.get('input_tokens')} / out "
              f"{usage.get('output_tokens')} tokens"
              if usage.get("output_tokens") else "")
    return (f'<div class="card planner"><span class="tag">planner turn '
            f'{event["turn"]}</span><span class="muted">model '
            f'{esc(event.get("model"))} · stop {esc(event["stop_reason"])} '
            f'{tokens}</span>{"".join(parts)}</div>')


def skill_html(event: dict[str, Any], run_dir: Path) -> str:
    """One skill call: result, reason, video."""
    r = event["result"]
    ok = r["success"]
    status = "SUCCESS" if ok else f"FAILED ({esc(r['failure_category'])})"
    video = ""
    if r.get("video"):
        rel = Path(r["video"]).name
        if (run_dir / rel).exists():
            video = f'<video src="{esc(rel)}" controls muted></video>'
    clip = (r.get("metrics") or {}).get("clip", "")
    return (f'<div class="card skill {"ok" if ok else "fail"}">'
            f'<span class="tag">skill call {event["index"]}</span>'
            f'<b>{esc(r["skill"])}</b>({esc(json.dumps(r["params"]))}) → '
            f'<b>{status}</b> <span class="muted">{r["duration_s"]:.1f} s, '
            f'seed {event["seed"]}{", clip " + esc(clip) if clip else ""}'
            f'</span><p>{esc(r["reason"])}</p>'
            f'<details><summary>world after the call</summary>'
            f'<pre>{esc(r.get("end_state", ""))}</pre></details>{video}</div>')


def _fmt(x: Any, nd: int = 2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def _pct(x: Any) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def vlm_html(event: dict[str, Any], summary: dict[str, Any],
             run_dir: Path) -> str:
    """Detections overlaid on the views, the parsed scene and its score."""
    scene, score = event["scene"], event["score"]
    truth_path = Path(summary["scene"]["path"])
    truth = json.loads(truth_path.read_text()) if truth_path.exists() else {}
    t_pos = {e["id"]: e["position"] for e in
             truth.get("fixtures", []) + truth.get("objects", [])}
    id_map = {**score["fixtures"]["id_map"], **score["objects"]["id_map"]}
    usage = event.get("usage") or {}
    figs = "".join(
        f'<figure><a href="{esc(name)}"><img src="{esc(name)}" alt="'
        f'{esc(view)}"></a><figcaption>{esc(view)}</figcaption></figure>'
        for view, name in (event.get("overlays") or {}).items()
        if (run_dir / name).exists())
    rows = []
    for kind in ("fixtures", "objects"):
        for e in scene[kind]:
            gt = id_map.get(e["id"])
            err = (math.dist(e["position"][:2], t_pos[gt][:2])
                   if gt in t_pos else None)
            views = sorted({d["view"].removeprefix("view_")
                            for d in e.get("detections", [])})
            match = (f'<span class="hit">{esc(gt)}</span>' if gt else
                     '<span class="miss">false positive</span>')
            pos = ", ".join(f"{v:.2f}" for v in e["position"])
            rows.append(f'<tr><td><b>{esc(e["id"])}</b></td><td>'
                        f'{kind[:-1]}</td><td class="num">({pos})</td><td>'
                        f'{esc(", ".join(views))}</td><td>{match}</td>'
                        f'<td class="num">{_fmt(err)}</td></tr>')
    matched = set(id_map.values())
    missed = [e for e in truth.get("fixtures", []) + truth.get("objects", [])
              if e["id"] not in matched]
    missed_txt = ", ".join(f'{esc(e["id"])}' for e in missed) or "none"
    box = score["objects"]["per_category"].get("box", {})
    box_found = box.get("truth", 0) > 0 and box.get("matched") == box["truth"]
    box_err = next((math.dist(e["position"][:2], t_pos[id_map[e["id"]]][:2])
                    for e in scene["objects"] if e["category"] == "box"
                    and id_map.get(e["id"]) in t_pos), None)
    fridge_err = next((math.dist(e["position"][:2],
                                 t_pos[id_map[e["id"]]][:2])
                       for e in scene["fixtures"] if e["category"] == "fridge"
                       and id_map.get(e["id"]) in t_pos), None)

    def stat(label: str, value: str, ok: bool | None = None) -> str:
        cls = "" if ok is None else (' class="hit"' if ok else
                                     ' class="miss"')
        return (f'<div class="stat"><b{cls}>{value}</b><span>{label}'
                f'</span></div>')

    stats = "".join([
        stat("fridge", "found" if score["fridge_found"] else "missed",
             score["fridge_found"]),
        stat("box", "found" if box_found else "missed", box_found),
        stat("fridge xy error (m)", _fmt(fridge_err)),
        stat("box xy error (m)", _fmt(box_err)),
        stat("fixtures recall / precision",
             f'{_pct(score["fixtures"]["recall"])} / '
             f'{_pct(score["fixtures"]["precision"])}'),
        stat("objects recall / precision",
             f'{_pct(score["objects"]["recall"])} / '
             f'{_pct(score["objects"]["precision"])}'),
        stat("fixture mean xy error (m)",
             _fmt(score["fixtures"]["mean_xy_error_m"])),
        stat("object mean xy error (m)",
             _fmt(score["objects"]["mean_xy_error_m"])),
    ])
    timing = (f'{esc(usage.get("model"))} · {len(usage.get("views", []))} '
              f'views · {usage.get("wall_s")} s' if usage.get("views")
              else esc(scene.get("source")))
    return (
        f'<div class="card vlm"><span class="tag">perception</span>'
        f'<span class="muted">{esc(scene.get("source"))} · {timing}</span>'
        f'<p>What the VLM found in the RoboCasa kitchen (boxes and labels '
        f'are the model\'s detections).</p><div class="grid">{figs}</div>'
        f'</div><div class="card vlm"><span class="tag">score vs ground '
        f'truth</span><span class="muted">match = same category within '
        f'{score["radius_m"]} m (xy), one to one</span><div class="stats">'
        f'{stats}</div><p class="muted">Missed ground-truth entries: '
        f'{missed_txt}</p></div><div class="card vlm"><span class="tag">'
        f'parsed scene (what the planner received)</span><span class="muted">'
        f'positions: {esc(scene.get("position_source", "from the VLM"))}'
        f'</span><table><tr><th>id</th><th>kind</th><th>position (m)</th>'
        f'<th>seen in</th><th>ground truth</th><th>xy err (m)</th></tr>'
        f'{"".join(rows)}</table></div>')


def render(run_dir: Path) -> Path:
    """Writes run_dir/index.html from run_log.jsonl and summary.json."""
    events = [json.loads(line) for line in
              (run_dir / "run_log.jsonl").read_text().splitlines()]
    summary = json.loads((run_dir / "summary.json").read_text())
    body = []
    vlm_event = next((e for e in events if e["event"] == "vlm"), None)
    if vlm_event is not None:
        body.append(f'<div class="banner">{esc(SPLIT_NOTE)}</div>')
        body.append(vlm_html(vlm_event, summary, run_dir))
    for e in events:
        if e["event"] == "vlm_error":
            body.append(f'<div class="card fail skill"><span class="tag">'
                        f'perception failed</span>{esc(e["error"])}</div>')
        elif e["event"] == "planner_start":
            body.append(f'<div class="card"><span class="tag">planner input'
                        f'</span><span class="muted">{esc(e["model"])}, '
                        f'effort {esc(e["effort"])}, prompt '
                        f'{esc(e["prompt_version"])}</span>'
                        f'<pre>{esc(e["first_message"])}</pre></div>')
        elif e["event"] == "planner_turn":
            body.append(turn_html(e))
        elif e["event"] == "skill_call":
            body.append(skill_html(e, run_dir))
    ok = summary["task_success"]
    outcome = (f'<div class="card {"ok" if ok else "fail"} skill"><span '
               f'class="tag">outcome</span><b>task '
               f'{"succeeded" if ok else "failed"}</b> · '
               f'{esc(summary.get("task_check", ""))}<br><span class="muted">'
               f'attribution: {esc(summary.get("failure_attribution") or "-")}'
               f' · wall {summary["wall_s"]:.1f} s</span></div>')
    skills = "".join(f"<li><b>{esc(k)}</b>: {esc(v)}</li>"
                     for k, v in (summary.get("skills") or {}).items())
    start = next((e for e in events if e["event"] == "run_start"), {})
    raw = start.get("notes") or summary.get("notes") or []
    statement = (f'<div class="banner"><b>{esc(raw["statement"])}</b></div>'
                 if isinstance(raw, dict) and raw.get("statement") else "")
    raw = raw.values() if isinstance(raw, dict) else raw
    notes = "".join(f"<li>{esc(n)}</li>" for n in raw)
    page = (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>'
            f'{esc(summary["task"])} · {esc(run_dir.name)}</title><style>{CSS}'
            f'</style></head><body><h1>{esc(summary["instruction"])}</h1>'
            f'<div class="muted">task {esc(summary["task"])} · planner '
            f'{esc(summary["planner"])} · seed {summary["seed"]} · scene '
            f'{esc(summary["scene"]["source"])}</div>{statement}'
            f'{"".join(body)}{outcome}'
            f'<div class="note"><b>Skills</b><ul>{skills}</ul><b>Notes</b>'
            f'<ul>{notes}</ul></div></body></html>')
    out = run_dir / "index.html"
    out.write_text(page)
    return out


def main() -> None:
    """Writes the run's HTML viewer."""
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()
    out = render(args.run_dir.resolve())
    print(f"wrote {out}")
    if args.open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
