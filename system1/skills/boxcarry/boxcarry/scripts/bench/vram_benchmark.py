"""Peak GPU memory of a training task vs num_envs, one process per size.

Peak = max over nvidia-smi polls of used_memory for the training process tree
(warp + torch + CUDA context). If that is never readable (0 / [N/A]), the
fallback is device memory.used minus the pre-launch baseline; peak_source says
which. A size with peak 0 never passes. torch.cuda.max_memory_* is recorded
alongside; it excludes warp allocations.

    python -m boxcarry.scripts.bench.vram_benchmark [--sizes 256 512 1024 2048]
        [--iters 20]
    python -m boxcarry.scripts.bench.vram_benchmark --task Boxcarry-G1-Teacher
        --sizes 1024 2048 4096 --iters 50 --section M3
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import psutil

REPO = Path(__file__).resolve().parents[3]
if "PLUTO_PARENT" in os.environ:
    SRC = Path(os.environ["PLUTO_PARENT"])
elif (REPO / "external" / "pluto").is_dir():
    SRC = REPO / "external"
else:
    SRC = REPO.parent
PY = sys.executable
DOC = REPO / "docs" / "vram_benchmark.md"
OOM_RE = re.compile(
    r"out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation", re.I)
LIMIT_MIB = 7 * 1024
TABLE_HEADER = (
    "| num_envs | exit | OOM | last iter logged | peak MiB (decision) "
    "| peak source | peak proc (nvidia-smi) MiB | peak GPU total MiB "
    "| torch max alloc MiB | torch max reserved MiB | wall s | < 7 GiB |"
)


def markers(section: str) -> tuple[str, str]:
    """BEGIN/END markers of the generated block in the doc."""
    suffix = f" {section}" if section else ""
    return (f"<!-- BEGIN GENERATED{suffix} -->",
            f"<!-- END GENERATED{suffix} -->")


def smi(query: str, kind: str) -> list[list[str]]:
    """Runs an nvidia-smi CSV query and returns its rows."""
    result = subprocess.run(
        ["nvidia-smi", f"--query-{kind}={query}",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    lines = result.stdout.strip().splitlines()
    return [[c.strip() for c in ln.split(",")] for ln in lines if ln.strip()]


def tree_pids(pid: int) -> set[int]:
    """pid and all its descendants (empty if it has exited)."""
    try:
        proc = psutil.Process(pid)
        return {pid} | {c.pid for c in proc.children(recursive=True)}
    except psutil.NoSuchProcess:
        return set()


def run_one(
    task: str, n: int, iters: int, out_dir: Path, poll_s: float
) -> dict:
    """Trains task with n envs for iters iterations and records peak memory."""
    run_dir = out_dir / f"n{n}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch_json = run_dir / "torch_peak.json"
    cmd = [
        PY, "-m", "boxcarry.scripts.bench._bench_train", task,
        "--env.scene.num-envs", str(n),
        "--agent.max-iterations", str(iters),
        "--agent.logger", "tensorboard",
        "--agent.run-name", f"vram_n{n}",
        "--log-root", str(out_dir / "rsl_rl"),
    ]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=f"{REPO}:{SRC}", MUJOCO_GL="egl",
               BOXCARRY_TORCH_PEAK_OUT=str(torch_json))
    base_total = int(smi("memory.used", "gpu")[0][0])
    t0 = time.time()
    with open(run_dir / "stdout.log", "w") as log:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log,
                                stderr=subprocess.STDOUT)
        peak_proc, peak_total = 0, 0
        while proc.poll() is None:
            pids = tree_pids(proc.pid)
            for row in smi("pid,used_memory", "compute-apps"):
                if (row[0].isdigit() and int(row[0]) in pids
                        and row[1].isdigit()):
                    peak_proc = max(peak_proc, int(row[1]))
            peak_total = max(peak_total, int(smi("memory.used", "gpu")[0][0]))
            time.sleep(poll_s)
    wall = time.time() - t0
    text = (run_dir / "stdout.log").read_text(errors="replace")
    it_done = [int(m) for m in re.findall(r"Learning iteration (\d+)/", text)]
    if peak_proc > 0:
        peak, source = peak_proc, "proc"
    else:
        peak = max(peak_total - base_total, 0)
        source = "device_total_minus_baseline"
    res = dict(
        num_envs=n,
        returncode=proc.returncode,
        oom=bool(OOM_RE.search(text)),
        last_iteration_logged=max(it_done) if it_done else None,
        peak_mib=peak,
        peak_source=source,
        peak_proc_mib=peak_proc,
        peak_gpu_total_mib=peak_total,
        gpu_total_before_mib=base_total,
        wall_s=round(wall, 1),
        cmd=" ".join(cmd),
        log=str(run_dir / "stdout.log"),
    )
    if torch_json.is_file():
        res.update(json.loads(torch_json.read_text()))
    return res


def passes(r: dict) -> bool:
    """Completed without OOM and with a measured peak under LIMIT_MIB."""
    return (r["returncode"] == 0 and not r["oom"]
            and 0 < r["peak_mib"] < LIMIT_MIB)


def table(results: list[dict], meta: dict) -> str:
    """Markdown results table for the doc."""
    rows = [
        f"Generated by `boxcarry/scripts/bench/vram_benchmark.py` on "
        f"{meta['date']}. Task `{meta['task']}`, {meta['iters']} iterations "
        f"per size, nvidia-smi poll {meta['poll_s']} s. GPU: {meta['gpu']}. "
        f"Raw: `{meta['json']}`.",
        "",
        TABLE_HEADER,
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        alloc = (f"{r['max_allocated_mib']:.0f}"
                 if "max_allocated_mib" in r else "n/a")
        reserved = (f"{r['max_reserved_mib']:.0f}"
                    if "max_reserved_mib" in r else "n/a")
        rows.append(
            f"| {r['num_envs']} | {r['returncode']} | {r['oom']} "
            f"| {r['last_iteration_logged']} | {r['peak_mib']} "
            f"| {r['peak_source']} | {r['peak_proc_mib']} "
            f"| {r['peak_gpu_total_mib']} | {alloc} | {reserved} "
            f"| {r['wall_s']} | {'yes' if passes(r) else 'no'} |"
        )
    passing = [r["num_envs"] for r in results if passes(r)]
    rows += ["", f"Highest num_envs under 7 GiB ({LIMIT_MIB} MiB) peak and "
             f"completed: **{max(passing) if passing else 'none'}**"]
    return "\n".join(rows)


def write_doc(md: str, section: str) -> None:
    """Replaces the generated block of DOC (created if missing) with md."""
    begin, end = markers(section)
    if DOC.is_file():
        text = DOC.read_text()
    else:
        text = f"# VRAM benchmark\n\n{begin}\n{end}\n"
    assert begin in text and end in text, f"markers missing in {DOC}"
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    DOC.write_text(f"{head}{begin}\n{md}\n{end}{tail}")


def main() -> None:
    """Entry point; see the module docstring."""
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Pluto-Mimic-Dance17-G1-DR")
    p.add_argument("--sizes", type=int, nargs="+",
                   default=[256, 512, 1024, 2048])
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--poll-s", type=float, default=0.1)
    p.add_argument("--no-doc", action="store_true")
    p.add_argument("--section", default="", help="doc marker suffix, e.g. M3")
    args = p.parse_args()

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = REPO / "logs" / "vram_bench" / stamp
    out_dir.mkdir(parents=True)
    gpu = ", ".join(smi("name,memory.total,driver_version", "gpu")[0])
    results = []
    for n in args.sizes:
        print(f"[vram] num_envs={n} ...", flush=True)
        r = run_one(args.task, n, args.iters, out_dir, args.poll_s)
        print(f"[vram] {json.dumps(r)}", flush=True)
        results.append(r)
    results_json = out_dir / "results.json"
    meta = dict(date=stamp, task=args.task, iters=args.iters,
                poll_s=args.poll_s, gpu=gpu,
                json=str(results_json.relative_to(REPO)), argv=sys.argv)
    results_json.write_text(
        json.dumps(dict(meta=meta, results=results), indent=2))
    md = table(results, meta)
    print(md)
    if not args.no_doc:
        write_doc(md, args.section)
    zero = [r["num_envs"] for r in results if r["peak_mib"] <= 0]
    assert not zero, f"no GPU memory measured for num_envs {zero}"


if __name__ == "__main__":
    main()
