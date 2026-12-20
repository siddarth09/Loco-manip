"""Peak GPU memory and throughput of the fridge task vs num_envs, one process per size.

Peak = max over nvidia-smi polls of used_memory for the training process tree (warp + torch +
CUDA context); fallback device memory.used minus the pre-launch baseline (peak_source says which).
Throughput: rsl_rl's "Computation: N steps/s" and "Iteration time" lines, mean over iterations
after the first. Optional thermal guard (off by default; this laptop's CPU idles near its
limit): --cool-gpu/--cool-cpu wait before each size, --max-gpu/--max-cpu stop a run.

    python -m fridge.scripts.bench.vram_benchmark --sizes 1024 2048 --iters 10
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[3]
PY = sys.executable
DOC = REPO / "docs" / "vram_benchmark.md"
BEGIN, END = "<!-- BEGIN GENERATED -->", "<!-- END GENERATED -->"
OOM_RE = re.compile(r"out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation", re.I)
LIMIT_MIB = 7 * 1024


def pluto_parent() -> Path:
    if "PLUTO_PARENT" in os.environ:
        return Path(os.environ["PLUTO_PARENT"])
    d = REPO
    while d != d.parent and not (d / "pluto").is_dir():
        d = d.parent
    return d


def smi(query: str, kind: str) -> list[list[str]]:
    r = subprocess.run(["nvidia-smi", f"--query-{kind}={query}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True)
    return [[c.strip() for c in ln.split(",")] for ln in r.stdout.strip().splitlines() if ln.strip()]


def temps() -> tuple[float, float]:
    """(GPU deg C, CPU package deg C)."""
    g = float(smi("temperature.gpu", "gpu")[0][0])
    out = subprocess.run(["sensors"], capture_output=True, text=True).stdout
    m = re.search(r"Package id 0:\s*\+([0-9.]+)", out)
    return g, float(m.group(1)) if m else float("nan")


def wait_cool(cool_gpu: float, cool_cpu: float) -> None:
    while True:
        g, c = temps()
        if g < cool_gpu and c < cool_cpu:
            print(f"[vram] temps ok: GPU {g:.0f} C, CPU {c:.0f} C", flush=True)
            return
        print(f"[vram] cooling: GPU {g:.0f} C, CPU {c:.0f} C", flush=True)
        time.sleep(15)


def _die_with_parent() -> None:
    """preexec_fn: SIGKILL this child if the benchmark process dies (Linux PR_SET_PDEATHSIG)."""
    import ctypes
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)


def stop_group(proc: subprocess.Popen, grace_s: float = 30.0) -> None:
    """SIGTERM the child's process group, SIGKILL it if still alive after grace_s."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def tree_pids(pid: int) -> set[int]:
    try:
        p = psutil.Process(pid)
        return {pid} | {c.pid for c in p.children(recursive=True)}
    except psutil.NoSuchProcess:
        return set()


def run_one(task: str, n: int, iters: int, out_dir: Path, poll_s: float, max_gpu: float,
            max_cpu: float) -> dict:
    run_dir = out_dir / f"n{n}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "fridge.scripts.train", task,
           "--env.scene.num-envs", str(n), "--agent.max-iterations", str(iters),
           "--agent.logger", "tensorboard", "--agent.run-name", f"vram_n{n}",
           "--log-root", str(out_dir / "rsl_rl")]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=f"{REPO}:{pluto_parent()}", MUJOCO_GL="egl")
    base_total = int(smi("memory.used", "gpu")[0][0])
    t0 = time.time()
    max_g = max_c = 0.0
    killed = ""
    with open(run_dir / "stdout.log", "w") as log:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, preexec_fn=_die_with_parent)
        peak_proc, peak_total, last_t = 0, 0, 0.0
        try:
            while proc.poll() is None:
                pids = tree_pids(proc.pid)
                for row in smi("pid,used_memory", "compute-apps"):
                    if row[0].isdigit() and int(row[0]) in pids and row[1].isdigit():
                        peak_proc = max(peak_proc, int(row[1]))
                peak_total = max(peak_total, int(smi("memory.used", "gpu")[0][0]))
                if time.time() - last_t > 2.0:
                    last_t = time.time()
                    g, c = temps()
                    max_g, max_c = max(max_g, g), max(max_c, c)
                    if (max_gpu is not None and g >= max_gpu) or (
                            max_cpu is not None and c >= max_cpu):
                        killed = f"thermal stop: GPU {g:.0f} C, CPU {c:.0f} C"
                        stop_group(proc)
                        break
                time.sleep(poll_s)
        finally:
            stop_group(proc)
    wall = time.time() - t0
    text = (run_dir / "stdout.log").read_text(errors="replace")
    it_done = [int(m) for m in re.findall(r"Learning iteration (\d+)/", text)]
    sps = [float(x) for x in re.findall(r"Computation:\s*([0-9.]+)\s*steps/s", text)]
    itt = [float(x) for x in re.findall(r"Iteration time:\s*([0-9.]+)\s*s", text)]
    peak, source = (peak_proc, "proc") if peak_proc > 0 else (max(peak_total - base_total, 0),
                                                               "device_total_minus_baseline")
    mean = lambda v: round(sum(v[1:]) / len(v[1:]), 3) if len(v) > 1 else None  # noqa: E731
    return dict(num_envs=n, returncode=proc.returncode, oom=bool(OOM_RE.search(text)), killed=killed,
                last_iteration_logged=max(it_done) if it_done else None, peak_mib=peak,
                peak_source=source, peak_gpu_total_mib=peak_total, gpu_total_before_mib=base_total,
                steps_per_s=mean(sps), s_per_iter=mean(itt), wall_s=round(wall, 1),
                max_gpu_c=max_g, max_cpu_c=max_c, cmd=" ".join(cmd), log=str(run_dir / "stdout.log"))


def passes(r: dict) -> bool:
    return r["returncode"] == 0 and not r["oom"] and not r["killed"] and 0 < r["peak_mib"] < LIMIT_MIB


def table(results: list[dict], meta: dict) -> str:
    rows = [
        f"Generated by `fridge/scripts/bench/vram_benchmark.py` on {meta['date']}. Task `{meta['task']}`, "
        f"{meta['iters']} iterations per size. GPU: {meta['gpu']}. Raw: `{meta['json']}` "
        "(deleted with the run logs; numbers below are the record).",
        "",
        "| num_envs | exit | OOM | thermal stop | last iter | peak MiB | peak source | steps/s (mean, iters 2+) | s/iter (mean, iters 2+) | wall s | max GPU C | max CPU C | < 7 GiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        rows.append(
            f"| {r['num_envs']} | {r['returncode']} | {r['oom']} | {r['killed'] or 'no'} | "
            f"{r['last_iteration_logged']} | {r['peak_mib']} | {r['peak_source']} | {r['steps_per_s']} | "
            f"{r['s_per_iter']} | {r['wall_s']} | {r['max_gpu_c']:.0f} | {r['max_cpu_c']:.0f} | "
            f"{'yes' if passes(r) else 'no'} |")
    ok = [r["num_envs"] for r in results if passes(r)]
    rows += ["", f"Highest completed num_envs under 7 GiB ({LIMIT_MIB} MiB) peak: **{max(ok) if ok else 'none'}**"]
    return "\n".join(rows)


def write_doc(md: str) -> None:
    text = DOC.read_text() if DOC.is_file() else f"# VRAM benchmark\n\n{BEGIN}\n{END}\n"
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    DOC.write_text(f"{head}{BEGIN}\n{md}\n{END}{tail}")


def main() -> None:
    """Entry point; see the module docstring."""
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Fridge-G1-Teacher")
    p.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048])
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--poll-s", type=float, default=0.2)
    p.add_argument("--max-gpu", type=float, default=None)
    p.add_argument("--max-cpu", type=float, default=None)
    p.add_argument("--cool-gpu", type=float, default=None)
    p.add_argument("--cool-cpu", type=float, default=None)
    p.add_argument("--no-doc", action="store_true")
    a = p.parse_args()

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = REPO / "logs" / "vram_bench" / stamp
    out_dir.mkdir(parents=True)
    gpu = ", ".join(smi("name,memory.total,driver_version", "gpu")[0])
    results = []
    for n in a.sizes:
        if a.cool_gpu is not None or a.cool_cpu is not None:
            wait_cool(a.cool_gpu if a.cool_gpu is not None else float("inf"),
                      a.cool_cpu if a.cool_cpu is not None else float("inf"))
        print(f"[vram] num_envs={n} ...", flush=True)
        r = run_one(a.task, n, a.iters, out_dir, a.poll_s, a.max_gpu, a.max_cpu)
        print(f"[vram] {json.dumps(r)}", flush=True)
        results.append(r)
    meta = dict(date=stamp, task=a.task, iters=a.iters, gpu=gpu,
                json=str((out_dir / "results.json").relative_to(REPO)), argv=sys.argv)
    (out_dir / "results.json").write_text(json.dumps(dict(meta=meta, results=results), indent=2))
    md = table(results, meta)
    print(md)
    if not a.no_doc:
        write_doc(md)


if __name__ == "__main__":
    main()
