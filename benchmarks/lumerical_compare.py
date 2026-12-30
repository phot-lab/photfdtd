"""Generate a vacuum/PML FDTD case or run an independent Lumerical CLI trial.

Example on Windows, with Ansys installed and a valid solver license:
    python benchmarks/lumerical_compare.py build --root "D:/Program Files/ANSYS Inc/v261/Lumerical" --out D:/tmp/fdtd
    python benchmarks/lumerical_compare.py gpu --root "D:/Program Files/ANSYS Inc/v261/Lumerical" --out D:/tmp/fdtd
The build step requires a Python version supported by the installed lumapi.
Each invocation uses one project and one device. Existing files are preserved.
"""

import argparse
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter, sleep

from fdtd_step import dedicated_mib


def build(root, project, shape, spacing, steps):
    sys.path.insert(0, str(root / "api/python"))
    import lumapi

    with lumapi.FDTD(hide=True, serverArgs={"threads": "1"}) as session:
        session.newproject()
        session.addfdtd()
        pml = 8
        dt = 0.99 * spacing / (299792458 * math.sqrt(3))
        for key, value in [("dimension", "3D"), ("mesh type", "uniform"),
                           ("dt stability factor", 0.99), ("simulation time", (steps - 0.25) * dt),
                           ("auto shutoff min", 1e-100), ("index", 1.)]:
            session.set(key, value)
        for axis, count in zip("xyz", shape):
            session.set(axis, 0.)
            session.set(axis + " span", (count - 2 * pml) * spacing)
            session.set("d" + axis, spacing)
            session.set(axis + " min bc", "PML")
            session.set(axis + " max bc", "PML")
        session.set("pml layers", pml)
        if session.get("pml layers") != pml:
            raise ValueError("Unexpected PML layer count")
        session.adddipole()
        for key, value in [("x", 0.), ("y", 0.), ("z", 0.), ("theta", 0.), ("phi", 0.),
                           ("set time domain", 1), ("frequency", 299792458 / 1.55e-6),
                           ("pulselength", 7e-15), ("offset", 15e-15)]:
            session.set(key, value)
        session.save(project.as_posix())


def run(root, source, device, trial):
    import psutil

    project = source.with_name(f"{source.stem}_{device}_{trial}.fsp")
    logfile = project.with_name(project.stem + "_p0.log")
    if project.exists() or logfile.exists() or project.with_suffix(".stdout").exists():
        raise FileExistsError("Use a new trial number")
    project.with_suffix("").mkdir()
    shutil.copyfile(source, project)
    cmd = [str(root / "bin/fdtd-engine.exe"), "-t", "1"]
    if device == "gpu":
        cmd.append("-gpu")
    cmd.append(str(project))
    t = perf_counter()
    with project.with_suffix(".stdout").open("x") as output:
        with subprocess.Popen(cmd, cwd=project.parent, stdout=output, stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW) as child:
            proc = psutil.Process(child.pid)
            peak_rss = peak_gpu = 0
            next_sample = 0
            while child.poll() is None:
                try:
                    peak_rss = max(peak_rss, proc.memory_info().peak_wset)
                except psutil.NoSuchProcess:
                    break
                if device == "gpu" and perf_counter() >= next_sample:
                    peak_gpu = max(peak_gpu, dedicated_mib(child.pid) or 0)
                    next_sample = perf_counter() + 0.1
                sleep(0.015)
            if child.wait():
                raise RuntimeError(f"Engine failed, check {logfile}")
    wall_s = perf_counter() - t
    text = logfile.read_text(errors="replace")

    def get(pattern, kind=float):
        match = re.search(pattern, text)
        return kind(match.group(1)) if match else None

    steps = get(r"Completed (\d+) iterations", int)
    target = get(r"Starting (\d+) total iterations", int)
    sim = get(r"Completed \d+ iterations, or ([0-9.e+-]+)s")
    elapsed = get(r"time to run FDTD simulation:\s*([0-9.]+)")
    gpu = get(r"time to run GPU simulation:\s*([0-9.]+)")
    if ("Simulation completed successfully" not in text or steps != target or not steps
            or not elapsed or not sim or (device == "gpu") != bool(gpu)):
        raise RuntimeError(f"Check completion, step count and solver type in {logfile}")
    speed = get(r"total FDTD solver speed .*?:\s*([0-9.]+)")
    # Both printed time and speed are rounded in the engine log.
    inferred_nodes = speed * 1e6 * (gpu or elapsed) / steps if speed else None
    print(json.dumps(dict(device=device, steps=steps, dt=sim / steps, engine_s=wall_s,
                          peak_rss_mib=peak_rss / 2**20,
                          sampled_dedicated_mib=peak_gpu or None, inferred_nodes=inferred_nodes,
                          fdtd_s=elapsed, gpu_s=gpu, ms_step=(gpu or elapsed) * 1000 / steps,
                          solver_log=str(logfile))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "gpu", "cpu"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=("small", "medium"), default="small")
    parser.add_argument("--trial", type=int, default=1)
    args = parser.parse_args()
    root, folder = args.root.resolve(), args.out.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    source = folder / (args.case + ".fsp")
    if not str(folder).isascii():
        parser.error("This Windows GPU benchmark needs an ASCII output directory")
    if args.action == "build":
        if source.exists():
            raise FileExistsError(source)
        shape, step_nm, steps = ((100, 84, 68), 50, 1024) if args.case == "small" else ((132,) * 3, 20, 512)
        build(root, source, shape, step_nm * 1e-9, steps)
    else:
        run(root, source, args.action, args.trial)


if __name__ == "__main__":
    main()
