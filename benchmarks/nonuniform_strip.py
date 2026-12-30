"""3D local refinement versus full refinement in a straight silicon strip."""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import argparse, gc, time, sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import worker, remesh, project, _vector_port


def compare(variant, backend):
    c = deepcopy(project.DEFAULT)
    c.update(name="3D strip phase", backend=backend, conformal=True)
    c["shape"][0] = 64
    c["objects"][0]["size"][0] = 64
    c["detectors"][0]["position"][0] = 48
    if variant in ("local", "xyz"):
        regions = [
            dict(axis="y", start_nm=1040, end_nm=1840, spacing_nm=20, growth=1.35),
            dict(axis="z", start_nm=560, end_nm=1040, spacing_nm=20, growth=1.35),
        ]
        if variant == "xyz":
            regions.append(dict(axis="x", start_nm=920, end_nm=2000, spacing_nm=20, growth=1.35))
        c = remesh.remesh(c, 40, mesh_regions=regions)["config"]
    elif variant == "fine":
        c = remesh.remesh(c, 20)["config"]
    cfg = project.validate(c)
    c = cfg["config"]
    cuda = "cuda" in backend
    gc.collect()
    if cuda:
        import torch

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    phase = []
    actual = _vector_port.vector_mode

    def record(*args, **kwargs):
        r = actual(*args, **kwargs)
        phase.append(r[2])
        return r

    print("begin", variant, "time", time.strftime("%H:%M:%S"), flush=True)
    tic = time.perf_counter()
    with patch.object(_vector_port, "vector_mode", record):
        grid = worker.setup(c)
    if cuda:
        torch.cuda.synchronize()
    setup = time.perf_counter() - tic
    view = getattr(grid, "_gui_mesh_config", c)
    dt = grid.time_step
    dx = c["spacing_nm"]
    k = 2 * np.pi / 1550
    om = k * 299792458e9 * dt
    neff = 2 * np.arcsin(0.5 * phase[0]) / (dx * k)
    n = c["steps"]
    gpu = grid.E.is_cuda if hasattr(grid.E, "is_cuda") else False
    xi = grid.cell_edges[0][:-1] * 1e9 if grid.nonuniform else np.arange(grid.Nx) * dx
    roi = (xi >= 920 - 1e-4) & (xi <= 1880 + 1e-4)
    _, y, z = view["detectors"][0]["position"]
    signal = grid.E.new_empty((n, grid.Nx)) if gpu else np.empty((n, grid.Nx))
    tic = time.perf_counter()
    for i in range(n):
        grid.step()
        signal[i] = grid.E[:, y, z, 1]
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - tic
    peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0
    signals = worker.host(signal)
    fits = []
    for start in (0.50, 0.65, 0.8):
        t = om * np.arange(round(start * n), n)
        # Least squares avoids requiring an integer number of drive periods.
        a, b = np.linalg.lstsq(np.c_[np.cos(t), np.sin(t)], signals[-len(t) :, roi], rcond=None)[0]
        phasor = a - 1j * b
        fit = np.polyfit(xi[roi], np.unwrap(np.angle(phasor)), 1)
        fits.append(float(-fit[0] / k))
    print(
        "end",
        time.strftime("%H:%M:%S"),
        variant,
        grid.shape,
        "cells",
        np.prod(grid.shape),
        "steps",
        n,
        "dt_fs",
        dt * 1e15,
        "setup_s",
        round(setup, 4),
        "propagation_s",
        round(elapsed, 4),
        "torch_peak_MiB",
        round(peak, 2),
        "neff_launch",
        float(neff),
        "neff_fit",
        fits,
        "spread",
        np.ptp(fits),
        "amplitude",
        abs(phasor).mean(),
        flush=True,
    )
    assert np.isfinite(fits).all() and 1.44 < fits[-1] < 3.48


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="torch.cuda.float64")
    p.add_argument("--variants", nargs="+", default=["coarse", "local", "xyz", "fine"])
    args = p.parse_args()
    for variant in args.variants:
        compare(variant, args.backend)
