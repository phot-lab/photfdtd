"""One independent FDTD run using identical Python point-source injection."""
from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from fdtd_step import dedicated_mib, peak_rss


class PointPulse:
    """Identical additive electric source for both Python solvers."""

    def __init__(self, grid):
        self.grid = grid
        self.cell = tuple(n // 2 for n in grid.shape) + (2,)

    def update_E(self):
        g = self.grid
        tau = g.time_steps_passed * g.time_step - 15e-15
        value = math.sin(-2 * math.pi * 299792458 / 1.55e-6 * tau)
        value *= math.exp(-4 * math.log(2) * (tau / 7e-15)**2)
        if getattr(g.E, "is_cuda", False):
            g.E[self.cell].add_(value)
        else:
            g.E[self.cell] += value

    def update_H(self):
        pass


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("photfdtd", "fdtd"), required=True)
    parser.add_argument("--backend", choices=("numpy", "torch.cuda.float32", "torch.cuda.float64"), required=True)
    parser.add_argument("--shape", nargs=3, type=int, default=(96, 80, 64))
    parser.add_argument("--step-nm", type=float, default=50)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--pml", type=int, default=6)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path)
    group.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.steps < 2 or args.step_nm <= 0 or not 0 < 2 * args.pml < min(args.shape):
        parser.error("Check time steps, spacing and PML widths")
    os.environ.setdefault("MPLBACKEND", "Agg")
    root = Path(__file__).resolve().parents[1]
    start = perf_counter()
    if args.engine == "photfdtd":
        sys.path.insert(0, str(root))
        from photfdtd import fdtd
        if root not in Path(fdtd.__file__).resolve().parents:
            raise RuntimeError("Import from unexpected checkout")
    else:
        import fdtd
    cuda = args.backend.startswith("torch.cuda")
    fdtd.set_backend(args.backend)
    if cuda:
        import torch
        torch.set_default_dtype(torch.float32 if args.backend.endswith("32") else torch.float64)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
    grid = fdtd.Grid(shape=tuple(args.shape), grid_spacing=args.step_nm * 1e-9)
    grid.animate = False
    for axis in range(3):
        for sl in (slice(None, args.pml), slice(-args.pml, None)):
            region = [slice(None)] * 3
            region[axis] = sl
            grid[tuple(region)] = fdtd.PML()
    expected = "float32" if args.backend.endswith("32") else "float64"
    for field in (grid.E, grid.H):
        if not str(field.dtype).endswith(expected) or getattr(field, "is_cuda", False) != cuda:
            raise ValueError(f"Unexpected field type or device: {field.dtype}")

    def run(steps):
        if cuda:
            torch.cuda.synchronize()
        t = perf_counter()
        grid.run(total_time=steps, progress_bar=False)
        if cuda:
            torch.cuda.synchronize()
        return perf_counter() - t

    # Source-free warmup leaves zero fields and PML memories.
    warmup = run(3)
    grid.time_steps_passed = 0
    grid.sources.append(PointPulse(grid))
    elapsed = run(args.steps)
    result = dict(engine=args.engine, module=fdtd.__file__, shape=grid.shape,
                  backend=args.backend, dtype=str(grid.E.dtype), dt=grid.time_step,
                  step_nm=args.step_nm, pml=args.pml, steps=grid.time_steps_passed,
                  warmup_s=warmup, run_s=elapsed, ms_step=elapsed * 1000 / args.steps,
                  mcells_s=np.prod(grid.shape) * args.steps / elapsed / 1e6,
                  setup_and_run_s=perf_counter() - start, peak_rss_mib=peak_rss() / 2**20)
    if cuda:
        result["dedicated_after_run_mib"] = dedicated_mib()
        result["allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        result["reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    if grid.time_steps_passed != args.steps:
        raise RuntimeError("Wrong step count")
    fields = {}
    for name in ("E", "H"):
        field = getattr(grid, name)
        if cuda:
            field = field.detach().cpu().numpy()
        if not np.isfinite(field).all() or not np.any(field):
            raise ValueError(f"Empty or nonfinite {name}")
        fields[name] = field
        result[name + "_max"] = float(np.max(np.abs(field)))
    if args.save:
        np.savez(args.save, **fields, steps=args.steps, pml=args.pml, dt=grid.time_step)
    if args.compare:
        with np.load(args.compare) as ref:
            if (args.steps != ref["steps"] or args.pml != ref["pml"]
                    or not math.isclose(grid.time_step, float(ref["dt"]), rel_tol=1e-12)):
                raise ValueError("Reference configuration differs")
            for name, field in fields.items():
                expected = ref[name]
                if field.shape != expected.shape:
                    raise ValueError("Reference shape differs")
                diff = np.subtract(field, expected, dtype=np.float64)
                result[name + "_relative_l2"] = float(np.linalg.norm(diff) / np.linalg.norm(expected))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
