"""Benchmark one FDTD configuration per process (requires psutil on Windows).

From a checkout run e.g.
    python benchmarks/fdtd_step.py --case pml-3d --backend torch.cuda.float64
Add --checkout PATH --save ref.npz to measure an earlier checkout.
Run again with --compare ref.npz to check both fields against that result.
"""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter


def dedicated_mib(pid=None):
    """Current WDDM dedicated GPU memory for one process, across adapters."""
    if sys.platform != "win32":
        return None
    import ctypes as c

    class Value(c.Structure):
        _fields_ = [("status", c.c_ulong), ("value", c.c_int64)]

    class Entry(c.Structure):
        _fields_ = [("instance", c.c_wchar_p), ("data", Value)]

    pdh = c.WinDLL("pdh")
    q, counter = c.c_void_p(), c.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, c.byref(q)):
        return None
    try:
        metric = r"\GPU Process Memory(*)\Dedicated Usage"
        if pdh.PdhAddEnglishCounterW(q, metric, 0, c.byref(counter)) or pdh.PdhCollectQueryData(q):
            return None
        size, count = c.c_ulong(), c.c_ulong()
        pdh.PdhGetFormattedCounterArrayW(counter, 0x400, c.byref(size), c.byref(count), None)
        if not size.value:
            return None
        buf = c.create_string_buffer(size.value)
        if pdh.PdhGetFormattedCounterArrayW(counter, 0x400, c.byref(size), c.byref(count), buf):
            return None
        entries = c.cast(buf, c.POINTER(Entry))[:count.value]
        prefix = f"pid_{os.getpid() if pid is None else pid}_"
        values = [r.data.value for r in entries if r.instance.startswith(prefix) and r.data.status in (0, 1)]
        return sum(values) / 2**20 if values else None
    finally:
        pdh.PdhCloseQuery(q)


def peak_rss():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def configure_grid(fdtd, case):
    import numpy as np

    shape = (384, 256, 1) if case.endswith("2d") else (96, 80, 64)
    permittivity = 1.0
    if case == "graded-3d":
        permittivity = fdtd.backend.array(np.linspace(1.1, 3.5, math.prod(shape)).reshape(shape))
    grid = fdtd.Grid(
        shape=shape,
        permittivity=permittivity,
        grid_spacing=50e-9,
        grid_spacing_x=50e-9,
        grid_spacing_y=60e-9,
        grid_spacing_z=70e-9,
    )
    grid.animate = False
    if case.startswith("pml"):
        for axis, length in enumerate(shape):
            if length == 1:
                continue
            for boundary in (slice(None, 6), slice(-6, None)):
                index = [slice(None)] * 3
                index[axis] = boundary
                grid[tuple(index)] = fdtd.PML()

        # Overlapping dielectric regions exercise priority handling.
        for offset, priority in [(0, 1), (4, 2)]:
            region = (slice(offset, 32 + offset), slice(1, 33), slice(None))
            grid[region] = fdtd.Object(
                permittivity=2.0 + priority,
                priority_matrix=fdtd.backend.ones((32, 32, shape[-1])) * priority,
            )

    if case == "pml-source-2d":
        grid[shape[0] // 2, shape[1] // 2, 0] = fdtd.PointSource(
            period=1.55e-6 / fdtd.c, polarization="z", pulse_type="none"
        )
        return grid
    if case == "pml-line-2d":
        grid[192:193, 28:228, 0:1] = fdtd.LineSource(
            period=15, waveform="gaussian", real_EH_unit=False
        )
        return grid

    # Seed the entire domain, including PML edges and corners.
    rng = np.random.default_rng(42)
    for field in (grid.E, grid.H):
        for slab in field:
            values = rng.standard_normal(slab.shape)
            if hasattr(field, "device") and hasattr(field, "copy_"):
                import torch

                slab.copy_(torch.from_numpy(values))
            else:
                slab[...] = values
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--backend", default="numpy")
    parser.add_argument(
        "--case",
        choices=["2d", "3d", "graded-3d", "pml-2d", "pml-3d", "pml-source-2d", "pml-line-2d"],
        default="3d",
    )
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=5)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--save", type=Path)
    reference.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1:
        parser.error("steps and repeats must be positive")

    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(args.checkout.resolve()))
    started = perf_counter()
    import numpy as np
    import photfdtd.fdtd as fdtd

    if args.checkout.resolve() not in Path(fdtd.__file__).resolve().parents:
        raise RuntimeError(f"Unexpected import location: {fdtd.__file__}")
    fdtd.set_backend(args.backend)
    result = {"case": args.case, "backend": args.backend, "module": fdtd.__file__}
    result["torch_loaded"] = "torch" in sys.modules
    cuda = args.backend.startswith("torch.cuda")
    if cuda:
        import torch

        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        result.update(device=torch.cuda.get_device_name(), torch=torch.__version__)
    result["initial_peak_rss_mib"] = peak_rss() / 2**20
    grid = configure_grid(fdtd, args.case)
    result.update(shape=grid.shape, dtype=str(grid.E.dtype))
    if cuda and not (grid.E.is_cuda and grid.H.is_cuda):
        raise RuntimeError("Expected CUDA fields")

    def measure(steps):
        if cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        grid.run(total_time=steps, progress_bar=False)
        if cuda:
            torch.cuda.synchronize()
        return (perf_counter() - start) * 1000 / steps

    result["warmup_ms_per_step"] = measure(3)
    samples = [measure(args.steps) for _ in range(args.repeats)]
    result["import_setup_run_ms"] = 1000 * (perf_counter() - started)
    median = statistics.median(samples)
    result.update(
        steps_per_repeat=args.steps,
        total_steps=grid.time_steps_passed,
        ms_per_step=samples,
        median_ms_per_step=median,
        mcells_per_s=math.prod(grid.shape) / (1000 * median),
        peak_rss_mib=peak_rss() / 2**20,
    )
    if cuda:
        result.update(
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
        cuda_module = sys.modules.get("photfdtd.fdtd._cuda")
        if cuda_module is not None:
            result["cuda_kernel_cache_hits"] = cuda_module._kernels.cache_info().hits
    else:
        result["requested_cpu_engine"] = os.environ.get("PHOTFDTD_CPU", "default")
        jit = sys.modules.get("photfdtd.fdtd._cpu_jit")
        if jit is not None and jit._yee.signatures:
            import numba

            result.update(numba=numba.__version__, numba_threads=numba.get_num_threads())

    fields = {"E": grid.E, "H": grid.H}
    for name, field in fields.items():
        if hasattr(field, "detach"):
            fields[name] = field.detach().cpu().numpy()
        if not np.isfinite(fields[name]).all():
            raise FloatingPointError(f"Non-finite {name} field")
    if args.save:
        np.savez(args.save, **fields, total_steps=grid.time_steps_passed)
    if args.compare:
        with np.load(args.compare) as expected:
            if int(expected["total_steps"]) != grid.time_steps_passed:
                raise ValueError("Reference step count differs")
            for name, field in fields.items():
                baseline = expected[name]
                if field.shape != baseline.shape:
                    raise ValueError("Reference shape differs")
                difference = field - baseline
                result[name + "_max_abs"] = float(np.max(np.abs(difference)))
                result[name + "_relative_l2"] = float(
                    np.linalg.norm(difference.ravel()) / np.linalg.norm(baseline.ravel())
                )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
