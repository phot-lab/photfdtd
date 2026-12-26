"""CUDA FDTD factorial benchmark. Each case uses the public Grid.run path.

Compare different checkouts, layouts and graph policies using the same
precision, arguments and reference directory. The optional manual replay
measures dispatch on a source-free grid after the recorded field comparison.
"""

import argparse
import gc
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from fdtd_step import peak_rss


def measure(torch, operation, count, repeats=5):
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = perf_counter()
        operation()
        torch.cuda.synchronize()
        samples.append(1000 * (perf_counter() - start) / count)
    return samples


def copy_bandwidth(torch):
    # 128 MiB buffers exceed the L2 cache of the test GPU.
    source = torch.ones(128 * 2**20, device="cuda", dtype=torch.uint8)
    target = torch.empty_like(source)

    def copy_batch():
        for _ in range(16):
            target.copy_(source)

    copy_batch()
    ms = median(measure(torch, copy_batch, 16))
    return 2 * source.numel() / (ms * 1e6)


def configure(fdtd, torch, shape, case):
    grid = fdtd.Grid(
        shape=shape, grid_spacing=50e-9, grid_spacing_x=50e-9,
        grid_spacing_y=60e-9, grid_spacing_z=70e-9,
    )
    grid.animate = False
    if case in ("pml", "both"):
        for axis in range(3):
            for boundary in (slice(None, 6), slice(-6, None)):
                region = [slice(None)] * 3
                region[axis] = boundary
                grid[tuple(region)] = fdtd.PML()
    if case in ("material", "both"):
        for offset, priority in ((0, 1), (4, 2)):
            region = (slice(offset, 32 + offset), slice(1, 33), slice(None))
            grid[region] = fdtd.Object(
                permittivity=2.0 + priority,
                priority_matrix=fdtd.backend.ones((32, 32, shape[-1])) * priority,
            )
    generator = torch.Generator(device="cuda").manual_seed(42)
    for field in (grid.E, grid.H):
        # Generate contiguous noise before copying into any strided view.
        field.copy_(torch.randn(field.shape, dtype=field.dtype, device="cuda", generator=generator))
    return grid


def check_fields(args, case, grid, result):
    import numpy as np

    directory = args.save or args.compare
    if not directory:
        return
    if args.save:
        directory.mkdir(parents=True, exist_ok=True)
    for name, field in (("E", grid.E), ("H", grid.H)):
        file = directory / f"{case}-{name}.npy"
        if args.save:
            dtype = field[:0].cpu().numpy().dtype
            reference = np.lib.format.open_memmap(file, mode="w+", shape=tuple(field.shape), dtype=dtype)
        else:
            reference = np.load(file, mmap_mode="r")
            if reference.shape != tuple(field.shape) or reference.dtype != field[:0].cpu().numpy().dtype:
                raise ValueError("Reference field shape or precision differs")
        error = squared = norm = 0.0
        for start in range(0, field.shape[0], 8):
            section = slice(start, start + 8)
            values = field[section].cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Non-finite {name} field")
            if args.save:
                reference[section] = values
            else:
                delta = values - reference[section]
                error = max(error, float(np.max(np.abs(delta))))
                squared += float(np.sum(delta * delta, dtype=np.float64))
                norm += float(np.sum(reference[section] ** 2, dtype=np.float64))
        del reference
        if args.compare:
            result[name + "_max_abs"] = error
            result[name + "_relative_l2"] = math.sqrt(squared / norm)


def benchmark(args, fdtd, torch, case):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    grid = configure(fdtd, torch, tuple(args.shape), case)
    grid.run(8, progress_bar=False)
    torch.cuda.synchronize()
    startup_ms = 1000 * (perf_counter() - start)

    def run():
        grid.run(args.steps, progress_bar=False)

    samples = measure(torch, run, args.steps)
    result = {
        "case": case, "shape": args.shape, "dtype": str(grid.E.dtype),
        "stride": list(grid.E.stride()), "total_steps": grid.time_steps_passed,
        "material_ids": getattr(grid, "_material_ids", None) is not None,
        "setup_warmup_ms": startup_ms, "samples_ms": samples,
        "ms": median(samples), "mcells_per_s": math.prod(args.shape) / (1000 * median(samples)),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "live_allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "process_peak_rss_mib": peak_rss() / 2**20,
    }
    check_fields(args, case, grid, result)
    if args.manual_replay:
        # No sources, monitors or output callbacks depend on the Python counter.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(10):
                grid.step()

        def replay():
            for _ in range(args.steps // 10):
                graph.replay()

        replay()
        result["replay_ms"] = median(measure(torch, replay, args.steps))
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--precision", choices=["float32", "float64"], default="float64")
    parser.add_argument("--shape", type=int, nargs=3, default=[96, 80, 64])
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--manual-replay", action="store_true")
    parser.add_argument("--case", choices=["bare", "material", "pml", "both"])
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--save", type=Path)
    output.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if min(args.shape) < 36 or args.steps <= 0 or (args.manual_replay and args.steps % 10):
        parser.error("Need at least 36 cells/axis and positive steps (multiples of 10 for replay)")
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(args.checkout.resolve()))
    import photfdtd.fdtd as fdtd
    import torch

    if args.checkout.resolve() not in Path(fdtd.__file__).resolve().parents:
        raise RuntimeError(f"Unexpected import location: {fdtd.__file__}")
    fdtd.set_backend("torch.cuda." + args.precision)
    print(json.dumps({
        "module": fdtd.__file__, "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "copy_GB_s": copy_bandwidth(torch),
        "options": {k: v for k, v in os.environ.items() if k.startswith("PHOTFDTD_CUDA")},
    }), flush=True)
    for case in ([args.case] if args.case else ["bare", "material", "pml", "both"]):
        benchmark(args, fdtd, torch, case)


if __name__ == "__main__":
    main()
