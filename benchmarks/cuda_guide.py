"""Benchmark a silicon strip waveguide with a CW source and six PML faces.

Run one configuration per process. The optional reference file holds streaming
digests of every field value so comparing large grids needs little host RAM.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from fdtd_step import dedicated_mib, peak_rss


def build(fdtd, n, geometry):
    spacing = 20e-9
    background = 1.444**2 if geometry == "guide" else 1.0
    grid = fdtd.Grid((n, n, n), grid_spacing=spacing, permittivity=background)
    for axis in range(3):
        for end in (slice(None, 8), slice(-8, None)):
            region = [slice(None)] * 3
            region[axis] = end
            grid[tuple(region)] = fdtd.PML()
    if geometry == "blocks":
        import torch

        a, b, c, d = (n * i // 5 for i in range(1, 5))
        grid[a:c, n // 4:3*n // 4, a:c] = fdtd.Object(permittivity=3.0, priority_matrix=1)
        grid[b:d, a:c, b:d] = fdtd.Object(permittivity=4.0, priority_matrix=2)
        generator = torch.Generator(device="cuda").manual_seed(42)
        for field in (grid.E, grid.H):
            count = max(1, (4 * 2**20) // (field[0].numel() * field.element_size()))
            for start in range(0, n, count):
                slab = field[start:start + count]
                slab.copy_(torch.randn(
                    slab.shape, device=field.device, dtype=field.dtype, generator=generator
                ))
        return grid

    c = n // 2
    grid[:, c - 12:c + 13, c - 5:c + 6] = fdtd.Object(permittivity=3.476**2)
    grid[12, c, c] = fdtd.PointSource(
        period=1.55e-6 / fdtd.c, polarization="z", pulse_type="none", real_EH_unit=False
    )
    return grid


def fingerprint(field):
    """Canonical XYZ-component order for both AoS and SoA layouts."""
    import numpy as np

    digest = hashlib.sha256()
    norm2 = maximum = 0.0
    count = max(1, (4 * 2**20) // (field[0].numel() * field.element_size()))
    for start in range(0, field.shape[0], count):
        block = field[start:start + count].contiguous().cpu().numpy()
        if not np.isfinite(block).all():
            raise FloatingPointError("Non-finite field")
        digest.update(memoryview(block).cast("B"))
        maximum = max(maximum, float(np.abs(block).max()))
        norm2 += float(np.sum(np.square(block, dtype=np.float64)))
    if not maximum:
        raise ValueError("Zero field")
    return dict(sha256=digest.hexdigest(), max_abs=maximum, norm2=norm2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--geometry", choices=["guide", "blocks"], default="guide")
    parser.add_argument("--precision", choices=["float32", "float64"], default="float32")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pause-log", type=Path, help="Optional guard log with ' pause ' events")
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--save", type=Path)
    refs.add_argument("--compare", type=Path)
    args = parser.parse_args()
    n = args.size
    if n < 48 or min(args.steps, args.repeats) < 1:
        parser.error("Require at least 48 cells per axis and positive steps and repeats")
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(args.checkout.resolve()))
    import torch
    import photfdtd.fdtd as fdtd
    from photfdtd.fdtd import _cuda

    if args.checkout.resolve() not in Path(fdtd.__file__).resolve().parents:
        raise RuntimeError("Unexpected import location")
    fdtd.set_backend("torch.cuda." + args.precision)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    width = 4 if args.precision == "float32" else 8
    estimate = n**3 * (7 * width + 2) + 6 * n**2 * 8 * 4 * width
    free = torch.cuda.mem_get_info()[0]
    if free < estimate + 1024 * 2**20:
        raise MemoryError("Estimated grid size leaves less than 1 GiB of device headroom")

    def pauses():
        return args.pause_log.read_text().count(" pause ") if args.pause_log else 0

    def run(steps):
        torch.cuda.synchronize()
        start = perf_counter()
        grid.run(steps, progress_bar=False)
        torch.cuda.synchronize()
        return 1000 * (perf_counter() - start) / steps

    # Rebuild if paused so reference and candidate always have equal step counts.
    import gc

    while True:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        event = pauses()
        grid = build(fdtd, n, args.geometry)
        if not (grid.E.is_cuda and grid.H.is_cuda and grid.E.dtype == getattr(torch, args.precision)):
            raise RuntimeError("Wrong device or precision")
        run(8)
        startup_ms = 1000 * (perf_counter() - start)
        samples = [run(args.steps) for _ in range(args.repeats)]
        if event == pauses():
            break
        print("discard paused run", flush=True)
        del grid

    ms = median(samples)
    cache = _cuda._graphs.get(grid, {})
    signature, graph = cache.get(None, (None, None))
    if graph is not None:
        # Recent kernels also capture conformal coupling parameters between
        # the slab plan and the final fused flag. Handle older checkouts.
        slab_plan = signature[-2] or signature[-3]
    l2_bytes = getattr(torch.cuda.get_device_properties(grid.E.device), "L2_cache_size", None)
    if hasattr(_cuda, "_l2_bytes"):
        l2_bytes = _cuda._l2_bytes(grid.E.device)
    result = dict(
        module=fdtd.__file__, device=torch.cuda.get_device_name(), torch=torch.__version__,
        l2_bytes=l2_bytes, slab_plan=list(slab_plan) if graph is not None else None,
        size=n, geometry=args.geometry, dtype=args.precision, shape=list(grid.shape), stride=list(grid.E.stride()),
        options={k: v for k, v in os.environ.items() if k.startswith("PHOTFDTD_CUDA")},
        steps=grid.time_steps_passed, setup_warmup_ms=startup_ms,
        samples_ms=samples, median_ms=ms, mcells_per_s=n**3 / ms / 1000,
        peak_rss_mib=peak_rss() / 2**20,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        live_mib=torch.cuda.memory_allocated() / 2**20,
        wddm_dedicated_mib=dedicated_mib(),
        material_ids=grid._material_ids is not None,
        graphs=[cache.get(k, (None, None))[1] is not None for k in (True, False)],
        whole_graph=graph is not None,
        kernel_hits=_cuda._kernels.cache_info().hits,
    )
    if result["kernel_hits"] < 1:
        raise RuntimeError("CUDA path did not run")
    for key in ("E", "H"):
        result[key] = fingerprint(getattr(grid, key))
    if args.save:
        args.save.write_text(json.dumps(result, allow_nan=False))
    if args.compare:
        reference = json.loads(args.compare.read_text())
        for key in ("size", "dtype", "steps"):
            if result[key] != reference[key]:
                raise ValueError(f"Reference {key} differs")
        if args.geometry != reference.get("geometry", "guide"):
            raise ValueError("Reference geometry differs")
        result["exact"] = all(result[k]["sha256"] == reference[k]["sha256"] for k in ("E", "H"))
    print(json.dumps(result, allow_nan=False), flush=True)
    if not result.get("exact", True):
        raise AssertionError("Full-field digests differ")


if __name__ == "__main__":
    main()
