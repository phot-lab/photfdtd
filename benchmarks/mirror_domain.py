"""Compare one PEC + PML mirror-domain case per process, including a full-coordinate probe."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from fdtd_step import peak_rss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="numpy")
    parser.add_argument("--domain", choices=["full", "half", "quarter"], required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    import photfdtd as pd
    from photfdtd import fdtd

    fdtd.set_backend(args.backend)
    cuda = args.backend.startswith("torch.cuda")
    if cuda:
        import torch
        torch.cuda.reset_peak_memory_stats()

    def asarray(value):
        return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)

    symmetry = {"full": {}, "half": {"x": 1}, "quarter": {"x": 1, "y": -1}}[args.domain]
    with TemporaryDirectory() as folder:
        grid = pd.Grid(
            129, 96, 32, grid_spacing=50e-9, folder=folder, set_PML=False,
            symmetry=symmetry, pec_axes=tuple(axis for axis in "xy" if axis not in symmetry),
        )
        grid.set_PML(pml_width=4)
        engine = grid._grid
        engine.animate = False
        for x in ([53] if "x" in symmetry else [53, 75]):
            for y in ([39] if "y" in symmetry else [39, 56]):
                engine[x, y, 15] = fdtd.PointSource(
                    period=13, polarization="z", amplitude=1 if y == 39 else -1, real_EH_unit=False,
                )
        grid.set_detector(name="probe", x_start=10, x_end=120, y=57, z=15)
        engine.run(4, progress_bar=False)
        if cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        engine.run(96, progress_bar=False)
        if cuda:
            torch.cuda.synchronize()
        result = {
            "backend": args.backend, "domain": args.domain,
            "ms_per_step": (perf_counter() - start) * 1000 / 96,
            "peak_rss_mib": peak_rss() / 2**20, "stored_shape": grid.stored_shape,
            "field_mib": (engine.E.nbytes + engine.H.nbytes) / 2**20,
        }
        if cuda:
            result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        e, h = grid.read_detector(name_det="probe")
        data = dict(E=asarray(grid.full_field("E")), H=asarray(grid.full_field("H")),
                    probe_E=asarray(e), probe_H=asarray(h))
        if not all(np.isfinite(a).all() and np.any(a) for a in data.values()):
            raise ValueError("Non-finite or zero fields")
        if e.shape != (100, 110, 3) or h.shape != e.shape:
            raise ValueError("Unexpected detector dimensions")
        if args.domain == "full":
            np.savez(args.reference, **data)
        else:
            with np.load(args.reference) as expected:
                for key, actual in data.items():
                    baseline = expected[key]
                    if actual.shape != baseline.shape or actual.dtype != baseline.dtype:
                        raise ValueError("Reference shape or dtype differs")
                    result[key + "_max_abs"] = float(np.max(np.abs(actual - baseline)))
                    np.testing.assert_array_equal(actual, baseline)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
