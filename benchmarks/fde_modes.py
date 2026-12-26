"""Measure the full-vector FDE build, eigensolve and six-field reconstruction.

Use --save DIRECTORY on the baseline checkout, then --compare DIRECTORY on
the candidate. Run one configuration per process to isolate its peak RSS.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from fdtd_step import peak_rss


def volume_modes(args, start):
    """Build a 3D oxide-clad guide, then solve its central cross-section."""
    from photfdtd import Grid, Solve, Waveguide

    nx, ny = args.shape
    depth = args.depth
    with TemporaryDirectory() as folder:
        begin = perf_counter()
        grid = Grid(
            nx, ny, depth, grid_spacing_x=25e-9, grid_spacing_y=22e-9,
            grid_spacing_z=25e-9, set_PML=False, folder=folder,
        )
        grid.add_object(Waveguide(
            nx, ny, depth, name="oxide", grid=grid, refractive_index=1.44
        ))
        grid.add_object(Waveguide(
            20, 10, depth, name="core", grid=grid, refractive_index=3.48, priority=2
        ))
        built = perf_counter()
        engine = Solve(grid=grid, axis="z", index=depth // 2)
        if args.plot:
            engine.plot()
        solving = perf_counter()
        modes = engine.calculate_mode(lam=1.55e-6, neff=2.4, neigs=2)
        done = perf_counter()
        peak = peak_rss()
    return modes, {
        "shape": [nx, ny, depth], "plot": args.plot,
        "volume_ms": 1000 * (built - begin), "section_ms": 1000 * (solving - built),
        "solve_ms": 1000 * (done - solving), "total_ms": 1000 * (done - begin),
        "import_setup_run_ms": 1000 * (done - start), "peak_rss_mib": peak / 2**20,
    }


def field_errors(expected, fields):
    import numpy as np

    # A mode has one arbitrary phase shared by all six components.
    overlap = np.sum(expected.conj() * fields, axis=(1, 2))
    if not np.all(np.abs(overlap) > 0):
        raise ValueError("Mode overlap vanished")
    aligned = fields * (overlap.conj() / np.abs(overlap))[:, None, None]
    diff = np.linalg.norm(aligned - expected, axis=2)
    return (diff / np.linalg.norm(expected, axis=2)).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--pml", action="store_true")
    parser.add_argument("--fine", action="store_true", help="Use 10 nm spacing in both axes")
    parser.add_argument("--strip-step-nm", type=int, choices=(10, 20),
                        help="500 x 220 nm Si/SiO2 strip in a 3.5 x 2.22 um window")
    parser.add_argument("--asymmetric", action="store_true", help="Use x-low and y-high PML only")
    parser.add_argument("--lossy", action="store_true", help="Set core index to 3.48 + 1e-5j")
    parser.add_argument("--depth", type=int, help="Use a high-level 3D grid of this depth")
    parser.add_argument("--plot", action="store_true", help="Plot the 3D grid section before solving")
    parser.add_argument("--shape", type=int, nargs=2, metavar=("NX", "NY"))
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--save", type=Path)
    reference.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.strip_step_nm:
        if args.shape or args.depth is not None or args.pml or args.fine or args.lossy or args.asymmetric:
            parser.error("The strip benchmark fixes the geometry, materials and boundary conditions")
        # Count cells, not the extra endpoint on each axis of the public mesh.
        args.shape = [3500 // args.strip_step_nm, 2220 // args.strip_step_nm]
    elif args.shape is None:
        args.shape = [96, 80]
    nx, ny = args.shape
    if min(nx, ny) < 48:
        parser.error("Both dimensions must be at least 48 cells")
    if args.depth is not None and (args.depth < 1 or args.pml or args.fine or args.asymmetric or args.lossy):
        parser.error("Volume mode requires a positive depth and the standard zero-boundary setup")
    if args.fine and min(nx, ny) < 72:
        parser.error("Use at least 72 cells per axis for the 10 nm case")
    if args.asymmetric and args.pml:
        parser.error("Choose either --pml or --asymmetric")
    if args.plot and args.depth is None:
        parser.error("--plot requires --depth")

    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(args.checkout.resolve()))
    start = perf_counter()
    import numpy as np
    import scipy
    import scipy.sparse as sparse
    from photfdtd import philsol as ps

    if args.checkout.resolve() not in Path(ps.__file__).resolve().parents:
        raise RuntimeError(f"Unexpected import location: {ps.__file__}")
    if args.depth is not None:
        modes, result = volume_modes(args, start)
        order = np.argsort(modes["effective_index"].real)[::-1]
        neff = modes["effective_index"][order]
        if len(neff) != 2:
            raise ValueError("Expected two guided modes")
        components = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
        fields = np.stack([modes[key] for key in components], axis=1)[order].reshape(2, 6, -1)
        result["neff"] = [[float(b.real), float(b.imag)] for b in neff]
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            np.savez(args.save / "volume.npz", neff=neff, fields=fields)
        if args.compare:
            with np.load(args.compare / "volume.npz") as expected:
                result["neff_max_abs"] = float(np.max(np.abs(neff - expected["neff"])))
                result["field_relative_l2"] = field_errors(expected["fields"], fields)
        print(json.dumps(result, allow_nan=False))
        return
    if args.strip_step_nm:
        dx = dy = args.strip_step_nm / 1000
        width, height = 500 // args.strip_step_nm, 220 // args.strip_step_nm
        core, cladding = 3.476, 1.444
    else:
        dx, dy = (0.010, 0.010) if args.fine else (0.025, 0.022)
        width, height = 2 * round(0.25 / dx), 2 * round(0.11 / dy)
        core, cladding = (3.48 + 1e-5j if args.lossy else 3.48), 1.44
    index = np.full((nx, ny, 3), cladding, dtype=complex if args.lossy else float)
    x0, y0 = (nx - width) // 2, (ny - height) // 2
    index[x0:x0 + width, y0:y0 + height] = core
    k0 = 2 * np.pi / 1.55
    boundaries = {}
    if args.pml or args.asymmetric:
        for axis, low, high in (("x", 6, 7), ("y", 8, 9)):
            for side, width in (("low", low), ("high", high)):
                if args.asymmetric and (axis, side) in (("x", "high"), ("y", "low")):
                    continue
                boundaries[f"{axis}_boundary_{side}"] = "pml"
                boundaries[f"{axis}_thickness_{side}"] = width

    initial = np.random.default_rng(42).standard_normal(2 * nx * ny)
    initial_peak = peak_rss()
    begin = perf_counter()
    operator, matrices = ps.eigen_build(
        k0, index, dx, dy, background_index=cladding, **boundaries
    )
    built = perf_counter()
    beta, ex, ey = ps.solve.solve(operator, k0 * 2.4, E_trial=initial, neigs=2)
    solved = perf_counter()
    fields = []
    for eigenvalue, x, y in zip(beta, ex, ey):
        extra = ps.construct.extra_feilds(k0, eigenvalue, x, y, matrices)
        fields.append(np.stack((x, y, *extra)))
    done = perf_counter()
    peak = peak_rss()

    order = np.argsort(beta.real)[::-1]
    beta = beta[order]
    fields = np.stack(fields)[order]
    if len(beta) != 2 or not np.isfinite(fields).all() or not np.isfinite(beta).all():
        raise ValueError("Invalid modes")
    transverse = fields[:, :2].reshape(len(beta), -1).T
    rhs = transverse * (beta ** 2)
    residual = np.linalg.norm(operator @ transverse - rhs, axis=0) / np.linalg.norm(rhs, axis=0)
    result = {
        "shape": args.shape, "pml": args.pml, "module": ps.__file__,
        "spacing_um": [dx, dy], "asymmetric": args.asymmetric, "lossy": args.lossy,
        "numpy": np.__version__, "scipy": scipy.__version__,
        "initial_peak_rss_mib": initial_peak / 2**20,
        "peak_rss_mib": peak / 2**20, "nnz": operator.nnz,
        "build_ms": 1000 * (built - begin), "solve_ms": 1000 * (solved - built),
        "total_ms": 1000 * (done - begin), "import_setup_run_ms": 1000 * (done - start),
        "neff": [[float(b.real), float(b.imag)] for b in beta / k0],
        "relative_residual": residual.tolist(),
    }
    if args.strip_step_nm:
        result.update(strip_step_nm=args.strip_step_nm, core_cells=[width, height],
                      core_index=core, cladding_index=cladding)
    operators = {"P": operator, **matrices}
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        np.savez(args.save / "modes.npz", beta=beta, fields=fields)
        for name, matrix in operators.items():
            sparse.save_npz(args.save / f"{name}.npz", matrix.tocsr())
    if args.compare:
        errors = {}
        for name, matrix in operators.items():
            original = sparse.load_npz(args.compare / f"{name}.npz")
            delta = matrix - original
            if name == "P":
                original_residual = np.linalg.norm(original @ transverse - rhs, axis=0)
                result["reference_residual"] = (original_residual / np.linalg.norm(rhs, axis=0)).tolist()
            errors[name] = float(np.max(np.abs(delta.data), initial=0))
        result["matrix_max_abs"] = errors
        with np.load(args.compare / "modes.npz") as expected:
            result["neff_max_abs"] = float(np.max(np.abs(beta - expected["beta"])) / k0)
            reference_fields = expected["fields"]
        result["field_relative_l2"] = field_errors(reference_fields, fields)
        vectors = fields.reshape(len(beta), -1)
        baseline = reference_fields.reshape(len(beta), -1)
        overlap = np.abs(np.sum(baseline.conj() * vectors, axis=1))
        norms = np.linalg.norm(baseline, axis=1) * np.linalg.norm(vectors, axis=1)
        result["field_overlap"] = (overlap / norms).tolist()
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
