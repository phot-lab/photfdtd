"""Audit workbench remeshing from saved cell projects, including an actual Yee grid."""
import argparse
import gc
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd import fdtd
from photfdtd.gui import examples, project
from photfdtd.gui.worker import setup
from geometry_audit import inspect


def without_metadata(c):
    return {k:v for k,v in c.items() if k != "_physical"}


def physical_grid(c):
    # Do not rely on the user interface's duration calculation here.
    gc.collect()
    g = setup(c)
    dx = c["spacing_nm"]
    shape = tuple(c["shape"])
    dim = sum(n > 1 for n in shape)
    assert g.E.shape[:3] == shape
    periodic = int(c.get("optical") in ("tff","grating"))
    assert len(g.boundaries) == (2*dim-periodic if c["pml"] else 0)
    assert all(b.thickness == c["pml"] for b in g.boundaries if hasattr(b,"thickness"))
    assert math.isclose(g.grid_spacing*1e9, dx, rel_tol=1e-14)
    dt_fs = g.time_step * 1e15
    expected = .99*dx*1e6/(fdtd.c*math.sqrt(dim))
    assert math.isclose(dt_fs, expected, rel_tol=1e-14)
    return dict(shape=shape, dx=dx, dt_fs=dt_fs, steps=c["steps"],
                last_e_fs=(c["steps"]-1)*dt_fs, last_h_fs=(c["steps"]-.5)*dt_fs,
                duration_fs=c["steps"]*dt_fs, pml_nm=dx*c["pml"],
                pml_faces=len(g.boundaries)-periodic,
                shape_nm=[n*dx if n>1 else None for n in shape])


def test_one(source, dx, build=True):
    # Force a real JSON export/import between edits, preserving any base lengths.
    from photfdtd.gui.remesh import remesh
    baseline = project.dumps(source)
    original = project.validate(source)["config"]
    data = remesh(original, dx)
    converted = project.validate(json.loads(project.dumps(data["config"])))["config"]
    restored = remesh(converted, original["spacing_nm"])["config"]
    drift = [k for k in without_metadata(original) if restored.get(k)!=original[k]]
    assert project.dumps(source) == baseline
    fdtd.set_backend("numpy")
    geometry = inspect(converted)
    result = dict(roundtrip_changed=drift, dx=dx, shape=converted["shape"],
                  joint_mismatch=geometry.get("joint_mismatch", []),
                  components=geometry["components"],
                  port_components=[p["component"] for p in geometry.get("ports", [])],
                  steps=converted["steps"], pml=converted["pml"])
    old_dx = original["spacing_nm"]
    dim = sum(n > 1 for n in original["shape"])
    center_errors, edge_errors = [], []
    for key in ("objects", "sources", "detectors"):
        assert len(original[key]) == len(converted[key])
        for a, b in zip(original[key], converted[key]):
            pos = "start" if key == "objects" else "position"
            for i, n in enumerate(original["shape"]):
                if n == 1:
                    assert converted["shape"][i] == 1
                    continue
                x0, x1 = a[pos][i], b[pos][i]
                w0, w1 = a.get("size", [1]*3)[i], b.get("size", [1]*3)[i]
                if key != "objects" and w0 == 1:
                    assert w1 == 1
                    center_errors.append(abs((x0+.5)*old_dx - (x1+.5)*dx))
                else:
                    edge_errors.extend((abs(x0*old_dx - x1*dx), abs((x0+w0)*old_dx - (x1+w1)*dx)))
    result.update(max_point_error_nm=max(center_errors,default=0),
                  max_boundary_error_nm=max(edge_errors,default=0),
                  pml_error_nm=converted["pml"]*dx - original["pml"]*old_dx,
                  duration_error_fs=(converted["steps"]*dx-original["steps"]*old_dx)
                                    *.99*1e6/(fdtd.c*math.sqrt(dim)))
    if build:
        result.update(physical_grid(converted))
    if "report" in data:
        result["report"] = data["report"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--dx", nargs="+", type=float)
    parser.add_argument("--factors", nargs="+", type=float)
    parser.add_argument("--kinds", nargs="+")
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--allow-limits", action="store_true",
                        help="Report explicit mesh or mode area limits separately during boundary sweeps")
    parser.add_argument("--backend")
    parser.add_argument("--y-cw", action="store_true")
    parser.add_argument("--power", action="store_true", help="Paired Y through and device projected transmittance")
    args = parser.parse_args()
    cases = {}
    if args.archive:
        with ZipFile(args.archive) as z:
            for name in z.namelist():
                if name.endswith(".json"):
                    cases[name[:-5]] = json.loads(z.read(name))
    else:
        cases = {kind:examples.example(kind) for kind in sorted(examples.QUALIFIED)}
        cases.update({kind:examples.control(kind) for kind in examples.CONTROLS})
    cases["default"] = project.DEFAULT.copy()
    errors = []
    for kind in args.kinds or cases.keys():
        c = cases[kind]
        if args.backend:
            c["backend"] = args.backend
        if kind == "ysplitter" and args.y_cw:
            c["sources"][0]["waveform"] = "continuous"
        scales = [c["spacing_nm"]*f for f in args.factors] if args.factors else []
        for dx in scales or args.dx or ([25,30] if kind=="default" else
                              [31] if kind=="mzi" else [25] if c["shape"][2]==1 else [55]):
            try:
                record = test_one(c, dx, not args.geometry_only)
                if args.power and kind == "ysplitter":
                    from photfdtd.gui.remesh import remesh
                    from port_power import paired
                    cfg = remesh(c,dx)["config"]
                    record["power"] = paired(kind,cfg)
                if any(record["joint_mismatch"]) or record["roundtrip_changed"] or 0 in record["port_components"]:
                    errors.append((kind,dx))
            except Exception as exc:
                record = dict(dx=dx, error=str(exc))
                if (args.allow_limits and isinstance(exc, ValueError)
                        and any(label in str(exc) for label in
                                ("Mesh exceeds 32 million cells", "Mode plane requires at least 3 cells"))):
                    record["status"] = "rejected_limit"
                else:
                    errors.append((kind,dx))
            print(json.dumps(dict(kind=kind, **record), allow_nan=False), flush=True)
    if errors:
        raise SystemExit(f"Inspect these cases: {errors}")


if __name__ == "__main__":
    main()
