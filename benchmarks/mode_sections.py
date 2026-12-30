"""Compare fixed-geometry 3D mode sections on nested and intermediate meshes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui.mode_solver import solve


def section(dx, normal):
    # Prescribe the physical aperture and offsets independently of grid size.
    if not (120 % dx == 0 and 480 % dx == 0):
        raise ValueError("Use a spacing dividing 120 nm to center both interfaces")
    a = "xyz".index(normal)
    u, v = (a+1) % 3, (a+2) % 3

    def ordered(length, width, thickness):
        dims = [0, 0, 0]
        dims[a], dims[u], dims[v] = length//dx, width//dx, thickness//dx
        return dims

    def transverse(width, thickness):
        dims = ordered(0, width, thickness)
        return dims[:a] + dims[a+1:]

    core = dict(type="box", name="Core", start=ordered(0,1200,600),
                size=ordered(1200,480,240), n=3.4757)
    config = dict(name="Strip "+normal, shape=ordered(1200,2880,1440),
                  background_n=1.444, objects=[core], spacing_nm=dx)
    params = dict(axis=normal, position=600//dx, start=transverse(240,120),
                  size=transverse(2400,1200), wavelength_nm=1550,
                  count=2, polarization="any", boundary="pec")
    result = solve(dict(config=config, params=params))
    out = []
    for mode in result["modes"]:
        data = {k: mode[k] for k in ("neff", "polarization", "edge_fraction", "residual")}
        # Real transverse fields. The longitudinal phase does not enter S_a.
        e1, e2, h1, h2 = (np.asarray(mode[f+"xyz"[j]])
                           for f in "EH" for j in (u,v))
        flux = np.sum(e1*h2-e2*h1)
        assert flux > 0
        out.append(data)
    return dict(dx_nm=dx, normal=normal, shape=result["shape"], modes=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spacing", nargs="+", type=int, default=[40,30,24,20])
    args = parser.parse_args()
    for dx in args.spacing:
        for axis in ("xyz" if dx == args.spacing[0] else "x"):
            print(json.dumps(section(dx, axis)), flush=True)
