"""Connectivity and cut-line checks on the geometry actually submitted to FDTD."""
import argparse
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from scipy.ndimage import label
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import devices
from photfdtd.gui.project import validate


def runs(line):
    starts = np.r_[0, 1+np.flatnonzero(line[1:] != line[:-1]), len(line)]
    return [[int(line[i]), int(j-i)] for i,j in zip(starts, starts[1:])]


def inspect(c):
    c = validate(c)["config"]
    shape = c["shape"]
    nx, ny, nz = shape
    category = c["objects"][0]["type"]
    tags = np.zeros(shape, dtype=np.uint8)
    for obj in c["objects"]:
        rect = tuple(slice(i, i+n) for i,n in zip(obj["start"], obj["size"]))
        mask = devices.mask_for(obj)
        if mask is None:
            tags[rect] = 1
        else:
            np.copyto(tags[rect], mask, where=mask != 0)
    # Face-connected components only. Diagonals do not join separate guides.
    components, count = label(tags == 1)
    result = dict(kind=category, shape=shape, nm=c["spacing_nm"], components=int(count),
                  voxels=np.bincount(tags.ravel(), minlength=3).tolist())
    src = c["sources"][0]
    if nz == 1:
        if category in ("tff", "grating", "box", "hexagonal_pc"):
            result["center_cut"] = runs(tags[:,ny//2,0])
        if src["profile"] == "mode":
            ports = []
            for item in c["sources"]+c["detectors"]:
                axis = item["size"].index(max(item["size"]))
                i = list(item["position"])
                i[axis] += item["size"][axis]//2
                point = int(components[tuple(i)])
                i[axis] = slice(None)
                ports.append(dict(component=point, cut=runs(tags[tuple(i)])))
            result.update(ports=ports)
            # Check both sides of every end-to-end lead joint, cell by cell.
            if len(c["objects"]) > 1:
                device = c["objects"][0]
                left, right = device["start"][0], sum(a[0] for a in (device["start"], device["size"]))
                pairs = [(tags[left-1], tags[left])]
                if category != "arc":
                    pairs.append((tags[right-1], tags[right]))
                else:
                    low = device["start"][1]
                    pairs.append((tags[:,low-1], tags[:,low]))
                result["joint_mismatch"] = [int(np.count_nonzero(a!=b)) for a,b in pairs]
            if category in ("directional_coupler", "mzi"):
                sep = []
                for y in tags[:,:,0]:
                    groups = runs(y)
                    if len(groups) == 5:
                        sep.append(groups[2][1])
                result.update(min_gap=min(sep), at_min_gap=sep.count(min(sep)))
    else:
        inlet, outlet = src["position"][0], c["detectors"][0]["position"][0]
        result.update(lead_equal=bool(np.all(tags[inlet-1:inlet+2]==tags[inlet])),
                      inlet=label(tags[inlet]==1)[1], outlet=label(tags[outlet]==1)[1],
                      air_regions=label(tags[inlet]==0)[1],
                      inlet_pixels=int(np.sum(tags[inlet]==1)), outlet_pixels=int(np.sum(tags[outlet]==1)),
                      invariant=bool(np.all(tags==tags[0])))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, nargs="?")
    p.add_argument("--example", help="Inspect a current preset without a ZIP")
    args = p.parse_args()
    if args.example:
        from photfdtd.gui.examples import example
        print(json.dumps(inspect(example(args.example))))
        sys.exit(0)
    if not args.archive:
        p.error("Provide a ZIP or --example")
    with zipfile.ZipFile(args.archive) as z:
        for name in z.namelist():
            if name.endswith(".json"):
                print(json.dumps(inspect(json.loads(z.read(name)))), flush=True)
