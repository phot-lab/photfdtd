"""Discrete Poynting balance on a source-free Yee control volume.

GUI projects use scaled fields. Energy is J/m in 2D and J in 3D. For the
exact finite-volume identity the boundary pair is E[i] and H[i-1]. Detector
energy additionally uses spatially centered H. No normalization by point peaks.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd import fdtd
from photfdtd.gui.project import validate
from photfdtd.gui.examples import example
from photfdtd.gui.worker import host, setup


def audit(c):
    gc.collect()
    c = validate(c)["config"]
    if any(o.get("k") for o in c["objects"]) or c.get("background_k"):
        raise ValueError("Loss term required for lossy runs")
    shape = tuple(c["shape"])
    p = c["pml"]
    dx = c["spacing_nm"]*1e-9
    src = c["sources"][0]
    steps = c["steps"]
    dim = 2 if shape[2] == 1 else 3
    assert all(s["position"][0] == src["position"][0] for s in c["sources"])
    assert dim == 3 or src["polarization"] == "y"
    # The low x face must lie beyond both the magnetic and electric sources.
    lo, hi = [p+1]*dim, [n-p-1 for n in shape[:dim]]
    lo[0] = src["position"][0] + 3
    kind = c["objects"][0]["type"]
    if kind == "arc":
        lo[1] = c["detectors"][0]["position"][1]
    if kind == "ring":
        lo[0] = c["detectors"][1]["position"][0]
    if dim == 2:
        lo.append(0)
        hi.append(1)
    g = setup(c)
    dt = g.time_step
    gpu = not isinstance(g.E, np.ndarray)
    if gpu:
        import torch
        if not g.E.is_contiguous() or not g.H.is_contiguous():
            raise ValueError("Use the default AoS layout")
    def device(a):
        return torch.as_tensor(a, device=g.E.device) if gpu else a
    def take(a, i):
        return a.index_select(0, i) if gpu else a[i]

    electric, magnetic, neighbors, signs, segments = [], [], [], [], []
    def face(axis, position, lower, upper, normal):
        section = [np.arange(i, j) for i, j in zip(lower, upper)]
        section[axis] = np.array([position])
        points = np.ravel_multi_index(np.ix_(*section), shape).ravel()
        stride = int(np.prod(shape[axis+1:]))
        start = sum(len(i) for i in electric)
        for s in (1, -1):
            u, v = (axis+s)%3, (axis-s)%3
            if dim == 2 and v != 2:
                continue
            electric.append(3*points+u)
            magnetic.append(3*(points-stride)+v)
            neighbors.append(3*points+v)
            signs.append(np.full(points.shape, s*normal, dtype=float))
        segments.append(slice(start, sum(len(i) for i in electric)))

    for axis in range(dim):
        face(axis, lo[axis], lo, hi, -1)
        face(axis, hi[axis], lo, hi, 1)
    for d in c["detectors"]:
        a = d["position"]
        b = [i+n for i,n in zip(a, d.get("size", (1,1,1)))]
        axis = 1 if kind == "arc" else 0
        normal = -1 if kind == "arc" or (kind == "ring" and a[0] == lo[0]) else 1
        face(axis, a[axis], a, b, normal)
    if kind == "phc_waveguide":
        # The full channel between nearest holes is sqrt(3)*a - 2*r wide.
        par = c["objects"][0]["params"]
        half = int(np.sqrt(3)*.5*par["pitch_cells"] - par["radius_cells"])
        middle = shape[1]//2
        for x in (shape[0]//2-par["pitch_cells"]*4, shape[0]//2,
                  shape[0]//2+par["pitch_cells"]*4):
            face(0, x, lo, hi, 1)
            face(0, x, [lo[0],middle-half,0], [hi[0],middle+half+1,1], 1)
    ei, mi, ni = [device(np.concatenate(seq)) for seq in (electric, magnetic, neighbors)]
    orientation = np.concatenate(signs)
    E = g.E.reshape(-1)
    H = g.H.reshape(-1)
    old_e, old_h = take(E, ei), take(H, mi)
    old_right = take(H, ni)
    exact = old_e*0.
    centered = old_e*0.
    inside = tuple(slice(i,j) for i,j in zip(lo, hi))
    for q in range(steps):
        if q == steps-1:
            prev = g.H[inside].clone() if gpu else g.H[inside].copy()
        g.step()
        current_e = take(E, ei)
        common = .5*(current_e+old_e)*old_h
        exact += common
        centered += .5*(common + .5*(current_e+old_e)*old_right)
        old_e = current_e
        old_h, old_right = take(H, mi), take(H, ni)
        if q+1 == round(.9*steps):
            early = host(centered).copy()
    # .5*(epsilon E^q E^q + H^(q-1/2) H^(q+1/2)), integrated over cells.
    ee = g.E[inside]
    inv = g.inverse_permittivity_region(inside)
    stored = .5*dx**dim*float((ee*ee/inv + prev*g.H[inside]).sum())
    def reduce(values):
        return np.array([np.sum(values[s]*orientation[s]) for s in segments])*dt*fdtd.c*dx**(dim-1)
    net, mid, early = reduce(host(exact)), reduce(host(centered)), reduce(early)
    inward = -net[0]
    if not np.isfinite(inward) or inward <= 0:
        raise ValueError("Check forward energy")
    stop = 2*dim+len(c["detectors"])
    ports = mid[2*dim:stop]
    result = dict(kind=kind, backend=c["backend"], steps=steps, shape=shape,
                temporal=src["waveform"], lo=lo, hi=hi, incident=inward,
                faces=net[:2*dim].tolist(), stored=stored,
                closure=(net[:2*dim].sum()+stored)/inward, residual=stored/inward,
                ports=ports.tolist(), late=((ports-early[2*dim:stop])/inward).tolist())
    if kind == "phc_waveguide":
        result.update(defect=par["defect"], center_width_nm=(2*half+1)*c["spacing_nm"],
                      center_share=(mid[stop+1::2]/mid[stop::2]).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kinds", nargs="+")
    parser.add_argument("--backend", default="numpy")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--dx", type=float)
    args = parser.parse_args()
    for kind in args.kinds:
        if args.archive:
            with zipfile.ZipFile(args.archive) as archive:
                c = json.loads(archive.read(kind+".json"))
        else:
            c = example(kind, spacing_nm=args.dx, waveform="gaussian")
        c["backend"] = args.backend
        result = audit(c)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
