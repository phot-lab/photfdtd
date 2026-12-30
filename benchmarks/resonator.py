"""CW and pulsed add-drop measurements with spatial and temporal Yee centering.

Project each port onto its own forward and backward guided mode at every
wavelength. Normalize by the incident mode at the lower input port.
"""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.fdtd import c
from photfdtd.gui import materials
from photfdtd.gui.examples import example
from photfdtd.gui.project import validate
from photfdtd.gui.worker import setup, host, slab_mode


def capture(cfg):
    """Sample only the tangential E/H fields of four local port apertures."""
    gc.collect()
    grid = setup(validate(cfg)["config"])
    src = cfg["sources"][0]
    dx, dt = cfg["spacing_nm"]*1e-9, grid.time_step
    n = cfg["steps"]
    ports = []
    for i, probe in enumerate(cfg["detectors"]):
        x, y, _ = probe["position"]
        lo, hi = y, y + probe["size"][1]
        if not i:
            x0 = round(1380e-9/dx)
            ports.append((x0, lo, hi))
        ports.append((x, lo, hi))
    ports.append((ports[1][0], *ports[2][1:]))
    assert src["position"][0] < ports[0][0] and ports[2][0] < ports[1][0]
    shape = (len(ports), 2, n, ports[0][2]-ports[0][1])
    record = (np.empty(shape, grid.E.dtype) if isinstance(grid.E, np.ndarray)
              else grid.E.new_empty(shape))
    views = []
    for i, (x, lo, hi) in enumerate(ports):
        views.append((record[i], grid.E[x, lo:hi, 0, 1], grid.H[x-1, lo:hi, 0, 2],
                      grid.H[x, lo:hi, 0, 2]))
    eps = [1/host(grid.inverse_permittivity[x, lo:hi, 0, 1]) for x, lo, hi in ports]
    if not all(np.array_equal(eps[0], ep) for ep in eps):
        raise ValueError("Port cross sections must agree")
    for q in range(n):
        materials.apply_loss(grid)
        grid.step()
        for target, et, hl, hr in views:
            target[0, q] = et
            target[1, q] = (hl + hr) * .5
    return host(record), eps[0], dx, dt


def measure(trace, eps, dx, dt, nm, cycles=None):
    """A Gaussian pulse uses a direct DTFT. A CW source fits a harmonic and DC."""
    wl = np.atleast_1d(nm).astype(float)*1e-9
    omega = 2*np.pi*c*dt/wl
    n = trace.shape[-2]
    if cycles:
        assert len(wl) == 1
        first = n-round(2*np.pi*cycles/omega[0])
        if first < 0:
            raise ValueError("Too few CW samples")
        t = np.arange(first, n)*omega[0]
        fit = np.linalg.pinv(np.column_stack((np.cos(t), np.sin(t), np.ones(len(t)))))
        trace = trace[:, :, first:, :]
        phase = (fit[0]-1j*fit[1])[:, None]
    else:
        phase = np.exp(-1j*np.arange(n)[:, None]*omega)
    modes = [slab_mode(eps, dx, dt, lam, in_plane=True, average=True) for lam in wl]
    y = np.array([m[1] for m in modes])
    p = np.column_stack([m[0] for m in modes])
    p /= np.sqrt(np.sum(p*p*eps[:, None], axis=0))
    def dots(a, modes):
        return np.einsum("tn,tn->n", a @ modes, phase)
    fields = []
    for et, ht in trace:
        e = dots(et, p*eps[:, None])
        h = dots(ht, p)*np.exp(-.5j*omega)/y
        fields.append([y*dx/8*abs(e+h)**2, y*dx/8*abs(e-h)**2])
    (inc, reflected), (through, _), (_, drop), (add, _) = fields
    return np.stack((through, drop, reflected, add), axis=1)/inc[:, None]


def analyze(cfg, wavelengths):
    trace, eps, dx, dt = capture(cfg)
    if not np.isfinite(trace).all():
        raise ValueError("Non-finite port samples")
    cw = cfg["sources"][0]["waveform"] == "continuous"
    if cw:
        wavelengths = [cfg["sources"][0]["wavelength_nm"]]
    n = trace.shape[-2]
    earlier = n-round(10*wavelengths[0]*1e-9/(c*dt)) if cw else round(.80*n)
    rows = []
    for start in range(0, len(wavelengths), 16):
        nm = wavelengths[start:start+16]
        current = measure(trace, eps, dx, dt, nm, 10 if cw else None)
        previous = measure(trace[:, :, :earlier], eps, dx, dt, nm, 10 if cw else None)
        for lam, ports, old in zip(nm, current, previous):
            rows.append(dict(nm=float(lam), T=ports[0], D=ports[1], R=ports[2],
                             add=ports[3], guided_sum=sum(ports),
                             delta=max(abs(old-ports))))
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="numpy")
    parser.add_argument("--dx", type=float, default=30)
    parser.add_argument("--gap", type=float, default=90)
    parser.add_argument("--straight", type=float, default=2400)
    parser.add_argument("--radius", type=float, default=2550)
    parser.add_argument("--steps", type=int, default=18000)
    parser.add_argument("--cw", type=float, help="Single CW wavelength (nm)")
    parser.add_argument("--sweep", nargs=3, type=float, default=(1450, 1650, 1))
    args = parser.parse_args()
    cfg = example("ring", spacing_nm=args.dx, straight_nm=args.straight,
                  gap_nm=args.gap, radius_nm=args.radius, yee_average=True,
                  waveform="continuous" if args.cw else "gaussian")
    cfg.update(backend=args.backend, steps=args.steps)
    if args.cw:
        cfg["sources"][0]["wavelength_nm"] = args.cw
    first, last, spacing = args.sweep
    wavelengths = np.arange(first, last+spacing*.01, spacing)
    print(json.dumps(cfg), flush=True)
    rows = analyze(cfg, wavelengths)
    print(json.dumps(max(rows, key=lambda row: row["D"])), flush=True)
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
