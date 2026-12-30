"""Absolute, directional and leakage diagnostics for the workbench S bend."""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd import fdtd
from photfdtd.fdtd.waveforms import pulse_oscillation
from photfdtd.gui.examples import example
from photfdtd.gui.project import validate
from photfdtd.gui.worker import setup, host, slab_mode


def measure(config, reference=False, archive=None):
    gc.collect()
    c = deepcopy(config)
    if reference:
        lead = next(item for item in c["objects"] if item["name"] == "Input")
        lead["size"][0] = c["shape"][0]
        c["objects"] = [lead]
    g = setup(validate(c)["config"])
    source = c["sources"][0]
    in_plane = source["polarization"] == "y"
    cw = source["waveform"] == "continuous"
    nx, ny, _ = c["shape"]
    sx = source["position"][0]
    sections = (sx-4, sx+4, 46,
                c["detectors"][0]["position"][0])
    ylo = c["pml"]+3
    yhi = ny-1-ylo
    # X-normal: +Ey Hz or -Ez Hy. Y-normal: -Ex Hz or +Ez Hx.
    a, b, ax, bx = (1, 2, 0, 2) if in_plane else (2, 1, 2, 0)
    sign = 1 if in_plane else -1
    rect = slice(ylo, yhi)
    xrect = slice(sections[0], sections[-1])
    taps = [(g.E[x, rect, 0, a], g.H[x-1, rect, 0, b], g.H[x, rect, 0, b])
            for x in sections]
    taps += [(g.E[xrect, y, 0, ax], g.H[xrect, y-1, 0, bx], g.H[xrect, y, 0, bx])
             for y in (ylo, yhi)]
    eps = [1/host(g.inverse_permittivity[x, rect, 0, a]) for x in sections]
    steps = c["steps"]
    records = []
    for electric, left, right in taps:
        shape = (2, steps, len(electric))
        records.append(np.empty(shape, dtype=electric.dtype) if isinstance(electric, np.ndarray)
                       else electric.new_empty(shape))
    for q in range(steps):
        g.step()
        for (electric, left, right), rec in zip(taps, records):
            rec[0, q] = electric
            rec[1, q] = (left+right)*.5
    dt = g.time_step
    dx = c["spacing_nm"]*1e-9
    target = source["wavelength_nm"]*1e-9
    period = target/(fdtd.c*dt)
    if cw and not source.get("direction", 0):
        period = round(period)
    wavelength = period*fdtd.c*dt
    omega = 2*np.pi/period
    data = [host(values) for values in records]
    answer = dict(reference=reference, profile=source["profile"], waveform=source["waveform"],
                  direction=source.get("direction", 0), polarization=source["polarization"],
                  wavelength_nm=wavelength*1e9, final_fs=(steps-1)*dt*1e15)
    if archive and not reference:
        with np.load(archive, allow_pickle=False) as old:
            answer["final_error"] = max(float(np.max(abs(host(getattr(g, key))-old[key])))
                                        for key in ("E", "H"))

    def collect(short=False):
        time = np.arange(steps)
        if cw:
            time = time[-round((5 if short else 10)*period):]
            # Full cycles are generally not an integer number of Yee steps.
            # Fit both quadratures and the DC offset at the actual drive.
            angle = omega*time
            fit = np.linalg.pinv(np.column_stack((np.cos(angle), np.sin(angle), np.ones_like(angle))))
            phase = fit[0]-1j*fit[1]
        else:
            if short:
                time = time[:round(.9*steps)]
            pulse = [pulse_oscillation(fdtd.c/target, q*dt, 2*target/fdtd.c, 4*target/fdtd.c)
                     for q in time]
            amplitude = abs(np.exp(-1j*omega*time) @ pulse)
            phase = np.exp(-1j*omega*time)/amplitude
        def project(values):
            window = values[:, time[0]:time[-1]+1]
            e, h = phase.real @ window + 1j*(phase.imag @ window)
            return e, h*np.exp(-.5j*omega)

        # PhotFDTD uses sqrt(eps0) E and sqrt(mu0) H in the lossless Yee grid.
        scale = .5*fdtd.c*dx
        flux, forward, backward = [], [], []
        for record, epsilon in zip(data, eps):
            e, h = project(record)
            mode, y = slab_mode(epsilon, dx, dt, wavelength, in_plane=in_plane)
            weight = epsilon if in_plane else 1.
            mode /= np.sqrt(mode @ (mode*weight))
            ce, ch = e @ (mode*weight), h @ mode / y * sign
            forward.append(scale*y*abs((ce+ch)/2)**2)
            backward.append(scale*y*abs((ce-ch)/2)**2)
            flux.append(scale*sign*np.real(e @ h.conj()))
        sides = []
        for s, record in zip((sign, -sign), data[4:]):
            e, h = project(record)
            sides.append(scale*s*np.real(e*h.conj()))
        lateral = sides[0]+sides[1]
        emitted = flux[1]-flux[0]+sum(lateral[:8])
        return dict(net=flux, forward=forward, backward=backward, source=emitted,
                    launch_share=forward[1]/emitted, left_share=-flux[0]/emitted,
                    mode_fraction=forward[1]/(flux[1]+backward[1]),
                    side=sum(lateral[8:])/emitted, conversion=forward[-1]/emitted,
                    reflection=backward[2]/forward[2], T=forward[-1]/forward[2],
                    closure=(flux[-1]-flux[1]+sum(lateral[8:]))/emitted)
    answer.update(collect())
    answer["delta"] = collect(True)["conversion"]-answer["conversion"]
    if not cw:
        def energy(rec):
            e, h = rec
            return (fdtd.c*dt*dx*.5*sign)*np.einsum("ij,ij->j", e[1:]+e[:-1], h[:-1])
        energies = [energy(rec).sum() for rec in data[:4]]
        lateral = energy(data[4])-energy(data[5])
        answer["pulse_J_per_m"] = energies
        answer["pulse_side_J_per_m"] = lateral[8:].sum()
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="numpy")
    parser.add_argument("--direction", type=int, choices=(0, 1), default=0)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--polarization", choices=("z", "y"), default="y")
    parser.add_argument("--waveform", choices=("continuous", "gaussian"), default="continuous")
    parser.add_argument("--profile", choices=("gaussian", "mode"), default="mode")
    args = parser.parse_args()
    archive = None
    if args.job:
        c = json.loads((args.job/"config.json").read_text(encoding="utf8"))
        archive = args.job/"result.npz"
    else:
        c = example("sbend", polarization=args.polarization)
        src = c["sources"][0]
        src.update(profile=args.profile, waveform=args.waveform)
        src.pop("direction", None)
        if args.direction:
            src["direction"] = args.direction
    c["backend"] = args.backend
    for reference in (False, True):
        print(json.dumps(measure(c, reference, archive), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
