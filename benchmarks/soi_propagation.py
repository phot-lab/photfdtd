"""Two-plane guided power and phase audit for continuous-wave SOI presets.

Run from the repository root. All powers below are ratios in simulation
units. Compare like apertures on the two planes, not detector maxima.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import materials, project, soi, worker
from photfdtd.gui._vector_port import vector_mode


def run(kind, backend, cycles, factor):
    config = soi.example(kind)
    config.update(backend=backend, steps=round(config["steps"]*factor))
    c = project.validate(config)["config"]
    source = c["sources"][0]
    assert source["waveform"] == "continuous" and source["size"][0] == 1
    g = worker.setup(c)
    dx, dt = g.grid_spacing, g.time_step
    wl = source["wavelength_nm"]*1e-9
    w = 2*np.pi*299792458*dt/wl
    window = round(cycles*2*np.pi/w)
    assert c["steps"] >= 2*window
    xs = [source["position"][0]+round(500e-9/dx), c["detectors"][0]["position"][0]]
    assert xs[0] < xs[1]
    y, z = worker._region(source)[1:]
    sections = []
    for x in xs:
        section = (slice(x, x+1), y, z)
        epsilon = 1./worker.host(g.inverse_permittivity_region(section))[0]
        sections.append(epsilon[..., [1, 2, 0]] if g._gui_average else epsilon[..., 0])
    np.testing.assert_allclose(*sections, rtol=1e-6)
    e, h, b = vector_mode(sections[0], dx, dt, wl, 0)
    kdx = 2*np.arcsin(.5*b)
    centre = np.cos(.5*kdx)
    def cross(a, b):
        return (a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]).sum(axis=(-2, -1))
    norm = cross(e, h.conj()).real
    assert norm > 0
    # Fit E(t) and H(t+dt/2) to both quadratures and a free DC offset.
    # A 32-step buffer keeps the memory cost independent of elapsed time.
    shape = (2, 2, 32, *e.shape[:2], 2)
    cuda = not isinstance(g.E, np.ndarray)
    buf = g.E.new_empty(shape) if cuda else np.empty(shape, dtype=g.E.dtype)
    coeffs = []
    for start in (c["steps"]-2*window, c["steps"]-window):
        phase = w*np.arange(start, start+window)
        design = np.column_stack((np.cos(phase), np.sin(phase), np.ones_like(phase)))
        fit = np.linalg.pinv(design)
        coeffs.append(fit[0]-1j*fit[1])
    fits = np.zeros((2, 2, 2, *e.shape[:2], 2), dtype=complex)
    for q in range(c["steps"]):
        materials.apply_loss(g)
        g.step()
        rel = q - (c["steps"]-2*window)
        if rel < 0:
            continue
        j, t = divmod(rel, window)
        slot = t % 32
        for i, x in enumerate(xs):
            buf[0, i, slot] = g.E[x, y, z, 1:]
            buf[1, i, slot] = .5*(g.H[x, y, z, 1:]+g.H[x-1, y, z, 1:])
        if slot == 31 or t == window-1:
            part = worker.host(buf[:, :, :slot+1])
            fits[j] += np.einsum("t,fituvc->fiuvc", coeffs[j][t-slot:t+1], part)
    E = fits[:, 0]
    H = fits[:, 1]*np.exp(-.5j*w)
    # In the Yee stencil H is collocated by x-averaging, which introduces
    # cos(k dx/2). Undo it only in the modal decomposition, not raw flux.
    a = cross(E, h.conj())/norm
    d = cross(e.conj(), H)/(centre*norm)
    forward, backward = .5*(a+d), .5*(a-d)
    inc = abs(forward[:, 0])**2
    assert np.isfinite(inc).all() and np.min(inc) > 0.
    T = abs(forward[:, 1])**2/inc
    R = abs(backward)**2/inc[:, None]
    flux = cross(E, H.conj()).real/(inc[:, None]*centre*norm)
    jump = (xs[1]-xs[0])*kdx
    phase_error = np.angle(forward[:, 1]/forward[:, 0]*np.exp(1j*jump))
    return dict(kind=kind, backend=backend, shape=c["shape"], steps=c["steps"],
                dx_nm=dx*1e9, dt_fs=dt*1e15, cycles=cycles, x=xs,
                aperture=source["size"][1:], wavelength_nm=wl*1e9,
                mode_neff=kdx*wl/(2*np.pi*dx), T=T.tolist(), R=R.tolist(),
                net_flux=flux.tolist(), phase_error_rad=phase_error.tolist(),
                phase_neff=((jump-phase_error)*wl/(2*np.pi*(xs[1]-xs[0])*dx)).tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=["soi_strip", "soi_rib"])
    cli.add_argument("--backend", default="torch.cuda.float32")
    cli.add_argument("--cycles", type=int, default=5)
    cli.add_argument("--factor", type=float, default=1.)
    print(json.dumps(run(**vars(cli.parse_args())), allow_nan=False))
