"""Independent, headless checks of rectilinear Yee propagation and energy."""
from pathlib import Path
import sys, argparse, math, os
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd import fdtd
from photfdtd.fdtd.mesh import widths_nm


def axisvec(h, a):
    shape = [1, 1, 1]
    shape[a] = len(h)
    return np.asarray(h).reshape(shape)


def reference_curl(field, widths, forward):
    shape = field.shape
    result = np.zeros(shape)
    for a in range(3):
        if shape[a] == 1:
            continue
        pad = [(0, 0)] * 4
        pad[a] = (0, 1) if forward else (1, 0)
        # Extend the missing tangential field by zero at the terminal face.
        inc = np.diff(np.pad(field, pad), axis=a) / axisvec(widths[a], a)[..., None]
        result += np.cross(np.eye(3)[a], inc)
    return result


def energy(shape, backend):
    rng = np.random.default_rng(202612)
    h = tuple((20.0 + 12 * rng.random(n)) for n in shape)
    dual = tuple(np.r_[w[0], 0.5 * (w[:-1] + w[1:])] for w in h)
    cdt = 0.99 / np.sqrt(sum(w.min() ** -2 for w in h if len(w) > 1))
    eps, mu = 1.0 + rng.random((2, *shape, 3))
    e, m = rng.standard_normal((2, *shape, 3))
    fdtd.set_backend(backend)
    g = fdtd.Grid(
        shape,
        grid_spacing=40.0e-9,
        cell_widths=tuple(w * 1e-9 if len(w) > 1 else None for w in h),
        permittivity=eps,
        permeability=mu,
    )
    np.testing.assert_allclose(g.time_step * fdtd.c * 1e9, cdt, rtol=2e-15, atol=0)

    def put(dst, src):
        if isinstance(dst, np.ndarray):
            dst[:] = src
        else:
            import torch

            dst[:] = torch.as_tensor(src, dtype=dst.dtype, device=dst.device)

    def host(x):
        return x.copy() if isinstance(x, np.ndarray) else x.detach().cpu().numpy().copy()

    put(g.E, e)
    put(g.H, m)

    def weights(electric):
        vol = []
        for i in range(3):
            w = 1.0
            for a in range(3):
                if shape[a] > 1:
                    w = w * axisvec((h if (i == a) == electric else dual)[a], a)
            vol.append(w)
        return np.stack(vol, axis=-1)

    we, wh = weights(True) * eps, weights(False) * mu
    drift = []
    worst = 0
    for q in range(240):
        old = host(g.H)
        g.step()
        e += cdt / eps * reference_curl(m, dual, False)
        m -= cdt / mu * reference_curl(e, h, True)
        E, H = host(g.E), host(g.H)
        drift.append(np.sum(we * E**2 + wh * H * old))
        worst = max(worst, abs(e - E).max(), abs(m - H).max())
    delta = np.max(abs(np.array(drift) / drift[0] - 1))
    print(
        backend, shape, "cdt_nm", cdt, "energy_drift", delta, "max_difference", worst, flush=True
    )
    assert max(delta, worst) < (2e-4 if backend.endswith("32") else 2e-11)


def line(h, film, t=40000.0):
    fdtd.set_backend("numpy")
    n = len(h)
    x = np.r_[0.0, np.cumsum(h)[:-1]]
    np.testing.assert_allclose(sum(h), 9600.0, atol=1e-6)
    # Piecewise-constant layer. Tangential E uses the exact overlap of its
    # dual interval with the film. A non-integer start tests partial cells.
    lo = x - 0.5 * np.r_[h[0], h[:-1]]
    hi = x + 0.5 * h
    overlap = np.maximum(0.0, np.minimum(hi, 4723.0 + 173) - np.maximum(lo, 4723.0)) / (hi - lo)
    eps = 1 + (film * film - 1) * overlap
    local = h.min() != h.max()
    g = fdtd.Grid(
        (n, 1, 1),
        grid_spacing=h[0] * 1e-9,
        cell_widths=(h * 1e-9, None, None) if local else None,
        permittivity=eps[:, None, None],
    )
    w = round(800 / h[0])
    g[:w, :, :] = fdtd.PML()
    g[-w:, :, :] = fdtd.PML()
    dt = g.time_step * fdtd.c * 1e9
    ns = round(t / dt)
    xsrc, a, b = [int(np.argmin(abs(x - p))) for p in (1480, 2800, 6800)]
    np.testing.assert_allclose(x[[xsrc, a, b]], [1480, 2800, 6800], atol=1e-6)
    wl = 1550.0
    k = 2 * np.pi / wl
    time = dt * np.arange(ns)
    signal = np.cos(k * time) * np.exp(-0.5 * ((time - 7500.0) / 1300.0) ** 2)
    records = np.empty((ns, 4))
    tic = perf_counter()
    for i, s in enumerate(signal):
        g.update_E()
        g.E[xsrc, 0, 0, 1] += s
        g.update_H()
        g.time_steps_passed += 1
        records[i] = (
            g.E[a, 0, 0, 1],
            0.5 * (g.H[a - 1, 0, 0, 2] + g.H[a, 0, 0, 2]),
            g.E[b, 0, 0, 1],
            0.5 * (g.H[b - 1, 0, 0, 2] + g.H[b, 0, 0, 2]),
        )
    elapsed = perf_counter() - tic
    # Exact Yee dispersion and impedance in the uniform vacuum lead at a.
    omega = k * dt
    beta = 2 * np.arcsin(h[a] / dt * np.sin(0.5 * omega))
    results = []
    for stop in (int(0.85 * ns), ns):
        E, H, out, hout = np.exp(1j * k * time[:stop]) @ records[:stop]
        H *= np.exp(0.5j * omega) / np.cos(0.5 * beta)
        hout *= np.exp(0.5j * omega) / np.cos(0.5 * beta)
        results.append([0.5 * (E + H), 0.5 * (E - H), 0.5 * (out + hout), 0.5 * (out - hout)])
    return np.array(results), elapsed, ns, dt


def slab():
    n = 3.476
    r = (1.0 - n) / (1.0 + n)
    kd = 2 * np.pi * 173 / 1550
    exact = (1 - r * r) * np.exp(1j * (n - 1) * kd) / (1 - r * r * np.exp(2j * n * kd))
    print("Airy T", abs(exact) ** 2, "phase(rad)", np.angle(exact))
    for dx, refine in [(40, 40), (20, 20), (40, 20), (10, 10), (40, 10)]:
        regions = [dict(axis="x", start_nm=4240, end_nm=5360, spacing_nm=refine, growth=1.25)]
        h = widths_nm((9600 // dx, 1, 1), dx, regions, 800 // dx)[0]
        ref, _, _, _ = line(h, 1.0)
        f, wall, steps, dt = line(h, n)
        blank = abs(ref[-1, 1] / ref[-1, 0]) ** 2
        # Both ports have the same ambient admittance. Keep the mesh
        # scattering in the device response and use the blank for phase.
        R = abs(f[:, 1] / f[:, 0]) ** 2
        amp = (f[:, 2] / f[:, 0]) / (ref[:, 2] / ref[:, 0])
        T = abs(f[:, 2] / f[:, 0]) ** 2
        flux = abs(f[:, 0]) ** 2 - abs(f[:, 1]) ** 2 - abs(f[:, 2]) ** 2 + abs(f[:, 3]) ** 2
        closure = abs(flux[-1]) / abs(f[-1, 0]) ** 2
        print(
            "base,local_nm",
            dx,
            refine,
            "N",
            len(h),
            "steps",
            steps,
            "cdt_nm",
            dt,
            "blank_R",
            blank,
            "R T",
            R[-1],
            T[-1],
            "abs_dT",
            abs(T[-1] - abs(exact) ** 2),
            "phase_err",
            np.angle(amp[-1] / exact),
            "closure",
            closure,
            "window",
            max(abs(T[-1] - T[0]), abs(R[-1] - R[0])),
            "seconds",
            wall,
            flush=True,
        )
        assert blank < 1e-3 and closure < 1.0e-5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backends", nargs="+", default=["numpy"])
    p.add_argument("--cases", nargs="+", default=["energy", "slab"])
    options = p.parse_args()
    if "energy" in options.cases:
        for backend in options.backends:
            for shape in ((13, 1, 1), (1, 9, 12), (11, 10, 9)):
                energy(shape, backend)
    if "slab" in options.cases:
        slab()


if __name__ == "__main__":
    main()
