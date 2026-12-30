"""Headless, solver-independent analytic references for subcell dielectric tests."""
import argparse
import gc
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import hankel1, h1vp, jv, jvp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd import fdtd
from photfdtd.gui import project, worker
from photfdtd.gui._gds_mesh import _cells

WL = 1550.0
K = 2 * np.pi / WL
R = 360
N = 1.7


def model(dx, shape, objects, source, pml=0, backend="numpy"):
    return dict(
        name="Conformal dielectric audit",
        backend=backend,
        shape=list(shape),
        spacing_nm=dx,
        schema_version=2,
        pml=pml,
        background_n=1.0,
        steps=math.ceil(24000 / (dx * 0.99 / math.sqrt(2))),
        objects=objects,
        sources=[
            dict(
                name="point",
                type="point",
                polarization="z",
                position=list(source),
                amplitude=1.0,
                wavelength_nm=WL,
                waveform="gaussian",
            )
        ],
        detectors=[],
    )


def build(c, method):
    if method == "tensor":
        c = dict(c, conformal=True, conformal_tensor=True)
    elif method != "stair":
        c = dict(c, **{method: True})
    return worker.setup(project.validate(c)["config"])


def polygon(dx, vertices, n=N):
    g = dict(
        layer=1,
        datatype=0,
        cell="DIELECTRIC",
        dbu_nm=1.0,
        polarity="positive",
        origin_nm=[0, 0, 0],
        spacing_nm=dx,
        z_nm=0,
        thickness_nm=0,
        dimension=2,
        clip=[0, 0, 20000, 20000],
        polygons=[[vertices]],
        wavelength_nm=WL,
    )
    start, size = _cells(g)
    return dict(name="prism", n=n, type="gds", axis="z", gds=g, start=start, size=size)


def circle(dx):
    size = 4800 // dx
    radius = R // dx
    disk = dict(
        name="cylinder",
        type="circle",
        axis="z",
        params=dict(centered=1),
        n=N,
        start=[size // 2 - radius, size // 2 - radius, 0],
        size=[2 * radius, 2 * radius, 1],
    )
    return model(dx, (size, size, 1), [disk], (1200 // dx, size // 2, 0), 600 // dx)


def line_reference(s, x, magnetic, order=30):
    """Scattered cylindrical partial waves, divided by the direct Green function."""
    theta = np.angle(x) - np.angle(s)
    radius = abs(x)
    n = np.arange(-order, order + 1)
    u = K * R
    factor = 1 / N if magnetic else N
    d = jv(n, N * u)
    q = factor * jvp(n, N * u)
    a = (q * jv(n, u) - jvp(n, u) * d) / (h1vp(n, u) * d - q * hankel1(n, u))
    scattered = (
        a * hankel1(n, K * abs(s)) * hankel1(n, K * radius) * np.exp(1j * n * theta)
    ).sum()
    return 1 + scattered / hankel1(0, K * abs(x - s))


def pulse(c, g):
    dt = g.time_step * fdtd.c * 1e9
    t = np.arange(c["steps"]) * dt
    return np.exp(-0.5 * ((t - 6 * WL) / (1.2 * WL)) ** 2), K * t


def cylinders(dx, methods):
    c = circle(dx)
    (source,) = c["sources"]
    i, j, _ = source["position"]
    x = np.array([1200, 720, 0, -720, 0, 720])
    y = np.array([0, 960, 1200, 960, -1200, -960])
    ref = np.array(
        [
            [line_reference(-1200 + off, p + off, m) for p in x + 1j * y]
            for m, off in enumerate((0, 0.5 * dx * (1 + 1j)))
        ]
    )
    ix, iy = x // dx + c["shape"][0] // 2, y // dx + c["shape"][1] // 2
    for method in ("empty", *methods):
        tic = perf_counter()
        g = build(dict(c, objects=[]), "stair") if method == "empty" else build(c, method)
        g.sources.clear()
        b, w = pulse(c, g)
        values = np.empty((c["steps"], 2, len(x)))
        # Orthogonal scalar polarizations, additive current at E_z and H_z.
        for t, drive in enumerate(b * np.cos(w)):
            g.update_E()
            g.E[i, j, 0, 2] += drive
            g.update_H()
            g.H[i, j, 0, 2] += drive
            g.time_steps_passed += 1
            values[t, 0] = g.E[ix, iy, 0, 2]
            values[t, 1] = g.H[ix, iy, 0, 2]
        indexes = [round(c["steps"] * 0.85), len(w)]
        out = np.array(
            [np.einsum("t,tij->ij", np.exp(1j * w[:end]), values[:end]) for end in indexes]
        )
        if method == "empty":
            blank = out
        else:
            measure = out / blank
            rms = np.sqrt(np.mean(abs(measure[-1] - ref) ** 2, axis=1))
            worst = np.max(abs(measure[-1] - ref), axis=1)
            print(
                "circle",
                dx,
                method,
                "RMS Ez Hz",
                rms,
                "max",
                worst,
                "window",
                abs(measure[0] - measure[1]).max(),
                "s",
                perf_counter() - tic,
                flush=True,
            )
        del g
        gc.collect()


def plate(dx, methods):
    # Air / dielectric / air. 173 nm and both faces independent of the mesh.
    height = 3000
    nx, ny = 4800 // dx, height // dx
    d = 173
    a = 2097
    obj = polygon(dx, [[a, 0], [a + d, 0], [a + d, height + dx], [a, height + dx]], 1.8)
    c = model(dx, (nx, ny + 1, 1), [obj], (1020 // dx, 0, 0))
    for m in (0, 1):
        ky = 2 * np.pi * m / height
        transverse = np.arange(ny + 1) * ky * dx
        cr = np.sqrt(1 - (ky / K) ** 2)
        ct = np.sqrt(1 - (ky / (K * 1.8)) ** 2)
        # TM in the x,y plane, using transverse electric amplitude.
        r = (ct - 1.8 * cr) / (ct + 1.8 * cr)
        f = 4 * r**2 / (1 - r**2) ** 2
        T = 1 / (1 + f * np.sin(K * 1.8 * ct * d) ** 2)
        for method in ("empty", *methods):
            g = build(dict(c, objects=[]), "stair") if method == "empty" else build(c, method)
            g.sources.clear()
            g[:, 0, :] = fdtd.PeriodicBoundary()
            g[: 600 // dx, :, :] = fdtd.PML()
            g[-600 // dx :, :, :] = fdtd.PML()
            env, w = pulse(c, g)
            fields = np.empty((len(w), 2), complex)
            for t in range(len(w)):
                g.update_E()
                g.E[960 // dx, :, 0, 1] += env[t] * np.cos(w[t] - transverse)
                g.update_H()
                g.time_steps_passed += 1
                fields[t] = g.E[[1560 // dx, 3240 // dx], :ny, 0, 1] @ np.exp(
                    -1j * transverse[:ny]
                )
            out = np.array(
                [np.exp(1j * w[:e]) @ fields[:e] for e in (round(0.85 * len(w)), len(w))]
            )
            if method == "empty":
                blank = out
            else:
                coeff = abs(out / blank - [1, 0]) ** 2
                meas = coeff[-1]
                print(
                    "plate",
                    dx,
                    method,
                    "angle",
                    round(np.arccos(cr) * 180 / np.pi, 3),
                    "R T",
                    meas,
                    "ref T",
                    T,
                    "abs dT",
                    abs(T - meas[1]),
                    "closure",
                    abs(meas.sum() - 1),
                    "window",
                    abs(coeff[0] - coeff[1]).max(),
                    flush=True,
                )
            del g
            gc.collect()


def slanted(dx=40):
    shape = (3840 // dx, 3840 // dx, 1)
    points = [[800, 800], [3040, 2480], [3040, 3200], [800, 1520]]
    c = model(dx, shape, [polygon(dx, points)], (400 // dx, 1600 // dx, 0))
    c["steps"] = 160
    return c


def interface(dx, methods):
    """Dual cell cut by y=0.75x+200. Integrate the clipped triangle exactly."""
    c = slanted(dx)
    for method in methods:
        g = build(c, method)
        inv = g.inverse_permittivity_region((slice(None),) * 3)[:, :, 0]
        for j, (ox, oy) in enumerate(((0.5, 0), (0, 0.5), (0, 0))):
            x = (np.arange(c["shape"][0])[:, None] + ox) * dx
            y = (np.arange(c["shape"][1])[None, :] + oy) * dx
            a = (y - 0.75 * x - 200) / dx + 0.875
            # CDF of the sum of U(0,1) and U(0,.75).
            f = (
                sum(
                    s * np.maximum(0, a - u) ** 2
                    for u, s in ((0, 1), (1, -1), (0.75, -1), (1.75, 1))
                )
                / 1.5
            )
            valid = (x > 1000) & (x < 2800) & (a > 1e-5) & (a < 1.75 - 1e-5)
            f = f[valid]
            eta2 = (0.36, 0.64, 0)[j]
            target = (1 - eta2) / (1 + f * (N * N - 1)) + eta2 * (1 - f + f / (N * N))
            err = inv[..., j][valid] - target
            print(
                "interface",
                dx,
                method,
                "xyz"[j],
                "samples",
                len(err),
                "RMS",
                np.mean(err**2) ** 0.5,
                "worst",
                abs(err).max(),
                flush=True,
            )


def conserved_energy(dx, methods):
    # H is a half step behind E at the start of each update.
    c = slanted(dx)
    rng = np.random.default_rng(763)
    e, h = rng.normal(size=(2, *c["shape"], 3))
    for method in methods:
        g = build(c, method)
        g.sources.clear()
        g.E[:] = e
        g.H[:] = h
        eps = 1 / g.inverse_permittivity
        coupling = getattr(g, "_coupling", None)
        if coupling is not None:
            from scipy.sparse import coo_matrix, diags
            from scipy.sparse.linalg import splu

            loc = coupling.where
            scale = np.where(loc[-1] == 0, -g.grid_spacing_x, g.grid_spacing_y)
            cross = scale[:, None] * coupling.weights
            size = len(cross)
            row = np.repeat(np.arange(size), 4)
            matrix = diags(1 / eps[loc]) + coo_matrix(
                (cross.ravel(), (row, coupling.partner.ravel())), (size, size)
            )
            assert abs(matrix - matrix.T).max() < 1.0e-13
            lu = splu(matrix.tocsc())
            eps[loc] = 0
        U = []
        for t in range(c["steps"]):
            pre = g.H.copy()
            g.step()
            total = np.sum(eps * g.E**2 + pre * g.H)
            if coupling is not None:
                et = g.E[loc]
                total += et @ lu.solve(et)
            U.append(total)
        err = np.max(np.abs(np.asarray(U) / U[0] - 1))
        print("energy", dx, method, "steps", len(U), "relative drift", err, flush=True)
        assert err < 2.0e-12


def tilted(dx, methods):
    """Compact plane pulses through a tilted slab, before a boundary can return."""
    L = 6720
    d = 180
    n = 1.8
    # Normal (-3/5,4/5); 225 nm of y separation gives d=180 nm.
    points = [[480, 1200], [6240, 5520], [6240, 5745], [480, 1425]]
    m = L // dx
    c = model(dx, (m, m, 1), [polygon(dx, points, n)], (m // 2, m // 2, 0))
    grid = np.arange(m) * dx - L / 2
    u = -0.6 * grid[:, None] + 0.8 * grid[None, :]

    def pulse_at(q):
        # The leading edge is still in free space at initialization.
        t = q + 800
        return np.cos(0.5 * np.pi * np.clip(t / 750, -1, 1)) ** 4 * np.cos(K * t)

    x = m // 2
    y = np.array([x - 600 // dx, x + 600 // dx])
    dist = u[x, y]
    for method in methods:
        g = build(c, method)
        g.sources.clear()
        dt = g.time_step * fdtd.c * 1.0e9
        # E(t=0), H(t=dt/2). E_z and H_z are independent in a z-invariant grid.
        for j, (ox, oy) in enumerate(((0.5, 0), (0, 0.5), (0, 0))):
            offset = dx * (-0.6 * ox + 0.8 * oy)
            g.E[:, :, 0, j] = (-0.8, -0.6, 1)[j] * pulse_at(u + offset)
            g.H[:, :, 0, j] = (0.8, 0.6, 1)[j] * pulse_at(u + 0.2 * dx - offset - 0.5 * dt)
        trace = []
        for q in range(int(1800 / dt)):
            g.step()
            trace.append([g.E[x, y, 0, 2], g.H[x, y, 0, 2]])
        trace = np.array(trace)
        # Neither a wall nor the slab end lies inside the discrete dependency cone.
        assert len(trace) + 2 < min(y[0], m - 1 - y[1])
        errors = []
        for j in range(2):
            t = (np.arange(1, len(trace) + 1) + 0.5 * j) * dt
            a, b = dist + 0.1 * dx * j
            r = (1 - n) / (1 + n) * (-1) ** j
            left = pulse_at(a - t) + r * pulse_at(-a - t)
            right = np.zeros_like(t)
            for k in range(6):
                scale = (1 - r * r) * r ** (2 * k)
                left -= r * scale * pulse_at(-a + 2 * (k + 1) * n * d - t)
                right += scale * pulse_at(b - d + (2 * k + 1) * n * d - t)
            exact = np.stack((left, right), axis=1)
            errors.append(np.linalg.norm(trace[:, j] - exact) / np.linalg.norm(exact))
        print("tilted", dx, method, "steps", len(trace), "relative L2 Ez Hz", *errors, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spacing", nargs="+", type=int, default=[60, 40, 30, 20])
    p.add_argument("--methods", nargs="+", default=["stair", "yee_average", "conformal"])
    p.add_argument("--cases", nargs="+", default=["plate", "circle"])
    args = p.parse_args()
    for k in args.cases:
        for dx in args.spacing:
            {
                "plate": plate,
                "circle": cylinders,
                "tilted": tilted,
                "interface": interface,
                "energy": conserved_energy,
            }[k](dx, args.methods)


if __name__ == "__main__":
    main()
