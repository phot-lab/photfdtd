"""Full-vector finite-window modes of a missing-hole solid-core PCF.

The solver operates in y,z, with continuous x propagation and angular
frequency. The computational boundary is perfectly conducting, not an
outgoing-wave approximation. Only real phase index is estimated.
"""
import math

import numpy as np

DEFAULT = dict(pitch_um=2.3, diameter_um=1.1, rings=3, n_glass=1.444,
               n_hole=1., wavelength_nm=1550, spacing_nm=160, polarization="y")

_LIMITS = dict(pitch_um=(.4, 10), diameter_um=(.1, 9), rings=(2, 5),
               n_glass=(1.01, 4), n_hole=(1, 3.9), wavelength_nm=(400, 5000),
               spacing_nm=(10, 500))


def validate(params):
    if not isinstance(params, dict) or params.keys() - DEFAULT.keys():
        raise ValueError("未知光纤参数 / Unknown PCF settings")
    p = {**DEFAULT, **params}
    for key, (lo, hi) in _LIMITS.items():
        value = p[key]
        if (type(value) not in (float, int) or not lo <= value <= hi
                or key == "rings" and type(value) is not int):
            raise ValueError(f"{key} 超出范围 / Expected {key} in [{lo}, {hi}]")
    if p["polarization"] not in ("y", "z"):
        raise ValueError("主偏振应为 y 或 z / Choose y or z polarization")
    if p["n_hole"] >= p["n_glass"]:
        raise ValueError("孔内折射率须低于玻璃 / Hole index must be below glass index")
    pitch, diameter = p["pitch_um"], p["diameter_um"]
    d = p["spacing_nm"] / 1000
    if not .2 <= diameter / pitch <= .8:
        raise ValueError("孔径与节距比应为 0.2–0.8 / Diameter/pitch must be 0.2–0.8")
    if diameter < 4*d or p["wavelength_nm"] < 6*p["spacing_nm"]*p["n_glass"]:
        raise ValueError("网格过粗，孔径至少 4 格且玻璃内波长至少 6 格 / "
                         "Resolve holes by at least 4 cells and glass wavelength by 6")
    n = 2*math.ceil((p["rings"] + .72)*pitch / d) + 1
    if n > 127:
        raise ValueError("截面超过 127 格，请减少环数或增大间距 / "
                         "Window exceeds 127 cells. Reduce rings or increase grid spacing")
    return dict(config=p, shape=[n, n], estimated_mib=220+math.ceil(n*n/64))


def _section(p, n):
    """Triangular lattice with 6r holes on ring r and one missing center."""
    pitch, radius, rings = p["pitch_um"], p["diameter_um"]/2, p["rings"]
    dx = p["spacing_nm"]/1000
    coord = (np.arange(n)-n//2)*dx
    y, z = coord[:, None], coord[None, :]
    fill = np.zeros((n, n))
    # Area sampling is performed only inside each hole's bounding square.
    offset = (np.arange(6)-2.5)*dx/6
    for a in range(-rings, rings+1):
        for b in range(-rings, rings+1):
            if not 0 < max(abs(a), abs(b), abs(a+b)) <= rings:
                continue
            cy, cz = pitch*(a + b/2), pitch*b*math.sqrt(3)/2
            iy = np.flatnonzero(abs(coord-cy) <= radius+.5*dx)
            iz = np.flatnonzero(abs(coord-cz) <= radius+.5*dx)
            y2 = (coord[iy, None] + offset - cy)**2
            z2 = (coord[iz, None] + offset - cz)**2
            inside = y2[:, None, :, None] + z2[None, :, None, :] < radius**2
            fill[np.ix_(iy, iz)] += inside.mean(axis=(2, 3))
    # A circular glass jacket in air avoids the spurious high-index
    # rectangular corners of an unbounded glass background. The largest
    # allowed holes leave a radial jacket thickness of at least 0.1 pitch.
    outside = y*y + z*z > ((rings+.5)*pitch)**2
    eps = p["n_glass"]**2 + fill*(p["n_hole"]**2-p["n_glass"]**2)
    eps[outside] = 1.
    core = y*y + z*z <= (pitch-radius)**2
    return eps, core


def _half(values, axis, side):
    """Average pairs towards high (+1) or low (-1) sample positions."""
    x = values.swapaxes(axis, 0)
    result = np.empty_like(x)
    if side > 0:
        result[:-1] = (x[:-1]+x[1:])/2
        result[-1] = x[-1]/2  # omitted PEC tangential sample
    else:
        result[1:] = (x[:-1]+x[1:])/2
        result[0] = x[0]      # constant dielectric extension
    return result.swapaxes(axis, 0)


def preview(params):
    """Actual rasterized cross section, without an eigenvalue solve."""
    model = validate(params)
    p, n = model["config"], model["shape"][0]
    eps, _ = _section(p, n)
    half = n*p["spacing_nm"]/2000
    return dict(config=p, shape=[n, n], extent_um=[-half, half, -half, half],
                index=np.sqrt(eps).T.tolist())


def solve(params):
    """Return JSON-ready, cell-centered fields (rows z, columns y)."""
    from ._vector_port import vector_mode
    model = validate(params)
    p = model["config"]
    n = model["shape"][0]
    dx = p["spacing_nm"]/1000
    wavelength = p["wavelength_nm"]/1000
    pol = int(p["polarization"] == "z")
    eps, core = _section(p, n)
    ey = _half(eps, 1, -1)
    edge_eps = np.stack([ey, _half(eps, 0, -1), _half(ey, 0, -1)], axis=-1)
    edge = np.ones_like(core)
    edge[2:-2, 2:-2] = False
    out = {}

    def localized(e, h, b, residual):
        neff = b*wavelength/(2*np.pi*dx)
        if not p["n_hole"] < neff < p["n_glass"]:
            return False
        y = _half(e[..., 0].real, 1, 1)
        z = _half(e[..., 1].real, 0, 1)
        x = _half(_half(e[..., 2].imag, 0, 1), 1, 1)
        t2 = y*y + z*z
        i2 = t2 + x*x
        power = (_half((e[..., 0]*h[..., 1].conj()).real, 1, 1)
                 - _half((e[..., 1]*h[..., 0].conj()).real, 0, 1))
        cross = (y, z)[pol]
        fraction = np.sum(cross*cross) / t2.sum()
        core_fraction = i2[core].sum()/i2.sum()
        edge_fraction = i2[edge].sum()/i2.sum()
        # Reject side-wall box modes and cladding modes. These limits
        # describe localization in this window, not a leakage-loss bound.
        if (core_fraction < .45 or edge_fraction > .005 or fraction <= .5
                or power.sum() <= 0 or power[core].sum() <= 0):
            return False
        scale = cross.flat[np.argmax(np.abs(cross))]
        out.update(neff=float(neff), residual=float(residual),
                   polarization_fraction=float(fraction), core_fraction=float(core_fraction),
                   edge_fraction=float(edge_fraction),
                   power_core_fraction=float(power[core].sum()/power.sum()),
                   Ey=(y/scale).T.tolist(), Ez=(z/scale).T.tolist(),
                   Ex=(x/scale).T.tolist(), magnitude=(np.sqrt(i2)/abs(scale)).T.tolist())
        return True

    vector_mode(edge_eps, dx, None, wavelength, pol, localized=localized)
    half = n*dx/2
    return dict(out, config=p, shape=[n, n], spacing_nm=p["spacing_nm"],
                extent_um=[-half, half, -half, half], index=np.sqrt(eps).T.tolist(),
                holes=3*p["rings"]*(p["rings"]+1),
                jacket_radius_um=(p["rings"]+.5)*p["pitch_um"], outside_n=1.,
                core_radius_um=p["pitch_um"] - p["diameter_um"]/2,
                boundary="PEC", propagation="+x", phasor="exp(iωt−iβx)",
                units=dict(extent_um="µm", spacing_nm="nm", index="1", neff="1",
                           fields="normalized E", fractions="1"),
                components=dict(Ex="imag", Ey="real", Ez="real"))

