"""Tabulated optical materials and single-frequency passive loss for GUI grids.

The library tables use micrometres. The GUI uses vacuum wavelength in nm.
For n + ik we match epsilon' = n² - k² and sigma = 2 omega epsilon0 n k
at one wavelength. This is not a wideband dispersion fit.
"""

from bisect import bisect_left
import csv
from functools import lru_cache
import math
from pathlib import Path

import numpy as np


_FOLDER = Path(__file__).resolve().parents[1] / "materials"
_TABLES = {path.stem: path for path in sorted(_FOLDER.glob("*.csv"))}
_C = 299792458.
_EPS0 = 1. / (4e-7 * math.pi * _C**2)


def _column(rows, start):
    # H2O has independent n and k axes, blank cells and two measured k
    # values at 1.15 µm. Average repeated wavelengths before interpolation.
    grouped = {}
    for row in rows:
        if start >= len(row) or not row[start].strip():
            continue
        nm = round(float(row[start]) * 1000, 9)
        value = float(row[start + 1])
        if not math.isfinite(nm) or not math.isfinite(value) or nm <= 0 or value < 0:
            raise ValueError("材料库数据异常 / Invalid optical data")
        grouped.setdefault(nm, []).append(value)
    return (tuple(sorted(grouped)),
            tuple(sum(values) / len(values) for _, values in sorted(grouped.items())))


@lru_cache(maxsize=64)
def _table(name):
    if name not in _TABLES:
        raise ValueError("材料名称无效 / Unknown material")
    with _TABLES[name].open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows = list(reader)
    n = _column(rows, 0)
    k = _column(rows, 2) if len(header) == 4 else None
    common = (n, k) if k is not None else (n,)
    low = max(column[0][0] for column in common)
    high = min(column[0][-1] for column in common)
    return dict(id=name, min_nm=low, max_nm=high, has_k=k is not None), n, k


def catalog():
    """Return the joint interpolation range, never extrapolating k."""
    return [dict(_table(name)[0]) for name in _TABLES]


def _interpolate(column, nm):
    wavelengths, values = column
    i = bisect_left(wavelengths, nm)
    if wavelengths[i] == nm:
        return values[i]
    fraction = (nm - wavelengths[i - 1]) / (wavelengths[i] - wavelengths[i - 1])
    return (1 - fraction) * values[i - 1] + fraction * values[i]


def lookup(name, wavelength_nm):
    """Read an allowlisted table with independent piecewise-linear n/k curves."""
    if not isinstance(name, str):
        raise ValueError("材料名称无效 / Unknown material")
    info, nc, kc = _table(name)
    if (type(wavelength_nm) not in (int, float)
            or not info["min_nm"] <= wavelength_nm <= info["max_nm"]):
        bounds = f"{name}  {info['min_nm']:g}–{info['max_nm']:g} nm"
        raise ValueError(f"波长超出材料数据范围 / Outside wavelength range ({bounds})")
    n = _interpolate(nc, wavelength_nm)
    k = _interpolate(kc, wavelength_nm) if kc is not None else 0.
    eps = n * n - k * k
    conductivity = 4 * math.pi * _C * _EPS0 * n * k / (wavelength_nm * 1e-9)
    supported = eps >= 1
    if not supported:
        zh = "实部介电常数小于 1，当前时间步和材料模型不支持求解"
        en = "Real relative permittivity below 1 requires a different time step or dispersion model"
    elif kc is None:
        zh = "未提供 k，按无损处理"
        en = "No k data supplied. Assumed lossless"
    else:
        zh = "仅匹配中心波长的电导率，未拟合宽带色散"
        en = "Conductivity matched at the source wavelength only. No broadband dispersion fit"
    return dict(info, wavelength_nm=wavelength_nm, n=n, k=k, epsilon_r=eps,
                conductivity_s_m=conductivity, supported=supported, reason_zh=zh, reason_en=en)


def _coefficients(n, k, wavelength_nm, dt, fp32, *, phase_fit=False):
    if (type(n) not in (float, int) or not 0 < n <= 100
            or type(k) not in (float, int) or not 0 <= k <= 100):
        raise ValueError("需要 0 < n ≤ 100 和 0 ≤ k ≤ 100 / Invalid n or k")
    eps = n**2 - k**2
    if eps < 1 and not (phase_fit and not k and n>.99):
        raise ValueError("该时间步要求 n²−k² ≥ 1 / This time step requires n²−k² ≥ 1")
    if not k:
        return eps, 1.
    # Centered Ohmic current sigma*(E_new+E_old)/2. The existing Yee
    # update adds the curl term, with eps*(1+s) as its denominator.
    s = (2 * math.pi * _C * dt / (wavelength_nm * 1e-9)) * (n * k / eps)
    decay = (1. - s) / (1. + s)
    if (np.float32(decay) if fp32 else decay) == 1.:
        raise ValueError("当前精度无法分辨此损耗，请提高精度 / Loss is unresolved at this precision")
    return eps * (1. + s), decay


def _time_step(config):
    if config.get("mesh_regions"):
        from .mesh import dt
        return dt(config)
    dim = sum(n > 1 for n in config["shape"])
    dx = config["spacing_nm"] * 1e-9
    return 0.99 / (_C * math.sqrt(dim / dx**2))


def resolve_config(config):
    """Refresh library values on submission without changing legacy projects."""
    c = dict(config)
    c["objects"] = [dict(obj) for obj in config["objects"]]
    sources = c["sources"]
    if not sources:
        raise ValueError("缺少源波长 / A source wavelength is required")
    wl = sources[0]["wavelength_nm"]
    dt = _time_step(c)
    for item, prefix in [(c, "background_")] + [(obj, "") for obj in c["objects"]]:
        name = item.get(prefix + "material", "")
        if not isinstance(name, str):
            raise ValueError("材料名称无效 / Invalid material name")
        if name:
            data = lookup(name, wl)
            if not data["supported"]:
                raise ValueError(f"{name}  {data['reason_zh']} / {data['reason_en']}")
            item[prefix + "n"], item[prefix + "k"] = data["n"], data["k"]
        n, k = item[prefix + "n"], item.get(prefix + "k", 0.)
        _coefficients(n, k, wl, dt, c["backend"].endswith("32"))
        if (name or k) and any(src["wavelength_nm"] != wl for src in sources):
            raise ValueError("查表或有损材料要求同一源中心波长 / "
                             "Tabulated or lossy media require a single source wavelength")
    return c


def phase_materials(config):
    """Build numerical indices for the axial Yee dispersion relation at the carrier.

    At omega0, sin(k*h/2) = (n_Yee/S) sin(omega0*dt/2), S=c*dt/h.
    Physical material metadata in the saved design remains independent of h.
    """
    if not config.get("phase_fit"):
        return config, None
    from . import devices
    if config.get("mesh_regions") or "_mesh_edges_nm" in config:
        raise ValueError("相位拟合需要均匀网格 / Phase fitting requires a uniform grid")
    sources = config["sources"]
    if not sources or len({s["wavelength_nm"] for s in sources}) != 1:
        raise ValueError("相位拟合需要唯一源中心波长 / Phase fitting requires one carrier wavelength")
    if config.get("background_k") or any(o.get("k") for o in config["objects"]):
        raise ValueError("相位拟合需要无损介质 / Use lossless media for phase fitting")
    wl = sources[0]["wavelength_nm"]
    dx = config["spacing_nm"]
    alpha = math.pi*dx/wl
    courant = _C*_time_step(config)/(dx*1e-9)
    scale = courant/math.sin(courant*alpha)
    indices = {}
    def fitted(n):
        if n not in indices:
            if wl < 4*n*dx:
                raise ValueError("相位拟合每介质波长至少四格 / Resolve each material wavelength by four cells")
            value = scale*math.sin(n*alpha)
            # Positive diagonal epsilon with min(n)>c*dt*sqrt(sum(1/h²))
            # gives a strictly stable lossless uniform Yee update.
            if value <= .99*(1+1.e-6):
                raise ValueError("拟合系数未满足 CFL 余量，请加密 / Refine the grid for phase-fit CFL stability")
            indices[n] = value
        return indices[n]
    numerical = dict(config, background_n=fitted(config["background_n"]),objects=[])
    for obj in config["objects"]:
        item = dict(obj,n=fitted(obj["n"]))
        if "n2" in obj or devices.BY_TYPE.get(obj["type"],{}).get("secondary"):
            item["n2"] = fitted(obj.get("n2",1.46))
        numerical["objects"].append(item)
    info = dict(wavelength_nm=wl,min_index=min(indices),max_index=max(indices),
                min_fitted_index=min(indices.values()),max_fitted_index=max(indices.values()))
    return numerical, info


def create_grid(fdtd, config):
    """Create the worker grid with real coefficients for the background."""
    wl = config["sources"][0]["wavelength_nm"]
    eps, decay = _coefficients(config["background_n"], config.get("background_k", 0.),
                               wl, _time_step(config), config["backend"].endswith("32"),
                               phase_fit=config.get("phase_fit",False))
    options = {}
    if "_mesh_edges_nm" in config:
        from .mesh import widths
        options["cell_widths"] = tuple(w*1.e-9 for w in widths(config))
    grid = fdtd.Grid(tuple(config["shape"]), grid_spacing=config["spacing_nm"] * 1e-9,
                     permittivity=eps, **options)
    grid._gui_decay = None if decay == 1. else decay
    return grid


def register_object(fdtd, grid, config, obj, rank, mask=None):
    """Paint one GUI object in priority order. A zero mask leaves both maps intact."""
    shape = tuple(obj["size"])
    if mask is not None:
        mask = np.asarray(mask)
        # Masks are integer tags. Avoid a second dense membership array.
        if (mask.shape != shape or mask.dtype.kind not in "biu"
                or mask.min() < 0 or mask.max() > 2):
            raise ValueError("器件掩模无效 / Invalid geometry mask")
    region = tuple(slice(a, a + n) for a, n in zip(obj["start"], shape))
    wl = config["sources"][0]["wavelength_nm"]
    numpy_grid = isinstance(grid.E, np.ndarray)
    for level in ((1,) if mask is None else (1, 2)):
        selected = None if mask is None else mask == level
        if selected is not None and not selected.any():
            continue
        n, k = (obj["n"], obj.get("k", 0.)) if level == 1 else (obj["n2"], 0.)
        eps, decay = _coefficients(n, k, wl, grid.time_step, config["backend"].endswith("32"),
                                   phase_fit=config.get("phase_fit",False))
        priority = rank
        if selected is not None:
            if selected.all():
                selected = None
            elif numpy_grid:
                priority = selected.astype(np.int16)
                priority *= rank
            else:
                import torch
                selected = torch.as_tensor(selected, device=grid.E.device)
                priority = selected.to(dtype=torch.int16).mul_(rank)
        layer = fdtd.Object(permittivity=eps, priority_matrix=priority)
        grid[region] = layer
        # Registration has painted the grid. GUI layers are never registered
        # again. Retaining an int16 volume per layer would grow with each
        # overlapping device; the original project stores the geometry.
        if selected is not None:
            layer.priority = None
            del priority
        if decay == 1. and grid._gui_decay is None:
            continue
        if grid._gui_decay is None or isinstance(grid._gui_decay, float):
            fill = 1. if grid._gui_decay is None else grid._gui_decay
            grid._gui_decay = (np.full(grid.shape, fill, dtype=grid.E.dtype) if numpy_grid
                               else grid.E.new_full(grid.shape, fill))
        target = grid._gui_decay[region]
        if selected is None:
            target[...] = decay
        else:
            target[selected] = decay


def apply_loss(grid):
    """Apply the old-E term immediately before each grid.step, including CUDA slabs."""
    decay = grid._gui_decay
    if decay is not None:
        grid.E *= decay if isinstance(decay, float) else decay[..., None]

