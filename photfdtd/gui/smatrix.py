"""Power-normalized guided ports for reciprocal planar and volume structures.

Each column is a separate excitation. The ports are not inferred from a
power-only capture. Reference planes use the x coordinate of the Ey sample,
with positive transverse E_y setting a common phase gauge on both sides.
"""
import math

import numpy as np

from photfdtd.interconnect import label
from . import analysis, materials, project
from ._modes import slab_mode

_C = 299792458.


def _base(config):
    report = project.validate(config)
    c = report["config"]
    if c.get("mesh_regions"):
        raise ValueError("S 矩阵需要均匀网格 / Use a uniform grid for S matrices")
    if (c["shape"][1] == 1 or c["shape"][0] == 1
            or "symmetry" in c or not c["pml"] or c.get("background_k")
            or any(o.get("k", 0) for o in c["objects"])):
        raise ValueError("请选择无损 XY 或 XYZ 模型，启用 PML 并关闭镜像 / "
                         "Use a lossless XY or XYZ layout with PML and no mirror boundaries")
    if c["shape"][2] > 1 and (c.get("conformal") or c.get("optical") in ("tff","grating")
            or c.get("analysis",c.get("capture",{})).get("kind")=="rt"):
        raise ValueError("三维端口需要非周期直角网格 / Use nonperiodic Cartesian 3D ports")
    if not c["sources"] or c["sources"][0].get("waveform") not in ("continuous","gaussian"):
        raise ValueError("请选择连续波或高斯脉冲 / Supply a CW or Gaussian source waveform")
    return report


def suggest(config):
    """Locate exposed index-guided leads on the left and right of the layout."""
    c = _base(config)["config"]
    pml, dx = c["pml"], c["spacing_nm"]
    nx, ny = c["shape"][:2]
    source = c["sources"][0]
    center = source["wavelength_nm"]
    cw = source["waveform"] == "continuous"
    ports = []
    lead = max(4, round(360/dx))
    placements = (("left", pml+lead), ("right", nx-1-pml-lead))
    if c["shape"][2]>1:
        from . import smatrix_sections
        ports = smatrix_sections.suggest(c, placements)
        placements = ()
    else:
        n = analysis.indices(c)
    for side, x in placements:
        if not pml+3 <= x < nx-pml-3:
            continue
        row = n[x]
        high = row > max(row[pml], row[ny-pml-1])
        edges = np.flatnonzero(np.diff(np.r_[False, high, False])).reshape(-1, 2)
        for j, (a,b) in enumerate(edges):
            lo = (edges[j-1,1]+a+1)//2 if j else pml
            hi = (b+edges[j+1,0]+1)//2 if j+1 < len(edges) else ny-pml
            margin = max(3, round(1200/dx))
            ports.append(dict(name=f"port {len(ports)+1}", side=side, x=x,
                              y0=int(max(lo, a-margin)), y1=int(min(hi, b+margin))))
    span = 0 if cw else min(50., center*.04)
    return dict(ports=ports, min_nm=center-span, max_nm=center+span, samples=1 if cw else 101)


def _frequencies(spec):
    return np.linspace(_C*1e9/spec["max_nm"], _C*1e9/spec["min_nm"], spec["samples"])


def _history(c):
    src = c["sources"][0]
    if src["waveform"] == "gaussian":
        return c["steps"]
    return 2*round(5*src["wavelength_nm"]*1e-9/(_C*materials._time_step(c)))


def _launch(c, port):
    direction = 1 if port["side"] == "left" else -1
    src = dict(name="Port mode", type="line", profile="mode", polarization="y",
               position=[port["x"]-2*direction, port["y0"], 0],
               size=[1, port["y1"]-port["y0"], 1], amplitude=1., direction=direction,
               waveform=c["sources"][0]["waveform"], wavelength_nm=c["sources"][0]["wavelength_nm"])
    return dict({k: v for k, v in c.items() if k not in ("analysis", "optical", "capture", "_physical")},
                sources=[src], detectors=[])


def validate(config, spec):
    report = _base(config)
    c = report["config"]
    if not isinstance(spec, dict) or spec.keys() != {"ports","min_nm","max_nm","samples"}:
        raise ValueError("S 参数设置不完整 / Invalid S matrix settings")
    src = c["sources"][0]
    center, cw = src["wavelength_nm"], src["waveform"] == "continuous"
    lo, hi, nf = spec["min_nm"], spec["max_nm"], spec["samples"]
    if (type(nf) is not int or not analysis._number(lo) or not analysis._number(hi)
            or not ((cw and nf == 1 and lo == hi == center) or
                    (not cw and 3 <= nf <= 401 and .95*center <= lo < hi <= 1.05*center))):
        raise ValueError("连续波只测中心波长，脉冲限制为中心波长±5%内 3–401 点 / "
                         "Use the CW wavelength or 3–401 pulse samples within ±5%")
    if nf > 1 and not np.all(np.diff(_frequencies(spec)) > 0):
        raise ValueError("频点重复，请增大波段 / Increase the bandwidth to resolve distinct frequencies")
    ports = spec["ports"]
    if not isinstance(ports, list) or not 2 <= len(ports) <= 8:
        raise ValueError("需要 2–8 个端口 / Supply 2–8 ports")
    p, dx, dt = c["pml"], c["spacing_nm"]*1.e-9, materials._time_step(c)
    if c["shape"][2]>1:
        from . import smatrix_sections
        return smatrix_sections.validate(c,spec,report,dt,_history(c),cw)
    n = analysis.indices(c)
    nx, ny = n.shape
    if lo*1.e-9 < 4*dx*n.max():
        raise ValueError("介质波长至少需要四格 / Resolve the material wavelength by at least four cells")
    names, sides, width = set(), {"left": [], "right": []}, 0
    for item in ports:
        if (not isinstance(item, dict) or item.keys() != {"name","x","y0","y1","side"}
                or item["side"] not in ("left", "right")
                or any(type(item[k]) is not int for k in ("x", "y0", "y1"))):
            raise ValueError("端口格式错误 / Invalid port definition")
        name = label(item["name"])
        x, a, b, side = (item[k] for k in ("x", "y0", "y1", "side"))
        if (name.casefold() in names or not p+3 <= x < nx-p-3
                or not p <= a < b <= ny-p or b-a < 5
                or any(a < prev["y1"] and b > prev["y0"] for prev in sides[side])):
            raise ValueError(f"{name}: 名称重复、窗口交叠或超界 / Duplicate name, overlapping or invalid port")
        names.add(name.casefold())
        sides[side].append(item)
        width += b-a
        index = n[x,a:b]
        lead = n[:x+2,a:b] if side == "left" else n[x-1:,a:b]
        core = index > max(index[0], index[-1])
        if (not np.all(lead == index) or np.count_nonzero(np.diff(core)) != 2
                or core[:2].any() or core[-2:].any()):
            raise ValueError(f"{name}: 端口应覆盖延伸至边界的一条平直芯层及两侧包层 / "
                             "Span one straight guide extending to the boundary and include cladding")
        eps = index**2
        if c.get("conformal"):
            from .conformal import guide_profile
            eps = guide_profile(c,x,a,b)
        for nm in {lo, hi, center}:
            slab_mode(eps, dx, dt, nm*1e-9, in_plane=True, average=c.get("yee_average", False))
    if (not all(sides.values()) or
            max(t["x"] for t in sides["left"])+1 >= min(t["x"] for t in sides["right"])):
        raise ValueError("左右两侧均需端口且参考面不能交叉 / Supply separate left and right reference planes")
    length = _history(c)
    x0, x1 = min(t["x"] for t in ports), max(t["x"] for t in ports)
    flight = np.sum(n[x0-2:x1+2].min(axis=1))*dx/(_C*dt)
    required = math.ceil(flight + (length if cw else 8*center*1e-9/(_C*dt)))
    if c["steps"] < required:
        raise ValueError(f"时窗不足，至少 {required} 步 / Allow at least {required} time steps")
    size = 2*width*length*(4 if c["backend"].endswith("32") else 8)
    if size > 256 << 20:
        raise ValueError("单次端口记录超过 256 MiB / Shorten the pulse recording or narrow the apertures")
    report = project.validate(_launch(c, ports[0]))
    output = 1 + math.ceil(nf*len(ports)**2*200 / (1 << 20))
    estimate = report["estimated_mib"] + 32 + output + math.ceil(2*size/(1 << 20))
    return dict(config=c, spec=spec, output_mib=output, temporary_mib=0, estimated_mib=estimate)


def _project(trace, eps, wl, dx, dt, cw, average):
    """Return +x and -x complex power waves at each Ey reference plane."""
    from .ring import _phase
    omega = 2*np.pi*_C*dt/wl
    # _phase uses the opposite time harmonic. Conjugate once at the end.
    profiles = [slab_mode(eps, dx, dt, value, in_plane=True, average=average) for value in wl]
    if eps.ndim == 2:
        eps = eps[:,0]
    y = np.array([q[1] for q in profiles])
    modes = np.column_stack([q[0] for q in profiles])
    modes /= np.sqrt(np.sum(eps[:, None]*modes**2, axis=0))
    weighted = eps[:, None]*modes
    e, h = np.zeros((2, len(wl)), complex)
    samples = trace.shape[1]
    fit = _phase(samples, omega, True) if cw else None
    rows = max(1, min(2048, (1 << 17)//len(eps)))
    for start in range(0, samples, rows):
        stop = min(start+rows, samples)
        phase = (fit[start:stop] if cw else
                 np.exp(-1j*np.arange(start, stop)[:, None]*omega))
        e += np.einsum("tf,tf->f", trace[0,start:stop] @ weighted, phase)
        h += np.einsum("tf,tf->f", trace[1,start:stop] @ modes, phase)
    # Hz already averaged across x−½ and x+½. The same cos(βdx/2)
    # is included in y. Its sample time is still ahead by dt/2.
    h *= np.exp(-.5j*omega)/y
    return (np.stack((e+h, e-h))*np.sqrt(dx*y/8)).conj()


def _column(c, spec, column, progress):
    from .worker import setup, host
    ports = spec["ports"]
    grid = setup(_launch(c, ports[column]))
    dt, dx = grid.time_step, grid.grid_spacing
    count = _history(c)
    taps = []
    for port in ports:
        x, j = port["x"], slice(port["y0"], port["y1"])
        shape = (2, count, j.stop-j.start)
        values = (np.empty(shape, grid.E.dtype) if isinstance(grid.E, np.ndarray)
                  else grid.E.new_empty(shape))
        profile = host(grid.inverse_permittivity_region((x, j, 0)))
        eps = 1./(profile[:,[1,0]] if c.get("conformal") else profile[:,1]).astype(float)
        taps.append((values, eps, grid.E[x,j,0,1], grid.H[x-1,j,0,2], grid.H[x,j,0,2]))
    steps = c["steps"]
    for q in range(steps):
        grid.step()
        i = q+count-steps
        if i >= 0:
            for values, _, ey, h0, h1 in taps:
                values[0,i], values[1,i] = ey, .5*(h0+h1)
        if progress and ((q+1)%32 == 0 or q+1 == steps):
            progress(column*steps+q+1)
    cw = c["sources"][0]["waveform"] == "continuous"
    mid = count//2 if cw else round(count*.8)
    wl = _C/_frequencies(spec)
    waves = np.empty((2, 2, len(wl), len(ports)), complex)
    for j, (port, tap) in enumerate(zip(ports,taps)):
        trace = host(tap[0])
        for w, window in enumerate((trace[:,:mid], trace[:,mid:] if cw else trace)):
            for start in range(0,len(wl),16):
                band = slice(start, start+16)
                right, left = _project(window, tap[1], wl[band], dx, dt, cw, c.get("yee_average",False))
                waves[w,:,band,j] = (right,left) if port["side"] == "left" else (left,right)
    return waves


def _matrix(incident, outgoing):
    """Solve S A = B for the measured incident columns; do not assume A diagonal."""
    drive = np.diagonal(incident, axis1=1, axis2=2)
    power = abs(drive)**2
    if (not np.isfinite(incident).all() or not np.isfinite(outgoing).all()
            or np.any(power.min(axis=0) <= np.maximum(1e-4*power.max(axis=0), 1e-30))):
        raise ValueError("入射幅度不足，请缩小频带 / Weak incident mode. Narrow the band")
    a = incident/drive[:,None,:]
    b = outgoing/drive[:,None,:]
    condition = np.linalg.cond(a)
    if not np.all(condition < 1.e5):
        raise ValueError("入射矩阵病态 / Ill-conditioned incident waves")
    s = np.linalg.solve(a.swapaxes(1,2), b.swapaxes(1,2)).swapaxes(1,2)
    leakage = (abs(a-np.eye(a.shape[-1]))**2).sum(axis=1).max(axis=1)
    return s, condition, leakage


def _report(freq, waves, dt, steps):
    previous = _matrix(*waves[0])[0]
    s, condition, leakage = _matrix(*waves[1])
    if not np.isfinite(s).all():
        raise ValueError("S 参数非有限值 / Nonfinite scattering matrix")
    sigma = np.linalg.svd(s, compute_uv=False)[:,0]
    reciprocity = abs(s-s.swapaxes(1,2)).max(axis=(1,2))
    change = abs(s-previous).max(axis=(1,2))
    warnings = []
    if sigma.max() > 1.001:
        warnings.append("最大奇异值超过 1.001，检查被动性 / Check passivity, singular value exceeds 1.001")
    if reciprocity.max() > .01:
        warnings.append("互易偏差超过 0.01 / Reciprocity mismatch exceeds 0.01")
    if change.max() > .01:
        warnings.append("时间窗未收敛，请延长仿真 / Extend run, time-window mismatch exceeds 0.01")
    if leakage.max() > .001:
        warnings.append("非激励端口入波偏高 / Significant incoming waves on other ports")
    delay = np.full(s.shape, None, dtype=object)
    if len(freq) > 1:
        # A full phase turn in less than two samples can alias the fitted
        # delay. Reject coarse sampling even if a wrapped slope looks small.
        if np.max(np.diff(freq))*steps*dt >= .5:
            warnings.append("频率采样过疏，未估算群时延 / Sampling too coarse for delay estimates")
        else:
            phase = np.unwrap(np.angle(s), axis=0)
            delay_s = np.gradient(phase, freq*2*np.pi, axis=0)
            ok = (abs(s) > 1.e-3) & (abs(s-previous) < .05*abs(s))
            ok[1:] &= abs(np.diff(phase,axis=0)) < .9*np.pi
            valid = ok.copy()
            valid[1:] &= ok[:-1]
            valid[:-1] &= ok[1:]
            delay[valid] = delay_s[valid]
    return dict(frequency_hz=freq.tolist(), wavelength_nm=(_C*1e9/freq).tolist(),
                real=s.real.tolist(), imag=s.imag.tolist(), sigma_max=sigma.tolist(),
                reciprocity_error=reciprocity.tolist(), condition_number=condition.tolist(),
                incident_leakage=leakage.tolist(), window_error=change.tolist(),
                group_delay_s=delay.tolist(), warnings=warnings)


def run(config, spec, progress=None):
    """Run independent launches sequentially; retain only projected spectra."""
    import gc
    c = validate(config, spec)["config"]
    freq = _frequencies(spec)
    n = len(spec["ports"])
    waves = np.empty((2, 2, len(freq), n, n), complex)
    column = _column
    if c["shape"][2]>1:
        from functools import partial
        from .smatrix3d import column as vector_column
        column = partial(vector_column, mode_cache={})
    for j in range(n):
        waves[...,j] = column(c, spec, j, progress)
        # Source and boundary objects have a reference back to their grid.
        gc.collect()
    return _report(freq, waves, materials._time_step(c), c["steps"])
