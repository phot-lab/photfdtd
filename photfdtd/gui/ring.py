"""Power in the four guided modes of a planar add-drop resonator.

For an x-normal port, Ey and the adjacent pair of Hz samples define the
forward/backward amplitudes. Center Hz in space, remove its half-step in
time, and use the centered modal admittance from the discrete slab solve.
Each wavelength has its own mode. Radiation and higher-order modes are
not part of the reported powers.
"""
import numpy as np

from ._modes import slab_mode
from .materials import _time_step


_C = 299792458.


def _windows(cfg):
    source = cfg["sources"][0]
    through, drop = cfg["detectors"][:2]
    left = cfg["objects"][0]["start"][0]
    launch = int(round((source["position"][0] + 2*left)/3))
    # Put the incident monitor in the straight lead, separate from the
    # source plane and bend. The two output apertures come from the GUI.
    for x, probe in ((launch, through), (through["position"][0], through),
                     (drop["position"][0], drop), (through["position"][0], drop)):
        lo = probe["position"][1]
        yield x, lo, lo + probe["size"][1]


def _count(cfg):
    source = cfg["sources"][0]
    if source["waveform"] == "gaussian":
        return cfg["steps"]
    return 2*round(10*source["wavelength_nm"]*1e-9/(_C*_time_step(cfg)))


def port_bytes(c, samples):
    size = samples*(4 if c["backend"].endswith("32") else 8)
    if size > 512 << 20:
        raise ValueError("端口时序超过 512 MiB，请减少采样面或时窗 / Port history exceeds 512 MiB")
    return size


def check(cfg):
    """Require the four unambiguous, lossless lead sections of the preset."""
    objects, probes, src = cfg["objects"], cfg["detectors"], cfg["sources"][0]
    if (cfg["shape"][2] != 1 or not (cfg.get("yee_average") or cfg.get("conformal")) or not cfg["pml"]
            or cfg.get("background_k") or any(o.get("k") for o in objects)
            or len(objects) != 5 or objects[0]["type"] != "ring"
            or objects[0].get("axis", "x") != "x"
            or any(o["type"] != "waveguide" for o in objects[1:])
            or len(cfg["sources"]) != 1 or src["type"] != "line"
            or src["polarization"] != "y" or src.get("profile") != "mode"
            or src.get("direction") != 1 or not src["amplitude"]
            or len(probes) < 2 or any(d.get("type") != "line" or d["size"][0] != 1
                                      for d in probes[:2])):
        raise ValueError("环功率测量要求无损 XY 双总线、匹配导模与两个线探测器 / "
                         "Keep the lossless XY add-drop layout, Ey mode and both line probes")
    body = objects[0]
    left, bottom = body["start"][:2]
    right, top = [a+b for a, b in zip(body["start"], body["size"])][:2]
    width = body.get("params", {}).get("port_cells", 0)
    for i, o in enumerate(objects[1:]):
        x0, x1 = (0, left) if i < 2 else (right, cfg["shape"][0])
        y0 = top-width if i % 2 else bottom
        if (o["start"] != [x0, y0, 0] or o["size"] != [x1-x0, width, 1]
                or o["n"] != body["n"]):
            raise ValueError("环端口与直段不匹配 / Reconnect the four ring leads")
    p = cfg["pml"]
    (xi, y0, y1), (xt, _, _), (xd, v0, v1), _ = _windows(cfg)
    if not (src["position"][0]+1 < xi < left-1 and right < xt < cfg["shape"][0]-p
            and p < xd < left-1 and y0 < bottom and bottom+width < y1 <= v0
            and v0 < top-width and top < v1 and src["size"][0] == 1
            and src["position"][1] < bottom < bottom+width < sum(
                (src["position"][1], src["size"][1])) <= top-width):
        raise ValueError("请让探测线覆盖直段与两侧包层 / Span each bus and cladding in the straight leads")
    from .analysis import check_port_arrival, indices
    if cfg.get("conformal_tensor"):
        from .conformal import check_port
        for x,lo,hi in _windows(cfg):
            check_port(cfg,0,x,lo,hi)
    check_port_arrival(cfg, indices(cfg), (xi, xt, xd))
    n = _count(cfg)
    if n > cfg["steps"] or cfg["steps"]*_time_step(cfg)*_C < 20*src["wavelength_nm"]*1e-9:
        raise ValueError("环测量至少需要 20 周期 / At least 20 optical periods required")
    samples = 2*n*sum(b-a for _, a, b in _windows(cfg))
    return port_bytes(cfg, samples)*(1 if cfg["backend"] == "numpy" else 2) + n*16*32


def _phase(n, omega, cw):
    if not cw:
        return np.exp(-1j*np.arange(n)[:, None]*omega)
    angle = np.arange(n)*omega[0]
    fit = np.linalg.pinv(np.column_stack((np.cos(angle), np.sin(angle), np.ones(n))))
    return (fit[0]-1j*fit[1])[:, None]


def _project(trace, eps, dx, dt, wl, phase, omega, average=True, widths=None):
    profiles = [slab_mode(eps, dx, dt, lam, in_plane=True, average=average,widths=widths) for lam in wl]
    if eps.ndim == 2:
        eps = eps[:,0]
    y = np.asarray([item[1] for item in profiles])
    modes = np.column_stack([item[0] for item in profiles])
    area = 1. if widths is None else widths[:,None]
    modes /= np.sqrt(np.sum(modes*modes*eps[:, None]*area, axis=0))
    modes *= area
    # Accumulate the same overlap on all cells and all time steps. A chunk
    # fits in host memory even when a raw record spans hundreds of MiB.
    e = np.zeros(len(wl), complex)
    h = np.zeros_like(e)
    weights = modes*eps[:, None]
    rows = min(2048, max(1, (1 << 20)//(8*len(eps))))
    for a in range(0, trace.shape[1], rows):
        b = min(a+rows, trace.shape[1])
        e += np.einsum("tn,tn->n", trace[0,a:b] @ weights, phase[a:b])
        h += np.einsum("tn,tn->n", trace[1,a:b] @ modes, phase[a:b])
    h *= np.exp(-.5j*omega)/y
    return y*dx/8*abs(e+h)**2, y*dx/8*abs(e-h)**2


def _powers(ports, eps, dx, dt, wl, cw, directions=None, average=True, *, incident=None, widths=None):
    omega = 2*np.pi*_C*dt/wl
    phase = _phase(ports[0].shape[1], omega, cw)
    modes = [_project(a, b, dx, dt, wl, phase, omega, average,
                      None if widths is None else widths[i]) for i,(a,b) in enumerate(zip(ports,eps))]
    inc, reflected = modes[0]
    if not np.isfinite(inc).all() or np.any(inc <= np.finfo(float).tiny):
        raise ValueError("入射导模信号不足 / Insufficient incident guided power")
    if incident is not None:
        incident.extend(inc)
    if directions is not None:
        outputs = [pair[int(sign < 0)] for pair, sign in zip(modes[1:], directions)]
        return np.column_stack([reflected, *outputs])/inc[:, None]
    (_, _), (through, _), (_, drop), (add, _) = modes
    return np.column_stack((through, drop, reflected, add))/inc[:, None]


def analyze(ports, eps, dx, dt, nm, cw, directions=None, average=True, widths=None):
    """Compare two adjacent CW fits, or the complete pulse with its first 80%."""
    n = ports[0].shape[1]
    end = n//2 if cw else round(.8*n)
    earlier = [a[:, :end] for a in ports]
    final = [a[:, end:] for a in ports] if cw else ports
    rows, errors, incident, prior_incident = [], [], [], []
    for i in range(0, len(nm), 16):
        wl = np.asarray(nm[i:i+16], dtype=float)*1e-9
        values = _powers(final, eps, dx, dt, wl, cw, directions, average, incident=incident,widths=widths)
        old = _powers(earlier, eps, dx, dt, wl, cw, directions, average, incident=prior_incident,widths=widths)
        if not (np.isfinite(values).all() and np.isfinite(old).all()):
            raise ValueError("端口功率非有限值 / Nonfinite modal power ratio")
        rows.extend(values)
        errors.extend(np.max(abs(values-old), axis=1))
    # Compare with the peak over the requested band, not a separate
    # normalization for each 16-bin memory batch. Keep output labels aligned.
    if not cw and any(min(power) <= 1.e-4 * max(power)
                      for power in (incident, prior_incident)):
        raise ValueError("入射导模在部分频点过弱，请缩窄分析波段 / "
                         "Weak incident mode in the selected band, narrow the spectrum")
    return np.array(rows), np.array(errors)


class monitor:
    """Keep the final twenty CW cycles or a full pulse, in the grid backend."""
    def __init__(self, cfg, grid):
        from .worker import host
        self.config = cfg
        self.source = cfg["sources"][0]
        self.dx = cfg["spacing_nm"]*1e-9
        self.dt = grid.time_step
        n = _count(cfg)
        self.start = cfg["steps"]-n
        self.taps, self.eps = [], []
        if "analysis" in cfg:
            from .analysis import windows
        else:
            windows = _windows
        for x, lo, hi in windows(cfg):
            shape = (2, n, hi-lo)
            raw = (np.empty(shape, grid.E.dtype) if isinstance(grid.E, np.ndarray)
                   else grid.E.new_empty(shape))
            self.taps.append((raw, grid.E[x, lo:hi, 0, 1], grid.H[x-1, lo:hi, 0, 2],
                              grid.H[x, lo:hi, 0, 2]))
            profile = 1/host(grid.inverse_permittivity_region((x, slice(lo,hi), 0)))
            self.eps.append(profile[:,[1,0]] if cfg.get("conformal") else profile[:,1])

    def sample(self, q):
        i = q-self.start
        if i >= 0:
            for a, ey, lo, hi in self.taps:
                a[0, i] = ey
                a[1, i] = (lo+hi)*.5

    def result(self):
        from .worker import host
        ports = [host(tap[0]) for tap in self.taps]
        return projected(self.config, ports, self.eps, self.dt)


def projected(cfg, ports, eps, dt):
    """Normalize either a historical add-drop layout or selected directed ports."""
    dx = cfg["spacing_nm"]*1e-9
    center = cfg["sources"][0]["wavelength_nm"]
    waveform = cfg["sources"][0]["waveform"]
    cw = waveform == "continuous"
    span = min(50., center*.05)
    nm = [float(center)] if cw else np.linspace(center-span, center+span, 201).tolist()
    if "analysis" in cfg:
        from .analysis import wavelengths, windows
        from .mesh import transverse
        spec = cfg["analysis"]
        nm = wavelengths(cfg).tolist()
        widths = [transverse(cfg,*window) for window in windows(cfg)] if "_mesh_edges_nm" in cfg else None
        values, delta = analyze(ports, eps, dx, dt, nm, cw,
                                spec["directions"], cfg.get("yee_average", False),widths)
        return dict(kind="ports", center_nm=center, waveform=waveform, wavelength_nm=nm,
                    R=values[:, 0].tolist(), T=values[:, 1:].sum(axis=1).tolist(),
                    ports=values[:, 1:].T.tolist(), directions=spec["directions"],
                    labels=[cfg["detectors"][i]["name"] for i in spec["outputs"]],
                    max_window_delta=float(delta.max()))
    values, delta = analyze(ports, eps, dx, dt, nm, cw)
    t, d, r, add = values.T
    return dict(kind="ring", center_nm=center, waveform=waveform, wavelength_nm=nm,
                T=t.tolist(), D=d.tolist(), R=r.tolist(), add=add.tolist(),
                max_window_delta=float(delta.max()))
