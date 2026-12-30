"""Matched blank runs for normally incident films and the in-plane Fresnel lens."""
from copy import deepcopy
import math

import numpy as np


def example(kind, dx, *, waveform, **options):
    from .examples import _focusing, _project
    if kind == "fwg":
        c = _focusing(dx, **options)
        c["optical"] = kind
        c["sources"][0]["waveform"] = waveform
        c["detectors"][0]["position"][0] = (c["objects"][0]["start"][0]
            + c["objects"][0]["size"][0] + c["objects"][0]["params"]["focal_cells"])
        return c
    if options:
        raise ValueError("Unknown layer option")
    # One low/high pair on glass, or seven high/low pairs on a matched termination.
    ar = kind == "tff"
    n0, n1, n2, ns, pairs = (1., 1.38, 1.63, 1.5, 1) if ar else (1.45, 2.15, 1.45, 1.45, 7)
    cells = lambda nm: round(nm/dx)
    first, second = cells(1550/(4*n1)), cells(1550/(4*n2))
    lead, ny, wall = cells(1300), max(5, cells(160)), cells(480)
    total = pairs*(first + second)
    nx = total+2*lead
    stack = dict(type=kind, name="AR pair" if ar else "Bragg stack", axis="x", n=n1,
                 start=[lead, 0, 0], size=[total, ny, 1],
                 params=dict(periods=pairs, duty=first/(first+second), exact_layers=1))
    objects = [stack]
    if ar:
        stack["n2"] = n2
        objects.append(dict(type="box", name="Substrate", start=[lead+total, 0, 0],
                            size=[lead, ny, 1], n=ns))
    source = dict(name="Normal", type="line", position=[cells(650), 0, 0],
                  size=[1, ny, 1], polarization="y", wavelength_nm=1550, amplitude=1.,
                  waveform=waveform, profile="plane")
    probes = [dict(name=label, component="Ey", position=[x, ny//2, 0])
              for label, x in zip(("R", "T"), (cells(950), nx-cells(850)))]
    c = _project(kind, dx, [nx,ny,1], wall, objects, source, probes,
                 math.ceil((32000 if ar else 85000)/(.7*dx)), n0)
    c.update(optical=kind, name="Quarter-wave AR coating" if ar else "Bragg reflector")
    return c


def volume_example(kind, dx=10, *, waveform="gaussian", **options):
    """A normal-incidence unit cell with independent Y and Z periodic faces."""
    if kind not in ("tff", "grating"):
        raise ValueError("Expected a multilayer sample")
    c = example(kind, dx, waveform=waveform, **options)
    width = max(5, round(80/dx))
    c["shape"][1:] = [width, width]
    c["name"] += " · 3D periodic"
    for obj in c["objects"]:
        obj["size"][1:] = [width, width]
    c["sources"][0].update(type="plane", size=[1, width, width])
    for probe in c["detectors"]:
        probe["position"][1:] = [width//2, width//2]
    # Preserve the physical acquisition time with the 3D Courant step.
    c["steps"] = math.ceil(c["steps"]*math.sqrt(3/2))
    return c


def check(c):
    kind = c["optical"]
    x,y,z = c["shape"]
    src, objects, probes = c["sources"][0], c["objects"], c["detectors"]
    volume = z > 1
    if (kind not in ("fwg","tff","grating") or volume and (kind == "fwg" or z < 3)
            or y < 3 or not c["pml"] or len(c["sources"]) != 1
            or src["type"] != ("plane" if volume else "line")
            or src["polarization"] != "y" or not src["amplitude"]
            or src["size"][0] != 1 or not objects or objects[0]["type"] != kind
            or objects[0].get("axis", "x") != "x"
            or any(o.get("k") for o in objects) or c.get("background_k")):
        raise ValueError("光学测量要求无损 XY 样品、PML 和单个 Ey 线源 / "
                         "Optical measurement needs a lossless XY sample, PML and one Ey line")
    slab = objects[0]
    a, width = slab["start"][0], slab["size"][0]
    b = a+width
    from .analysis import _det, indices
    for i in range(1 if kind == "fwg" else 2):
        _det(c, i)
    if kind == "fwg":
        if (len(objects) != 1 or not 0 < slab.get("params",{}).get("focal_cells",0) < x-c["pml"]-b
                or not b < probes[0]["position"][0] < x-c["pml"]
                or src["position"][0] >= a or b >= x-c["pml"]-1
                or src.get("profile") != "gaussian"
                or slab["start"][1]*2+slab["size"][1] != y
                or src["position"][1]*2+src["size"][1] != y):
            raise ValueError("请保持光轴居中并保留观察区 / Center the lens and beam and leave room after the lens")
    else:
        if (src.get("profile") != "plane" or any(src["position"][1:]) or src["size"][1:] != [y, z]
                or any(any(o["start"][1:]) or o["size"][1:] != [y, z] for o in objects)
                or len(probes) < 2 or not slab.get("params", {}).get("exact_layers")
                or len(objects) != (2 if kind == "tff" else 1)
                or (kind == "tff" and (objects[1]["type"] != "box" or
                    objects[1]["start"][0]!=b or objects[1]["size"][0]!=x-b))
                or not src["position"][0] < probes[0]["position"][0] < a-1
                or not b < probes[1]["position"][0] < x-c["pml"]):
            raise ValueError("膜系要求横向周期全宽、单一平面激励和样品前后两个探测器 / "
                             "Use full-width periodic layers and source with probes before and after the sample")
    from .materials import _time_step
    if c["steps"]*_time_step(c)*299792458 < 10*src["wavelength_nm"]*1.e-9:
        raise ValueError("光学测量至少需要 10 周期 / Optical measurements require at least 10 cycles")

    check_arrival(c, indices(c))


def check_arrival(c, indices):
    """Require propagating samples and time for the direct wave to arrive.

    For propagation along x the discrete relation is
    sin(kx dx/2) = n dx/(c dt) sin(pi c dt/lambda). The group delay
    follows by differentiation. In a lens use the axial ray as an
    estimate, not as a bound on all oblique or multiply reflected paths.
    """
    from .materials import _time_step
    from .analysis import indices as painted, reference, wavelengths
    src = c["sources"][0]
    plan = c.get("analysis", {})
    focus = plan.get("kind") == "focus" or c.get("optical") == "fwg"
    cw = src["waveform"] == "continuous"
    wavelength = src["wavelength_nm"]
    shortest = (min(wavelength, float(wavelengths(c).min())) if plan else
                wavelength * (.8 if not cw and not focus else 1.))
    start = src["position"][0]
    if focus:
        # The line search for peak intensity extends to the last non-PML cell.
        stop = c["shape"][0] - c["pml"] - 1
        row = plan.get("axis_y", c["shape"][1]//2)
    else:
        stop = c["detectors"][plan.get("transmission", 1)]["position"][0]
        row = 0
    step_nm = _time_step(c) * 299792458e9
    dx = c["spacing_nm"]
    # The group delay increases towards cutoff. Include the shortest
    # requested wavelength, even when the pulse carrier propagates easily.
    theta = np.pi*step_nm/shortest

    def transit(index):
        index = np.asarray(index, dtype=float)
        peak = float(index.max())
        cutoff_nm = np.pi*step_nm/np.arcsin(step_nm/(dx*peak))
        if shortest <= cutoff_nm*(1+1.e-12):
            raise ValueError(f"离散传播截止，最短波长需大于 {cutoff_nm:.5g} nm，请细化网格 / "
                             f"Yee propagation cutoff at {cutoff_nm:.5g} nm, refine the grid")
        path = index[start:stop, row] if index.ndim else np.full(stop-start, peak)
        k = path*dx/step_nm*np.sin(theta)
        return np.sum(path*np.cos(theta)/np.sqrt(1.-k*k)) * dx/step_nm

    ref = painted(reference(c)) if plan.get("reference_keep") else c["background_n"]
    delay = max(transit(indices), transit(ref))
    # CW fits use the last eight periods. A Gaussian is centred four
    # periods after launch; after four more its amplitude is <= 2^-16.
    cycles = wavelength / step_nm
    fit = max(round(8*cycles), 2*round(4*cycles)) if cw else math.ceil(8*cycles)
    required = math.ceil(delay) + fit
    if c["steps"] < required:
        raise ValueError(f"需计入到波时间和末端分析窗，请延长至至少 {required} 步 / "
                         f"Allow transit and the analysis window (at least {required} steps)")


class Monitor:
    """Time-step probes on the optical axis, with staggered H averaged onto E."""
    def __init__(self, c, g):
        self.c, self.g = c, g
        analysis = c.get("analysis", {})
        self.center = analysis.get("axis_y", c["shape"][1]//2)
        self.dt = g.time_step
        self.kind = c.get("optical") or analysis["kind"]
        self.period = c["sources"][0]["wavelength_nm"]*1.e-9/299792458/self.dt
        self.cw = c["sources"][0]["waveform"] == "continuous"
        if self.kind in ("fwg", "focus"):
            if analysis:
                start = analysis["exit_x"]
            else:
                obj = c["objects"][0]
                start = obj["start"][0]+obj["size"][0]
            self.axis = g.E[start:-c["pml"], self.center, 0, 1]
            self.width = g.E[c["detectors"][analysis.get("plane", 0)]["position"][0], c["pml"]:-c["pml"], 0, 1]
            self.signals = [self.axis, self.width]
            self.weights = _phase(c["steps"], self.period, self.cw)
            self.data = [[sig*0., sig*0.] for sig in self.signals]
        else:
            selected = [analysis.get("reflection", 0), analysis.get("transmission", 1)]
            self.ports = [c["detectors"][i]["position"][0] for i in selected]
            self.signals = []
            for i in self.ports:
                self.signals.extend((g.E[i,self.center,z,1:2], g.H[i-1,self.center,z,2:],
                                     g.H[i,self.center,z,2:]))
            size = (c["steps"], 6)
            self.data = (np.empty(size, dtype=g.E.dtype) if isinstance(g.E,np.ndarray)
                         else g.E.new_empty(size))

    def sample(self, q):
        if self.kind in ("fwg", "focus"):
            w = self.weights[q]
            if w:
                for field,(a,b) in zip(self.signals,self.data):
                    a += float(w.real)*field
                    b += float(w.imag)*field
        else:
            for i,signal in enumerate(self.signals):
                self.data[q,i:i+1] = signal

    def finish(self):
        from .worker import host
        if self.kind in ("fwg", "focus"):
            return tuple(np.abs(host(a)+1j*host(b))**2 for a,b in self.data)
        samples = host(self.data).astype(float)
        return np.column_stack((samples[:,0],.5*(samples[:,1]+samples[:,2]),
                                samples[:,3],.5*(samples[:,4]+samples[:,5])))


def _phase(steps, period, cw):
    t = 2*np.pi/period*np.arange(steps)
    if not cw:
        return np.exp(-1j*t)
    n = min(round(8*period), steps)
    phase = np.zeros(steps, complex)
    base = np.column_stack((np.cos(t[-n:]),np.sin(t[-n:]),np.ones(n)))
    fit = np.linalg.pinv(base)
    phase[-n:] = fit[0]-1j*fit[1]
    return phase


def theory(c, wavelength):
    """Normal-incidence characteristic matrix using the actual painted cell thicknesses."""
    wavelength = np.asarray(wavelength, dtype=float)
    if "analysis" in c:
        # Recursive Fresnel composition avoids overflowing a product of
        # transfer matrices in highly reflecting multilayer stopbands.
        from .analysis import indices
        n = indices(c)[:, 0]
        edge = np.r_[0, np.nonzero(np.diff(n))[0]+1, len(n)]
        reflection = np.zeros_like(wavelength, dtype=complex)
        for j in range(len(edge)-2, 0, -1):
            medium, incident = n[edge[j]], n[edge[j]-1]
            phase = 4*np.pi*medium*(edge[j+1]-edge[j])*c["spacing_nm"]/wavelength
            rho = (incident-medium)/(incident+medium)
            propagated = reflection*np.exp(1j*phase)
            reflection = (rho+propagated)/(1+rho*propagated)
        return abs(reflection)**2, np.full_like(wavelength, ((n[0]-n[-1])/(n[0]+n[-1]))**2)
    from .devices import prepare
    obj = c["objects"][0]
    ids = prepare(obj).ravel()
    n0 = c["background_n"]
    ns = c["objects"][1]["n"] if c["optical"] == "tff" else n0
    n = np.array([n0,obj["n"],obj.get("n2",n0)])[ids]
    edge = np.r_[0,np.nonzero(np.diff(n))[0]+1,len(n)]
    a,b,c1,d = 1.,0.,0.,1.
    for i,j in zip(edge,edge[1:]):
        phase = 2*np.pi*n[i]*(j-i)*c["spacing_nm"]/wavelength
        co,si = np.cos(phase),1j*np.sin(phase)
        a,b,c1,d = (a*co+b*si*n[i],a*si/n[i]+b*co,c1*co+d*si*n[i],c1*si/n[i]+d*co)
    left, right = n0*(a+b*ns), c1+d*ns
    return abs((left-right)/(left+right))**2, np.full_like(wavelength,((n0-ns)/(n0+ns))**2)


def _spectrum(c, data, dt, cw):
    center = c["sources"][0]["wavelength_nm"]
    delta = 299792458*dt*1e9
    if "analysis" in c:
        from .analysis import wavelengths as sweep
        wavelengths = sweep(c)
    else:
        wavelengths = center*(np.arange(80,131)/100.) if not cw else np.asarray([float(center)])
    values = []
    for wl in wavelengths:
        phase = _phase(len(data), wl/delta, cw)
        fields = phase.real @ data + 1j*(phase.imag @ data)
        fields[1::2] *= np.exp(-1j*np.pi*delta/wl)
        values.append(fields)
    return wavelengths,np.array(values)


def evaluate(c, sample, blank, dt, *, _compare=True):
    src = c["sources"][0]
    spec = c.get("analysis", {})
    kind = c.get("optical") or spec["kind"]
    result = dict(kind=kind, center_nm=src["wavelength_nm"], waveform=src["waveform"])
    if spec:
        result["reference_keep"] = spec.get("reference_keep", [])
    if kind in ("fwg", "focus"):
        dx = c["spacing_nm"]
        y, line = sample
        base, direct = blank
        scale = np.max(base)
        if not scale > 0 or not np.max(line) > 0:
            raise ValueError("光束尚未到达，请延长时长 / Extend the simulation to reach the focal plane")
        if spec:
            nominal = spec["focus_nm"]
            origin, offset = spec["exit_x"], spec["axis_y"]-c["pml"]
            result["measurement"] = "Ey_squared"
        else:
            nominal = c["objects"][0]["params"]["focal_cells"]*dx
            origin = sum(c["objects"][0][k][0] for k in ("start","size"))
            offset = (len(line)-1)/2
        result.update(x_nm=(np.arange(len(y))*dx).tolist(), intensity=(y/scale).tolist(),
                      reference=(base/scale).tolist(),focus_nm=nominal,
                      peak_nm=int(np.argmax(y))*dx, width_nm=_fwhm(line, dx),
                      reference_width_nm=_fwhm(direct, dx),
                      y_nm=((np.arange(len(line))-offset)*dx).tolist(),
                      transverse=(line/scale).tolist(), transverse_reference=(direct/scale).tolist(),
                      plane_nm=(c["detectors"][spec.get("plane", 0)]["position"][0]-origin)*dx)
    else:
        cw = src["waveform"] == "continuous"
        wl, a = _spectrum(c, sample, dt, cw)
        _, b = _spectrum(c, blank, dt, cw)
        def flux(e,h):
            return .5*np.real(e*h.conj())
        if spec.get("reference_keep"):
            # A retained substrate reflects. Its total reference flux is
            # not the incident power. Resolve the two Yee traveling waves
            # using the local impedance, including spatial H centering.
            from .analysis import indices
            n0 = indices(c)[0, 0]
            k = n0*c["spacing_nm"]/(299792458*dt*1e9)*np.sin(np.pi*299792458*dt*1e9/wl)
            if np.any(k >= 1):
                raise ValueError("参考波不传播 / Reference contains an evanescent frequency")
            adm = n0*np.sqrt(1-k*k)
            inc = adm/8*abs(b[:,0]+b[:,1]/adm)**2
        else:
            inc = flux(b[:,0],b[:,1])
        # Power ratios must be invariant to an overall rescaling of a
        # resolved source. Gate spectral tails relative to the reference.
        keep = inc > max(np.finfo(float).tiny,float(inc.max())*1e-4)
        if not np.any(keep):
            if not _compare and not cw:
                return {"wavelength_nm": []}
            raise ValueError("入射通量不足 / Insufficient incident flux")
        wl,a,b,inc = wl[keep],a[keep],b[keep],inc[keep]
        if spec.get("reference_keep"):
            adm = adm[keep]
            r = adm/8*abs(a[:,0]-a[:,1]/adm)**2/inc
            result["reference_measured_R"] = (adm/8*abs(b[:,0]-b[:,1]/adm)**2/inc).tolist()
        else:
            scattered = a-b
            r = -flux(scattered[:,0],scattered[:,1])/inc
        t = flux(a[:,2],a[:,3])/inc
        ar, bare = theory(c,wl)
        result.update(wavelength_nm=wl.tolist(), R=r.tolist(), T=t.tolist(),
                      theory_R=ar.tolist(), theory_T=(1-ar).tolist(), reference_R=bare.tolist(),
                      closure=(r+t-1).tolist(), max_balance_error=float(np.max(np.abs(r+t-1))))
        if cw and _compare:
            # Compare two disjoint four-cycle fits against the same local
            # reference. A shared time origin cancels in the flux ratios.
            half = round(4*src["wavelength_nm"]/(299792458e9*dt))
            if half >= 3 and 2*half <= min(len(sample), len(blank)):
                pieces = (slice(-2*half, -half), slice(-half, None))
                first, last = (evaluate(c, sample[p], blank[p], dt, _compare=False)
                               for p in pieces)
                delta = max(abs(first[k][0]-last[k][0]) for k in ("R", "T"))
                result["max_window_delta"] = delta
                result["stable"] = max(delta, result["max_balance_error"]) <= .01
        elif not cw and _compare:
            # A broadband pulse has no steady state. Check sensitivity to
            # removing the last fifth, only where both incident spectra
            # support the same wavelengths. Never fill rejected bins.
            end = round(.8 * len(sample))
            previous = evaluate(c, sample[:end], blank[:end], dt, _compare=False)
            common, current_idx, old_idx = np.intersect1d(
                wl, previous["wavelength_nm"], return_indices=True)
            result["stable"] = False
            if common.size:
                delta = max(float(np.max(abs(np.asarray(result[k])[current_idx]
                    - np.asarray(previous[k])[old_idx]))) for k in ("R", "T"))
                result["max_window_delta"] = delta
                result["stable"] = (len(common) == len(wl)
                                     and max(delta, result["max_balance_error"]) <= .01)
    return result


def _fwhm(y, dx=1.):
    """Main-lobe width from the nearest linearly interpolated half-power crossings."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not y.size or not np.all(np.isfinite(y)):
        return None
    peak = int(np.argmax(y))
    level = .5*y[peak]
    if level <= 0:
        return None
    left, right = np.flatnonzero(y[:peak] <= level), np.flatnonzero(y[peak:] <= level)
    if not left.size or not right.size:
        return None
    i, j = left[-1], peak + right[0]
    a = i + (level-y[i])/(y[i+1]-y[i])
    b = j - (level-y[j])/(y[j-1]-y[j])
    return float(dx*(b-a))


def reference(c, progress=None):
    """A simultaneous reference and device grid would double the working set."""
    from .worker import setup
    import gc
    if "analysis" in c:
        from .analysis import reference as retained
        copy = retained(c)
    else:
        copy = deepcopy(c)
        copy["objects"] = []
    g = setup(copy)
    monitor = Monitor(c,g)
    for q in range(c["steps"]):
        g.step()
        monitor.sample(q)
        if progress and q % 256 == 255:
            progress(q+1)
    blank = monitor.finish()
    del monitor,g
    gc.collect()
    return blank

