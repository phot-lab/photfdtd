"""Measure 2D workbench ports with the same material update and grid as the GUI."""
import argparse
import gc
import math
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.fdtd import c as light_speed
from photfdtd.gui import materials
from photfdtd.gui.examples import example
from photfdtd.gui.project import validate
from photfdtd.gui.worker import host, setup, slab_mode


def capture(config, planes):
    """Acquire tangential E/H. Integer indices are +x, (y,) means a -y port."""
    # Finalize previous grids before the next CUDA graph capture.
    gc.collect()
    grid = setup(validate(config)["config"])
    p, ny, steps = config["pml"], config["shape"][1], config["steps"]
    assert config["shape"][2] == 1
    ys = slice(p, ny-p)
    taps, eps, data = [], [], []
    in_plane = config["sources"][0]["polarization"] == "y"
    e_axis, h_axis = (1, 2) if in_plane else (2, 1)
    for x in planes:
        if isinstance(x, tuple):
            y, = x
            xs = slice(p, config["shape"][0]-p)
            index = (xs, y, 0)
            # -Sy = Ex Hz - Ez Hx uses the same signs as +Sx.
            ea, ha = (0, 2) if in_plane else (2, 0)
            lo, hi = grid.H[xs, y-1, 0, ha], grid.H[xs, y, 0, ha]
            other = (grid.E if in_plane else grid.H)[xs, y, 0, 1]
        else:
            ea = e_axis
            index = (x, ys, 0)
            lo, hi = grid.H[x-1, ys, 0, h_axis], grid.H[x, ys, 0, h_axis]
            other = (grid.E if in_plane else grid.H)[x, ys, 0, 0]
        taps.append((grid.E[index + (ea,)], lo, hi, other))
        eps.append(1 / host(grid.inverse_permittivity[index + (ea,)]))
        shape = (3, steps, len(lo))
        data.append(np.empty(shape, grid.E.dtype) if isinstance(grid.E, np.ndarray)
                    else grid.E.new_empty(shape))
    for q in range(steps):
        materials.apply_loss(grid)
        grid.step()
        for record, (ez, left, right, hx) in zip(data, taps):
            record[0, q] = ez
            record[1, q] = (left+right)*.5
            record[2, q] = hx
    data = [host(a) for a in data]
    if any(not np.isfinite(a).all() or not np.any(a) for a in data):
        raise ValueError("Non-finite or empty port record")
    return data, eps, grid.time_step


def phasors(record, dt, wavelength, fraction=1., *, in_plane=False, cycles=None):
    """Sample times for E and H differ by half a step."""
    omega = 2*np.pi*light_speed/wavelength
    if cycles is None:
        steps = round(fraction * record.shape[1])
        phase = np.exp(-1j*omega*dt*np.arange(steps))
        window = record[:, :steps]
    else:
        steps = round(cycles*wavelength/(light_speed*dt))
        if steps > record.shape[1]:
            raise ValueError("Not enough data for the requested harmonic fit")
        angle = omega*dt*np.arange(record.shape[1]-steps, record.shape[1])
        fit = np.linalg.pinv(np.column_stack((np.cos(angle), np.sin(angle), np.ones(steps))))
        phase = fit[0]-1j*fit[1]
        window = record[:, -steps:]
    fields = phase.real @ window + 1j * (phase.imag @ window)
    fields[1:2 if in_plane else 3] *= np.exp(-.5j*omega*dt)
    return fields


def powers(record, epsilon, dx, dt, wavelength, regions, fraction=1., *,
           in_plane=False, average=False, cycles=None):
    et, ht, _ = phasors(record, dt, wavelength, fraction, in_plane=in_plane, cycles=cycles)
    sign = 1 if in_plane else -1
    modes = []
    for reg in regions:
        mode, y = slab_mode(epsilon[reg], dx, dt, wavelength, in_plane=in_plane, average=average)
        weight = epsilon[reg] if in_plane else 1.
        mode /= np.sqrt(mode @ (mode * weight))
        e = et[reg] @ (mode * weight)
        h = ht[reg] @ mode
        modes.append([.5*y*dx*abs((e+s*h/y)/2)**2 for s in (sign, -sign)])
    flux = sign*.5*dx*np.real(et @ ht.conj())
    return np.asarray(modes), flux


def parity(record, in_plane=False, average=False):
    """Mirror about the integer y midline, respecting Yee half-cell locations."""
    def error(a, sign):
        return np.linalg.norm(a - sign*a[:, ::-1]) / max(np.linalg.norm(a), 1e-30)
    if in_plane and average:
        # Geometry samples coincide with Hz. Ex at j=0 lacks a mirror.
        return [float(error(record[0], 1)), float(error(record[1], 1)),
                float(error(record[2, :, 1:], -1))]
    if in_plane:
        return [float(error(record[0, :, :-1], 1)), float(error(record[1, :, :-1], 1)),
                float(error(record[2], -1))]
    return [float(error(record[0], 1)), float(error(record[1], 1)),
            float(error(record[2, :, :-1], -1))]


def paired(kind, config):
    dx = config["spacing_nm"] * 1e-9
    wavelength = config["sources"][0]["wavelength_nm"] * 1e-9
    xin, xout = round(1380e-9/dx), config["detectors"][0]["position"][0]
    reference = deepcopy(config)
    reference.pop("_physical", None)  # the straight reference has different geometry
    strip = next(o for o in reference["objects"] if o["name"] == "Input")
    strip["size"][0] = config["shape"][0]
    reference["objects"] = [strip]
    ref, ref_eps, dt = capture(reference, [xin, xout])
    records, eps, dt = capture(config, [xin, xout])
    if not np.array_equal(ref_eps[0], eps[0]):
        raise ValueError("Mismatched launch cross sections")
    all_y = [slice(None)]
    split = len(config["detectors"]) == 2
    mid = len(eps[0]) // 2
    out = [slice(0, mid), slice(len(eps[0])-mid, None)] if split else all_y
    cw = config["sources"][0]["waveform"] == "continuous"

    def metrics(fraction):
        def measure(data, eps, sections):
            return powers(data, eps, dx, dt, wavelength, sections, fraction,
                          cycles=(10 if fraction == 1. else 5) if cw else None,
                          in_plane=config["sources"][0]["polarization"] == "y",
                          average=config.get("yee_average", False))
        a, _ = measure(ref[0], ref_eps[0], all_y)
        b, flux_ref = measure(ref[1], ref_eps[1], all_y)
        u, _ = measure(records[0], eps[0], all_y)
        v, flux = measure(records[1], eps[1], out)
        through = b[0, 0]/a[0, 0]
        incident = u[0, 0]/a[0, 0]
        t = v[:, 0]/u[0, 0]/through
        return dict(T=t.sum(), ports=t.tolist(), R=u[0, 1]/u[0, 0], incident=incident,
                    reference=through, flux=flux/flux_ref/incident,
                    Rref=a[0, 1]/a[0, 0], reverse=v[:, 1].sum()/u[0, 0],
                    reverse_ref=b[0, 1]/a[0, 0])
    result = metrics(1.)
    result["delta5cycles" if cw else "delta90"] = result["T"] - metrics(.9)["T"]
    if split:
        result["parity"] = parity(records[1], config["sources"][0]["polarization"] == "y",
                                  config.get("yee_average", False))
        result["imbalance"] = abs(np.diff(result["ports"])[0]) / result["T"]
    return result


def routed(kind, config):
    """Launch and project isolated guide fundamentals at the detector apertures."""
    dx = config["spacing_nm"] * 1e-9
    src = config["sources"][0]
    p = config["pml"]
    wavelength = src["wavelength_nm"] * 1e-9
    xin, xout = round(1380e-9/dx), config["shape"][0] - round(660e-9/dx)
    reference = deepcopy(config)
    leads = [o for o in reference["objects"] if o["start"][0] == 0]
    for strip in leads:
        strip["size"][0] = config["shape"][0]
    reference["objects"] = leads
    ref, ref_eps, dt = capture(reference, [xin, xout])
    planes = [xin]

    def aperture(item, axis):
        a = item["position"][axis] - p
        return slice(a, a + item["size"][axis])

    launch_windows = [aperture(s, 1) for s in config["sources"]]
    sections = []
    for det in config["detectors"]:
        if kind == "arc":
            planes.append((det["position"][1],))
            sections.append(aperture(det, 0))
        else:
            planes.append(det["position"][0])
            sections.append(aperture(det, 1))
    unique = list(dict.fromkeys(planes))
    records, eps, dt = capture(config, unique)
    if not np.array_equal(ref_eps[0], eps[0]):
        raise ValueError("Mismatched input")

    def metrics(fraction):
        def project(a, profile, window):
            return powers(a, profile, dx, dt, wavelength, [window], fraction,
                          in_plane=src["polarization"] == "y",
                          average=config.get("yee_average", False))[0][0]
        def incoming(record, epsilon):
            return sum(project(record, epsilon, w) for w in launch_windows)
        a, b = [incoming(a, e) for a, e in zip(ref, ref_eps)]
        u = incoming(records[0], eps[0])
        v = []
        for plane, window in zip(planes[1:], sections):
            idx = unique.index(plane)
            fwd, rev = project(records[idx], eps[idx], window)
            v.append(rev if kind == "ring" and plane < xin else fwd)
        t = np.array(v) / u[0] * a[0] / b[0]
        return dict(T=t.sum(), ports=t.tolist(), R=u[1]/u[0], incident=u[0]/a[0], reference=b[0]/a[0])

    result = metrics(1.)
    result["delta90"] = result["T"] - metrics(.9)["T"]
    return result


def illumination(kind, config):
    """Spectral net forward flux and backward scattered flux against a blank background."""
    dx = config["spacing_nm"] * 1e-9
    in_plane = config["sources"][0]["polarization"] == "y"
    sign = 1 if in_plane else -1
    planes = [round(1380e-9/dx), config["detectors"][0]["position"][0]]
    sweep = []
    if kind == "fwg":
        obj = config["objects"][0]
        edge = obj["start"][0]+obj["size"][0]
        for offset in range(300, 2401, 300):
            x = edge+round(offset*1e-9/dx)
            if x < config["shape"][0]-config["pml"]:
                planes.append(x)
                sweep.append(offset)
    ref, _, dt = capture(dict(config, objects=[]), planes)
    records, _, dt = capture(config, planes)

    def metrics(wavelength, fraction=1.):
        def fields(pair):
            return [phasors(r, dt, wavelength, fraction, in_plane=in_plane)[:2] for r in pair[:2]]
        def density(pair):
            e, h = pair
            return sign*.5*dx*np.real(e*h.conj())
        def width(pair):
            w = np.maximum(0, density(pair))
            y = np.arange(len(w), dtype=float)
            y -= y @ w / w.sum()
            return dx*1e9*np.sqrt(y**2 @ w / w.sum())
        a, b = fields(ref)
        u, v = fields(records)
        return dict(T=density(v).sum()/density(b).sum(),
                    R=-density(u-a).sum()/density(a).sum(),
                    width_nm=width(v), blank_width_nm=width(b))
    result = metrics(1550e-9)
    if kind in ("box", "tff", "grating", "fwg"):
        result["spectral"] = [
            dict(wavelength_nm=nm, **metrics(nm*1e-9)) for nm in range(1350, 1801, 25)
        ]
    result["delta90"] = result["T"] - metrics(1550e-9, .9)["T"]
    result["T1400"] = metrics(1400e-9)["T"]
    result["T1700"] = metrics(1700e-9)["T"]
    if sweep:
        result["focus"] = []
        for offset, r, u in zip(sweep, ref[2:], records[2:]):
            def spot(record):
                e, h, _ = phasors(record, dt, 1550e-9, in_plane=in_plane)
                # Positive axial flux for spot geometry. Exclude backflow.
                f = np.maximum(sign*np.real(e*h.conj()), 0.)
                center = len(f)//2
                y = (np.arange(len(f)) - center)*dx*1e9
                w = np.sqrt(((y - (y @ f)/f.sum())**2 @ f)/f.sum())
                peak = int(f.argmax())
                left = right = peak
                while left > 0 and f[left-1] >= .5*f[peak]:
                    left -= 1
                while right+1 < len(f) and f[right+1] >= .5*f[peak]:
                    right += 1
                return dict(center=f[center], rms_nm=w, width_nm=(right-left+1)*dx*1e9,
                            peak_nm=y[peak])
            blank, device = spot(r), spot(u)
            result["focus"].append(dict(offset_nm=offset, gain=device["center"]/blank["center"],
                                        device=device, blank=blank))
    return result


def launch(config):
    """Inspect the launch eigenpair from setup without advancing the grid."""
    from unittest.mock import patch
    from photfdtd import fdtd
    from photfdtd.gui import _vector_port, devices
    gc.collect()
    c = validate(config)["config"]
    src, obj = c["sources"][0], c["objects"][0]
    if src["type"] != "plane" or src["profile"] != "mode" or src["size"][0] != 1:
        raise ValueError("Expected a 3D guided launch normal to x")
    fdtd.set_backend("numpy")
    labels = devices.mask_for(obj)
    if labels is None:
        labels = np.ones(obj["size"], dtype=np.uint8)
    offset = np.subtract(obj["start"], src["position"])
    i, y, z = offset
    core = np.zeros(src["size"][1:], dtype=bool)
    core[y:y+labels.shape[1], z:z+labels.shape[2]] = labels[-i] == 1
    mode = _vector_port.vector_mode
    result = {}

    def inspect(epsilon, dx, dt, wavelength, preferred):
        e, h, b = mode(epsilon, dx, dt, wavelength, preferred)
        intensity = np.abs(e[..., :2])**2
        flux = (e[..., 0]*h[..., 1].conj() - e[..., 1]*h[..., 0].conj()).real
        weight = epsilon[..., :2] if epsilon.ndim == 3 else epsilon[..., None]
        energy = (intensity*weight).sum(axis=-1)
        edge = np.zeros_like(core)
        edge[[0, -1], :] = edge[:, [0, -1]] = True
        result.update(neff=np.arcsin(.5*b)*wavelength/(np.pi*dx),
                      Ey=intensity[..., 0].sum()/intensity.sum(),
                      edge=energy[edge].sum()/energy.sum(),
                      pcore=flux[core].sum()/flux.sum())
        return e, h, b

    with patch.object(_vector_port, "vector_mode", inspect):
        setup(c)
    if not result:
        raise ValueError("The model did not launch a vector mode")
    return result


def volume(kind, config):
    """Pulse energy crossing each full non-PML section, per output aperture."""
    from scipy.ndimage import label
    from photfdtd import fdtd
    from photfdtd.gui import devices
    gc.collect()
    fdtd.set_backend("numpy")
    obj = config["objects"][0]
    core = devices.mask_for(obj)
    grid = setup(validate(config)["config"])
    p, steps = config["pml"], config["steps"]
    xin = config["sources"][0]["position"][0]+4
    xout = config["detectors"][0]["position"][0]
    ys = zs = slice(p, -p)
    # On a Yee mesh Ey and Hz share y,z staggering, as do Ez and Hy.
    view = slice(xin, xout+1, xout-xin)
    left = slice(xin-1, xout, xout-xin)
    e = grid.E[view, ys, zs, 1:]
    hl, hr = grid.H[left, ys, zs, 1:], grid.H[view, ys, zs, 1:]
    energy = e[..., 0]*0.
    previous = hl*0.
    src = config["sources"][0]
    guided = src["profile"] == "mode"
    if guided:
        # Accumulate only two complex transverse planes, even for long jobs.
        # Separate real and imaginary arrays work with both numpy and torch.
        er, ei, hr_, hi = [e*0. for _ in range(4)]
        wavelength = src["wavelength_nm"]*1e-9
        omega = 2*np.pi*light_speed*grid.time_step/wavelength
    for q in range(steps):
        materials.apply_loss(grid)
        grid.step()
        now = .5*(hl+hr)
        if guided:
            er += e*math.cos(q*omega)
            ei -= e*math.sin(q*omega)
            hr_ += now*math.cos((q+.5)*omega)
            hi -= now*math.sin((q+.5)*omega)
        h = .5*(previous+now)
        energy += e[..., 0]*h[..., 1] - e[..., 1]*h[..., 0]
        previous = now
        if q+1 == round(.9*steps):
            partial = host(energy).copy()
    incoming, outgoing = host(energy)
    if not np.isfinite(outgoing).all() or incoming.sum() <= 0 or outgoing.sum() <= 0:
        raise ValueError("Check flux through volume")
    permittivity = 1/host(grid.inverse_permittivity_region((view, ys, zs)))
    if config.get("yee_average", False):
        permittivity = permittivity[..., [1, 2, 0]]  # local (u,v,a) = (y,z,x)
    else:
        permittivity = permittivity[..., 0]
    mask = np.zeros(outgoing.shape, dtype=bool)
    x, y, z = obj["start"]
    _, height, depth = obj["size"]
    mask[y-p:y-p+height, z-p:z-p+depth] = core[xout-x] == 1
    if kind == "hc_arf":
        # Largest inscribed disk in the central hollow region.
        y, z = np.indices(mask.shape)
        r2 = (y - len(y)//2)**2 + (z - len(z)//2)**2
        mask = r2 < np.min(r2[mask])
    regions, count = label(mask)
    shares = [outgoing[regions == i].sum()/outgoing.sum() for i in range(1, count+1)]
    full = outgoing.sum()/incoming.sum()
    result = dict(net=full, delta90=full-partial[1].sum()/partial[0].sum(),
                  cores=shares, core_fraction=sum(shares))
    if guided:
        from photfdtd.gui._vector_port import vector_mode
        electric, magnetic = host(er)+1j*host(ei), host(hr_)+1j*host(hi)
        # Use the exact launch window at both x sections. The output is a
        # local eigenmode, not the incident profile translated along x.
        start = [i-p for i in src["position"][1:]]
        rect = tuple(slice(i, i+n) for i, n in zip(start, src["size"][1:]))
        dx = config["spacing_nm"]*1e-9

        def cross(a, b):
            return np.sum(a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0])

        def project(epsilon, field, magnetic):
            mode, dual, b = vector_mode(epsilon, dx, grid.time_step, wavelength,
                                        int(src["polarization"] == "z"))
            norm = cross(mode, dual.conj()).real
            centered = np.sqrt(1.-.25*b*b)
            ce = cross(field, dual.conj())/norm
            ch = cross(mode.conj(), magnetic)/(norm*centered)
            forward = norm*centered*abs((ce+ch)/2)**2
            reverse = norm*centered*abs((ce-ch)/2)**2
            et = mode[..., :2]
            overlap = abs(np.vdot(et, field))/(np.linalg.norm(et)*np.linalg.norm(field))
            return dict(forward=forward, reverse=reverse, overlap=overlap,
                        flux=cross(field, magnetic.conj()).real,
                        neff=np.arcsin(.5*b)*wavelength/(np.pi*dx))

        a, b = [project(eps_[rect], f[rect], h[rect])
                for eps_, f, h in zip(permittivity, electric, magnetic)]
        result.update(modal_T=b["forward"]/a["forward"], modal_R=a["reverse"]/a["forward"],
                      reverse_out=b["reverse"]/b["forward"], overlap=[a["overlap"], b["overlap"]],
                      neff=[a["neff"], b["neff"]], net1550=b["flux"]/a["flux"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend")
    parser.add_argument("--launch", action="store_true", help="Inspect x-normal 3D guided source profiles")
    parser.add_argument("--dx", type=float, default=None)
    parser.add_argument("--options", type=json.loads, default={})
    parser.add_argument("--vary", action="append", default=[], metavar="NAME=VALUES",
                        help="Example keyword and comma-separated JSON values. Repeat for multiple axes.")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--flare", action="store_true")
    parser.add_argument("--bend", action="store_true")
    parser.add_argument("--pitch", action="store_true")
    parser.add_argument("--coupling", action="store_true")
    parser.add_argument("--lengths", help="Comma-separated device lengths (nm) for each specified kind")
    parser.add_argument("--flares", help="Comma-separated end widths (nm) for each specified kind")
    parser.add_argument("--pitch-nm", type=int)
    parser.add_argument("--ratios", help="Comma-separated taper ratios for each specified kind")
    parser.add_argument("--lattices", help="List of lattice constants (nm) for W1 waveguides")
    parser.add_argument("--no-defect", action="store_true", help="Restore the deleted W1 row")
    parser.add_argument("--radius-nm", type=int)
    parser.add_argument("--radii", help="Comma-separated hole radii (nm)")
    parser.add_argument("--transitions", help="Comma-separated W1 transition lengths (nm)")
    parser.add_argument("--periods", type=int)
    parser.add_argument("--focus-nm", type=int)
    parser.add_argument("--horn-nm", type=int)
    parser.add_argument("--guide-n", type=float)
    parser.add_argument("--port-nm", type=int)
    parser.add_argument("--profiles", help="Comma-separated focus:pitch:flare lengths in nm")
    parser.add_argument("--arm-index", type=float, help="MZI arm index over a 2.01 µm straight")
    parser.add_argument("--phase-step", type=float, help="Relative phase increment in degrees across the input array")
    parser.add_argument("--polarization", choices=("y", "z"))
    parser.add_argument("--direction", type=int, choices=(0, 1))
    parser.add_argument("kinds", nargs="+")
    args = parser.parse_args()
    jobs = [(kind, args.options) for kind in args.kinds]
    if args.lengths:
        jobs = [(kind, dict(args.options, length_nm=int(n))) for kind in args.kinds
                for n in args.lengths.split(",")]
    if args.flares:
        jobs = [(kind, dict(options, flare_nm=int(n))) for kind, options in jobs
                for n in args.flares.split(",")]
    if args.pitch_nm:
        jobs = [(kind, dict(options, pitch_nm=args.pitch_nm)) for kind, options in jobs]
    if args.ratios:
        jobs = [(kind, dict(options, taper_ratio=float(n))) for kind, options in jobs
                for n in args.ratios.split(",")]
    if args.profiles:
        jobs = [(kind, dict(options, focus_nm=f, pitch_nm=p, flare_nm=w))
                for f,p,w in (map(int, row.split(":")) for row in args.profiles.split(","))
                for kind, options in jobs]
    if args.lattices:
        jobs = [(kind, dict(options, lattice_nm=int(n))) for kind, options in jobs
                for n in args.lattices.split(",")]
    for axis in args.vary:
        name, values = axis.split("=", 1)
        jobs = [(kind, dict(options, **{name: json.loads(value)})) for kind, options in jobs
                for value in values.split(",")]
    for name, values in (("radius_nm", args.radii), ("transition_nm", args.transitions)):
        if values:
            jobs = [(kind, dict(options, **{name: int(n)})) for kind, options in jobs
                    for n in values.split(",")]
    for _, options in jobs:
        if args.focus_nm is not None:
            options["focus_nm"] = args.focus_nm
        if args.horn_nm is not None:
            options["horn_nm"] = args.horn_nm
        if args.guide_n is not None:
            options["guide_n"] = args.guide_n
        if args.port_nm is not None:
            options["port_nm"] = args.port_nm
        if args.no_defect:
            options["defect"] = False
        if args.radius_nm is not None:
            options["radius_nm"] = args.radius_nm
        if args.periods is not None:
            options["periods"] = args.periods
    if args.sweep:
        jobs = ([("mmi", dict(length_nm=n)) for n in range(5400, 7000, 300)]
                + [("ysplitter", dict(flare_nm=n)) for n in (510, 600, 690, 870, 960)])
    if args.flare:
        jobs = [("mmi", dict(length_nm=5700, flare_nm=n, taper_nm=t, pitch_nm=1200))
                for t in (1200, 1800) for n in (780, 840, 900, 960)]
    if args.bend:
        jobs.extend(("sbend", dict(length_nm=n)) for n in (6000, 6600, 7800, 8400, 9000))
    if args.pitch:
        jobs = [("mmi", dict(options, pitch_nm=n)) for _, options in jobs
                for n in ((1140, 1200, 1260, 1380) if args.lengths else (1140, 1260, 1320, 1380))]
    if args.coupling:
        jobs = ([("mmi", {})]
                + [(kind, dict(flare_nm=n)) for n in (1110, 1020)
                   for kind in ("awg_input", "awg_output")]
                + [("ring", dict(gap_nm=n)) for n in (60, 90, 120)])
    for kind, options in jobs:
        if args.polarization:
            options = dict(options, polarization=args.polarization)
        if args.launch and kind == "default":
            from photfdtd.gui.project import DEFAULT
            config = deepcopy(DEFAULT)
        else:
            options.setdefault("waveform", "gaussian")
            config = example(kind, spacing_nm=args.dx, **options)
        if args.arm_index is not None:
            if kind != "mzi":
                raise ValueError("Arm scans require an MZI")
            width = config["objects"][0]["params"]["port_cells"]
            length = round(2010/config["spacing_nm"])
            y = config["objects"][0]["start"][1]
            section = dict(type="waveguide", name="Phase section",
                           start=[(config["shape"][0]-length)//2, y, 0],
                           size=[length,width,1], n=args.arm_index)
            match = next((o for o in config["objects"] if o["start"] == section["start"]
                          and o["size"] == section["size"]), None)
            if match is None:
                config["objects"].append(section)
            else:
                match["n"] = args.arm_index
            options = dict(options, arm_index=args.arm_index)
        if args.phase_step is not None:
            if kind != "awg_output":
                raise ValueError("Phase scans require an output star")
            src = config["sources"][0]
            arms = [o for o in config["objects"] if o["start"][0] == 0]
            config["sources"] = []
            for i, arm in enumerate(arms):
                source = deepcopy(src)
                source["name"] = f"Feed {i}"
                source["position"][1] = arm["start"][1]+arm["size"][1]//2-source["size"][1]//2
                source["amplitude"] /= len(arms)**.5
                source["phase_deg"] = args.phase_step*(i-len(arms)//2)
                config["sources"].append(source)
            options = dict(options, phase_step=args.phase_step)
        if kind == "sbend":
            # Mesh study uses the same broadband pulse at all resolutions.
            # source_balance.py measures the default CW with a harmonic fit.
            config["sources"][0]["waveform"] = "gaussian"
        if args.direction is not None:
            config["sources"][0]["direction"] = args.direction
        if args.backend:
            config["backend"] = args.backend
        if args.launch:
            res = launch(config)
        elif kind in ("sbend", "taper", "ysplitter", "mmi"):
            res = paired(kind, config)
        elif config["shape"][2] != 1:
            res = volume(kind, config)
        elif config["sources"][0]["profile"] == "mode":
            res = routed(kind, config)
        else:
            res = illumination(kind, config)
        print(json.dumps(dict(kind=kind, dx=config["spacing_nm"], options=options, backend=config["backend"],
                              polarization=config["sources"][0]["polarization"],
                              yee_average=config.get("yee_average", False),
                              shape=config["shape"], steps=config["steps"], **res), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
