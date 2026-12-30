"""Self-contained workbench projects. All design lengths here are in nm.

The planar examples use a scalar two-dimensional effective-index model at
1550 nm. They describe in-plane design studies, not calibrated 3D loss.
"""
import math

from .devices import BY_TYPE
from .soi import SOI


# Explicit inclusion. New and legacy experimental components are available
# for manual modelling and validation but never silently enter the release.
QUALIFIED = frozenset({
    "waveguide", "box", "sbend", "taper", "ysplitter", "arc", "directional_coupler",
    "mmi", "mzi", "ring", "circle", "fiber", "ellipsoid", "cone", "tff", "grating", "fwg",
})

_CORE = 2.80
_CLAD = 1.444
# Length of the bend, taper, splitter, or multimode region. For MMI
# transition lengths are external to the multimode region.
_DESIGN = {
    "sbend": (8400, 0, 0),
    "taper": (3600, 0, 0),
    "ysplitter": (7500, 1800, 510),
    "mmi": (5100, 1800, 960),
}


def _wave(name, x, center, length, width, n=_CORE):
    return dict(type="waveguide", name=name, start=[x, center - width // 2, 0],
                size=[length, width, 1], n=n)


def _line(name, x, y, half, source=False, mode=True):
    item = dict(name=name, type="line", position=[x, y - half, 0], size=[1, 2 * half + 1, 1])
    if source:
        item.update(polarization="y", wavelength_nm=1550, amplitude=1., waveform="gaussian",
                    profile="mode" if mode else "gaussian")
        if mode:
            item["direction"] = 1
    else:
        item["component"] = "Ey"
    return item


def _project(kind, dx, shape, pml, objects, source, detectors, steps, background=_CLAD):
    model = ("2D XY" if kind == "box" else "2D EIM") if shape[2] == 1 else "3D"
    return dict(name=f"{BY_TYPE[kind]['label_en']} · {model}", backend="numpy", spacing_nm=dx,
                shape=shape, pml=pml, schema_version=2, steps=steps, background_n=background,
                objects=objects, sources=[source], detectors=detectors)


def _ports(kind, dx, length_nm=None, taper_nm=None, flare_nm=None, pitch_nm=None):
    nominal, transition, flare = _DESIGN[kind]
    cells = lambda nm: round(nm / dx)
    odd = lambda nm: 2 * round((nm / dx - 1) / 2) + 1
    pml, lead = cells(360), cells(1800)
    port = odd(450)
    transition = cells(transition if taper_nm is None else taper_nm)
    length = cells(nominal if length_nm is None else length_nm)
    nx = 2 * lead + length + (2 * transition if kind == "mmi" else 0)
    mid = cells(3120)
    ny = 2 * mid + 1
    source_y, out, output_width = mid, [mid], port
    params = dict(port_cells=port)
    if kind == "sbend":
        offset = cells(900)
        source_y, out = mid - offset, [mid + offset]
        width = 2 * offset + port
    elif kind == "taper":
        width = output_width = odd(870)
    else:
        params.update(transition_cells=transition,
                      flare_cells=cells(flare if flare_nm is None else flare_nm))
        pitch = cells((pitch_nm or (2400 if kind == "ysplitter" else 1200)) / 2)
        out = [mid - pitch, mid + pitch]
        if kind == "mmi":
            # Odd width puts the symmetry plane on an actual grid sample.
            params.update(inputs=1, outputs=2, pitch_cells=2*pitch)
            width = 4 * cells(600) + 1
        else:
            width = 2 * pitch + port
    body = dict(type=kind, name=BY_TYPE[kind]["label_en"], axis="x", n=_CORE,
                start=[lead, mid - width // 2, 0], size=[nx - 2 * lead, width, 1], params=params)
    objects = [body, _wave("Input", 0, source_y, lead, port)]
    probes = []
    extent = cells(1020)
    if len(out) == 2:
        extent = min(extent, pitch - 1)
    for i, y in enumerate(out, 1):
        objects.append(_wave(f"Output {i}", nx - lead, y, lead, output_width))
        probes.append(_line(f"D{i}", nx - cells(660), y, extent))
    source = _line("Mode 0", cells(600), source_y, cells(1440), source=True)
    steps = math.ceil((3.4 * (nx - 2 * cells(600)) + 11 * 1550 / dx) / .7)
    return _project(kind, dx, [nx, ny, 1], pml, objects, source, probes, steps)


_VOLUMES = {"circle", "ellipsoid", "fiber", "cone", "lantern_3mode", "lantern_6mode", "hc_arf"}


def _volume(kind, dx, length_nm=None, taper_ratio=None):
    # Short 3D propagation snapshots; optional longer draw for lanterns.
    lantern = kind.startswith("lantern_")
    scale = 80 if lantern or kind == "hc_arf" else 60
    unit = scale / dx
    cells = lambda n: max(1, round(n * unit))
    nx, center, pml = cells(80), cells(42), cells(8)
    r = cells(28)
    if lantern or kind == "cone":
        nominal = 24000 if kind == "lantern_3mode" else 12000
        nx = round((length_nm or nominal) / dx)
    if lantern:
        center, r = cells(47), cells(33)
    n = 1.57 if kind == "fiber" else 1.65
    background = _CLAD
    if kind == "hc_arf":
        n, background = _CLAD, 1.
    obj = dict(name=BY_TYPE[kind]["label_en"], type=kind, axis="x", n=n,
               start=[0, center - r, center - r], size=[nx, 2*r + 1, 2*r + 1])
    if BY_TYPE[kind]["secondary"]:
        obj["n2"] = _CLAD
        background = 1.40
    if kind == "cone":
        obj["params"] = dict(ratio=.48, lead_cells=cells(20), tail_cells=cells(20))
    if kind in ("circle", "ellipsoid", "fiber", "cone"):
        obj.setdefault("params", {})["centered"] = 1
    # The lossless full-vector solve selects a bound supermode on the
    # complete cross section. In an antiresonant hollow core, a bound
    # eigenvector belongs to the glass wall, not to the leaky air mode.
    guided = kind != "hc_arf"
    half = center - pml - 1 if guided else cells(17)
    if lantern:
        obj["n"], background = 1.62, 1.30
        if taper_ratio is None:
            taper_ratio = .46 if kind == "lantern_3mode" else .66
        obj["params"] = dict(core=.20, taper_ratio=taper_ratio)
        r = cells(26)
    source = dict(type="plane", name="Vector mode" if guided else "Air-core beam",
                  position=[cells(13), center - half, center - half],
                  size=[1, 2*half + 1, 2*half + 1], polarization="y", wavelength_nm=1550,
                  amplitude=1., waveform="gaussian", profile="mode" if guided else "gaussian")
    probe = dict(type="block", name="Output", position=[nx - cells(14), center - r, center - r],
                 size=[1, 2*r + 1, 2*r + 1], component="Ey")
    steps = math.ceil((1.9 * (nx - cells(27)) + 10 * 1550 / dx) / .57)
    return _project(kind, dx, [nx, 2*center + 1, 2*center + 1], pml, [obj], source, [probe],
                    steps, background)


def _coupled(kind, dx, gap_nm=150, flare_nm=None, focus_nm=None, horn_nm=3600,
             pitch_nm=1440, feed_nm=None, guide_n=_CORE, port_nm=450, arm_index=_CORE,
             straight_nm=0, radius_nm=None):
    cells = lambda nm: round(nm / dx)
    port = 2 * round((port_nm / dx - 1) / 2) + 1
    pml, lead = cells(360), cells(1800)
    params = dict(port_cells=port)
    pitch = 2 * cells(600)
    source_y = 0
    if kind in ("directional_coupler", "mzi"):
        pitch = cells(900)
        params.update(transition_cells=cells(4500), gap_cells=cells(gap_nm))
        length = cells(12000 if kind == "directional_coupler" else 26100)
        incoming = outgoing = [-pitch, pitch]
        width = 2 * pitch + port
    elif kind == "ring":
        params["gap_cells"] = cells(gap_nm)
        if straight_nm:
            params["straight_cells"] = cells(straight_nm)
        pitch = cells(3300) if radius_nm is None else cells(radius_nm)+port+params["gap_cells"]
        length = 2*(pitch + cells(300)) + params.get("straight_cells", 0)
        incoming = outgoing = [-pitch, pitch]
        width = 2 * pitch + port
    elif kind in ("awg_input", "awg_output"):
        if focus_nm is None:
            length = cells(10800)
        else:
            pitch = cells(pitch_nm)
            params["horn_cells"] = cells(horn_nm)
            if feed_nm is not None:
                params["feed_cells"] = cells(feed_nm)
            length = cells(focus_nm) + 2*params["horn_cells"]
            if flare_nm is None:
                flare_nm = 960
        width = 5 * pitch + 1
        params["channels"] = 5
        params["flare_cells"] = cells(1110 if flare_nm is None else flare_nm)
        array = [i * pitch for i in range(-2, 3)]
        incoming, outgoing = [0], array
        if kind == "awg_output":
            params["outputs"] = 3
            incoming, outgoing = array, [-pitch, 0, pitch]
        source_y = len(incoming) // 2
    else:
        # Quarter turn from +x to -y.
        length = width = cells(4200)
        params["angle"] = 90
        incoming, outgoing = [width - port // 2 - 1], []
    arc = kind == "arc"
    start = lead
    center = start + width // 2
    nx, ny = length + 2 * lead, width + 2 * start
    if arc:
        center = start
    body = dict(type=kind, name=BY_TYPE[kind]["label_en"], axis="x", n=_CORE,
                start=[lead, start, 0], size=[length, width, 1], params=params)
    objects = [body]
    for i, y in enumerate(incoming, 1):
        objects.append(_wave(f"Input {i}", 0, center + y, lead, port))
    probes = []
    for i, y in enumerate(outgoing, 1):
        objects.append(_wave(f"Output {i}", lead + length, center + y, lead, port))
        left = kind == "ring" and i == 2
        extent = cells(540 if kind.startswith("awg") else 900)
        probes.append(_line("Drop" if left else f"D{i}", cells(660) if left else nx - cells(660),
                            center + y, extent))
    if arc:
        xc = lead + length - 1 - port // 2
        objects.append(dict(type="waveguide", name="Output", n=_CORE, start=[xc - port//2, 0, 0],
                            size=[port, lead, 1]))
        probe = _line("D1", cells(660), xc, cells(900))
        for key in ("position", "size"):
            probe[key][:2] = probe[key][:2][::-1]
        probe["component"] = "Ex"  # Transverse to the outgoing −y branch.
        probes.append(probe)
    if kind == "mzi":
        # The straight portions between the directional couplers span
        # 8% of the body. Expose a real, editable segment on the lower arm.
        phase = cells(2010)
        objects.append(_wave("Phase section", (nx-phase)//2, center-pitch, phase, port, arm_index))
    if kind in ("awg_input", "awg_output"):
        for obj in objects:
            obj["n"] = guide_n
        extent = min(cells(1500), (pitch - 1)//2) if focus_nm is not None else cells(540)
        for det, y in zip(probes, outgoing):
            det["size"][1] = 2*extent+1
            det["position"][1] = center + y - extent
    launch = extent if kind == "awg_output" else cells(1200)
    source = _line("Mode 0", cells(600), center + incoming[source_y], launch, source=True)
    path = (nx - 2 * cells(600)) * (2.1 if arc else 1.)
    if kind == "ring":
        # Allow the launch pulse to reach both buses and complete two round trips.
        path += 4 * (math.pi * (pitch - port - params["gap_cells"]) + params.get("straight_cells", 0))
    steps = math.ceil((3.4 * path + 11 * 1550 / dx) / .7)
    if kind == "mzi" or focus_nm is not None:
        steps = math.ceil(1.25 * steps)
    return _project(kind, dx, [nx, ny, 1], pml, objects, source, probes, steps)


def star_experiment(kind):
    """Standalone, unqualified star. No delay array or AWG spectrum."""
    if kind not in ("awg_input", "awg_output"):
        raise ValueError("Select awg_input or awg_output")
    p = example(kind, focus_nm=7200, horn_nm=4200, pitch_nm=2100,
                flare_nm=1380, guide_n=1.70, port_nm=750)
    p["name"] += " · Experimental"
    return p


def _phc(dx, lattice_nm=450, radius_nm=135, rows=4, periods=18, defect=True,
         transition_nm=420, aperture_nm=450, time_factor=1.5):
    """In-plane W1 guide in a dielectric slab with cladding-filled holes."""
    cells = lambda nm: round(nm / dx)
    pitch = cells(lattice_nm)
    port = 2 * round((450/dx - 1)/2) + 1
    lead, buffer = cells(1800), cells(transition_nm)
    half = math.ceil((rows+.6)*pitch*math.sqrt(3.)/2)
    mid = half + cells(1560)
    length = periods*pitch+2*buffer
    nx = length + 2*lead
    obj = dict(type="phc_waveguide", axis="x", name="W1" if defect else "Crystal",
               start=[lead, mid-half, 0], size=[length, 2*half+1, 1], n=_CORE,
               params=dict(pitch_cells=pitch, radius_cells=radius_nm/dx,
                           rows=rows, defect=int(defect), port_cells=port,
                           transition_cells=buffer, aperture_cells=2*round((aperture_nm/dx-1)/2)+1))
    objects = [obj, _wave("Input", 0, mid, lead, port), _wave("Output", nx-lead, mid, lead, port)]
    src = _line("Mode 0", cells(600), mid, cells(1200), source=True)
    det = _line("D1", nx-cells(660), mid, cells(1020))
    steps = math.ceil(time_factor*(6*(nx-2*cells(600)) + 16*1550/dx) / .7)
    c = _project("phc_waveguide", dx, [nx, 2*mid+1, 1], cells(360), objects, src, [det], steps)
    c["yee_average"] = True
    return c


CONTROLS = frozenset({"phc_w1", "phc_w0"})


def dimensions(kind):
    """Available spatial dimensions, with the original project first."""
    if kind in _VOLUMES or kind in SOI:
        return [3]
    if kind in QUALIFIED or kind in CONTROLS or kind == "phc_waveguide":
        return [2, 3]
    return [2]


def control(kind, *, capture=False, dimension=None):
    """Paired defect and filled-crystal validation, separate from low-loss designs."""
    if kind not in CONTROLS:
        raise ValueError("Select phc_w1 or phc_w0")
    cfg = example("phc_waveguide", defect=kind == "phc_w1", capture=capture, dimension=dimension)
    cfg["name"] = ("3D PhC slab · " if dimension == 3 else "2D EIM PhC · ") + (
        "W1 line-defect guide" if kind == "phc_w1" else "W0 blocking control")
    return cfg


def _focusing(dx, focus_nm=1500):
    # The material phase delay spans one full 2π period across the relief.
    cells = lambda nm: round(nm / dx)
    mid, left = cells(4380), cells(1800)
    length = cells(1550 / (_CORE - _CLAD))
    width = 2 * cells(3540) + 1
    nx = left + length + cells(4200)
    obj = dict(name="Fresnel grating", type="fwg", axis="x", n=_CORE,
               start=[left, mid - width // 2, 0], size=[length, width, 1],
               params=dict(focal_cells=cells(focus_nm), wavelength_cells=1550 / (_CLAD * dx)))
    src = _line("Beam", cells(600), mid, cells(3150), source=True, mode=False)
    probe = _line("Focus", left + length + cells(1500), mid, cells(3150))
    steps = math.ceil((2.2 * nx + 11 * 1550 / dx) / .7)
    return _project("fwg", dx, [nx, 2 * mid + 1, 1], cells(360), [obj], src, [probe], steps)


def _other(kind, dx):
    cells = lambda nm: round(nm / dx)
    pml, lead, mid = cells(360), cells(1800), cells(2700)
    ny = 2 * mid + 1
    port = 2 * round((450 / dx - 1) / 2) + 1
    background, waveguide = _CLAD, kind == "waveguide"
    if waveguide:
        nx = cells(8400)
        obj = _wave("Strip", 0, mid, nx, port)
    else:
        n, params, axis = 2.16, {}, "x"
        width = 2 * cells(2100) + 1
        if kind == "box":
            length, n, background = cells(900), 1.52, 1.
        elif kind in ("tff", "grating"):
            # 6 high/low periods. At 30 nm: 180 nm high + 270 nm low.
            length = cells(2700)
            params.update(periods=6, duty=.4)
        elif kind == "hexagonal_pc":
            length, width = cells(2790), cells(2490)
            n, axis = 3.476, "z"
            params.update(side=3, radius=.25)
        else:
            raise ValueError("Unknown planar example")
        nx = 2 * lead + length
        obj = dict(type=kind, name=BY_TYPE[kind]["label_en"], axis=axis, n=n, params=params,
                   start=[lead, mid - width//2, 0], size=[length, width, 1])
        if kind == "tff":
            obj["n2"] = 1.44
    source = _line("Mode 0" if waveguide else "Beam", cells(600), mid, cells(1440),
                   source=True, mode=waveguide)
    probe = _line("D1", nx - cells(660), mid, cells(1020 if waveguide else 1890))
    steps = math.ceil((3.4 * (nx - 2 * cells(600)) + 11 * 1550 / dx) / .7)
    return _project(kind, dx, [nx, ny, 1], pml, [obj], source, [probe], steps, background)


def _free_space(kind, dx, waveform, *, focus_nm=1500):
    """Illuminate a finite glass plate or a finite-aperture cylindrical kinoform."""
    lens = kind == "fwg"
    background, index = (_CLAD, 2.40) if lens else (1., 1.52)
    cells = lambda nm: round(nm / dx)
    pml, start = cells(500), cells(1800)
    # Set the relief depth to one full phase wrap in this material pair.
    depth = cells(1550/(index-background) if lens else 900)
    half_y, half_z = cells(3550 if lens else 2100), cells(1650)
    y, z = half_y+cells(900), half_z+cells(900)
    focus = cells(focus_nm if lens else 900)
    end = start+depth
    shape = [end+focus+cells(1700), 2*y+1, 2*z+1]
    obj = dict(type=kind, axis="x", name="Kinoform" if lens else "Glass plate",
               n=index, start=[start, y-half_y, z-half_z], size=[depth, 2*half_y+1, 2*half_z+1])
    if lens:
        obj["params"] = dict(focal_cells=focus, wavelength_cells=1550/(background*dx))
    sy, sz = half_y-cells(300), half_z-cells(150)
    src = dict(name="Gaussian beam", type="plane", profile="gaussian", polarization="y",
               wavelength_nm=1550, waveform=waveform, amplitude=1.,
               position=[cells(850), y-sy, z-sz], size=[1, 2*sy+1, 2*sz+1])
    x = end+focus
    probes = [
        dict(type="line", component="Ey", name="Y profile", position=[x, y-half_y, z],
             size=[1, 2*half_y+1, 1]),
        dict(type="line", component="Ey", name="Z profile", position=[x, y, z-half_z],
             size=[1, 1, 2*half_z+1]),
        dict(type="line", component="Ey", name="Optical axis", position=[end, y, z],
             size=[shape[0]-end-pml, 1, 1]),
    ]
    steps = math.ceil((background*shape[0]+(index-background)*depth+16*1550/dx)/.57)
    c = _project(kind, dx, shape, pml, [obj], src, probes, steps, background)
    c["name"] = "Finite-aperture cylindrical kinoform · 3D" if lens else "Glass plate · 3D"
    c["yee_average"] = True
    return c


def _silicon(kind, dx, waveform, **options):
    """Finite-height silicon core in silica with a vector input eigenmode.

    Share the lateral design equations only. The material, the vertical
    confinement, the launch, the detector apertures and the flight-time
    budget belong to the full 3D model.
    """
    cells = lambda nm: round(nm / dx)
    if kind == "ring":
        options = {"straight_nm":4000, "radius_nm":2000, "gap_nm":80, **options}
    if kind in ("directional_coupler", "mzi"):
        # On the default 40 nm grid, the odd gap and odd core widths keep
        # both coupler centrelines on cell centres.
        options = {"gap_nm":120, **options}
    if kind == "ysplitter":
        options = {"flare_nm":800, **options}
    if kind == "phc_waveguide":
        options = {"lattice_nm":440, "radius_nm":132, **options}
    c = _build(kind, dx, **options)
    nx, ny, _ = c["shape"]
    pml = c["pml"]
    thickness = 2*cells(120)
    if thickness < 4:
        raise ValueError("Refine the mesh to resolve a 240 nm silicon core")
    z0 = pml+cells(480)
    nz = 2*z0+thickness
    mid = nz//2
    c.update(name=BY_TYPE[kind]["label_en"]+" · 3D Si", shape=[nx, ny, nz],
             yee_average=True)
    for obj in c["objects"]:
        if not (kind == "mzi" and obj["name"] == "Phase section" and "arm_index" in options):
            obj["n"] = 3.476
        obj["start"][2], obj["size"][2] = z0, thickness
    src = c["sources"][0]
    src.pop("direction", None)
    yc = src["position"][1]+src["size"][1]//2
    half = min(cells(880), yc-pml, ny-pml-yc-1)
    src.update(type="plane", name="Vector mode", waveform=waveform,
               position=[src["position"][0], yc-half, pml],
               size=[1, 2*half+1, nz-2*pml])
    for probe in c["detectors"]:
        t = 0 if kind == "arc" else 1
        radius = cells(440 if kind in ("ring", "mzi") else 760)
        if kind == "mmi":
            radius = min(radius, cells(600)-1)
        probe["position"][t] += probe["size"][t]//2 - radius
        probe["size"][t] = 2*radius+1
        # Long records use a mid-height line. It captures local traces,
        # not the full-aperture modal power used for independent validation.
        if kind in ("ring", "mzi", "directional_coupler"):
            probe["position"][2] = mid
        else:
            height = cells(400)
            probe["type"] = "block"
            probe["position"][2], probe["size"][2] = mid-height, 2*height
    # Allow a group index of 4.5, plus the launch and observation window.
    distance = nx-2*cells(600)
    if kind == "arc":
        distance *= 1.5
    if kind == "phc_waveguide":
        distance *= 2
    if kind == "ring":
        src["wavelength_nm"] = 1552
        c["detectors"][0]["name"] = "Through"
        body = c["objects"][0]
        params = body["params"]
        straight = params["straight_cells"]
        # The racetrack equations use the outer radius. Time of flight
        # and the circulation probes use the core centreline instead.
        r = (body["size"][1]-3*params["port_cells"])//2-params["gap_cells"]
        x, y = nx//2, ny//2
        for name, a, b, comp in (("Ring right", x+(straight-1)//2+r, y, "Ex"),
                                 ("Ring top", x, y+r, "Ey"),
                                 ("Ring left", x-straight//2-r, y, "Ex")):
            c["detectors"].append(dict(name=name, type="point", component=comp,
                                       position=[a, b, mid]))
        distance += 2.5*(2*math.pi*r+2*straight)
    c["steps"] = math.ceil((4.5*distance+14*src["wavelength_nm"]/dx)/.57)
    if kind == "phc_waveguide":
        c["steps"] = math.ceil(1.5*c["steps"])
    elif kind in ("sbend", "arc", "taper", "directional_coupler", "mzi", "ysplitter"):
        c["steps"] = math.ceil(1.3*c["steps"])
    if kind in ("sbend", "directional_coupler", "mzi"):
        c["steps"] = round(1.5*c["steps"])
    return c


def example(kind, spacing_nm=None, *, waveform=None, capture=False, dimension=None, **options):
    """Spectral presets use a pulse. Explicit waveforms always take priority."""
    resonator = kind == "ring" and (dimension == 3 or not options)
    if waveform is None:
        waveform = "gaussian" if resonator or kind in ("tff", "grating") else "continuous"
    if waveform not in ("continuous", "gaussian"):
        raise ValueError("Expected continuous or gaussian temporal waveform")
    if dimension is not None and (type(dimension) is not int or dimension not in dimensions(kind)):
        raise ValueError("No physical example for the requested dimension")
    if kind in SOI:
        from .soi import example as soi_example
        return soi_example(kind, spacing_nm, waveform=waveform, **options)
    if dimension == 3 and kind not in _VOLUMES:
        if kind in ("tff", "grating"):
            from .optics import volume_example
            return volume_example(kind, 10 if spacing_nm is None else spacing_nm,
                                  waveform=waveform, **options)
        dx = (50 if kind in ("box", "fwg") else 40) if spacing_nm is None else spacing_nm
        if type(dx) not in (float, int) or not math.isfinite(dx) or dx <= 0:
            raise ValueError("Grid spacing must be finite and positive")
        if kind in ("box", "fwg"):
            return _free_space(kind, dx, waveform, **options)
        return _silicon(kind, dx, waveform, **options)
    if kind in ("tff", "grating", "fwg"):
        from .optics import example as optical_example
        if spacing_nm is None:
            spacing_nm = 30 if kind == "fwg" else 10
        return optical_example(kind, spacing_nm, waveform=waveform, **options)
    if resonator:
        options = dict(straight_nm=2400, radius_nm=2550, gap_nm=90, yee_average=True)
    config = _build(kind, spacing_nm, **options)
    if resonator:
        config.update(optical="ring", name="Add-drop racetrack · 2D EIM",
                      steps=round(23500 * 30 / config["spacing_nm"]))
        config["sources"][0]["wavelength_nm"] = 1552
        config["detectors"][0]["name"] = "Through"
    for source in config["sources"]:
        source["waveform"] = waveform
    # Only x-directed modal leads have the transverse Ey and Hz apertures
    # needed by the current projection. The resonator uses its own inlet.
    if (capture and kind in (*_DESIGN, "directional_coupler", "mzi", "waveguide", "phc_waveguide")
            and config["sources"][0]["polarization"] == "y"):
        config["capture"] = {"kind": "ports"}
        if waveform == "continuous" and kind in (*_DESIGN, "waveguide", "directional_coupler"):
            # The original duration allowed only the later 10-cycle window
            # to settle. Reserve two full windows after the transit estimate.
            from .materials import _time_step
            period_s = config["sources"][0]["wavelength_nm"] * 1.e-9 / 299792458
            config["steps"] += math.ceil(20 * period_s / _time_step(config))
        if kind in ("mzi", "directional_coupler"):
            # Use disjoint, center-preserving apertures. For even pitch
            # the two odd-width display probes share a cladding sample.
            low, high = sorted(config["detectors"], key=lambda d: d["position"][1])
            overlap = low["position"][1]+low["size"][1]-high["position"][1]
            if overlap > 0:
                trim = (overlap+1)//2
                for det in (low, high):
                    det["position"][1] += trim
                    det["size"][1] -= 2*trim
    if kind == "box" and waveform == "continuous":
        # New generic line sources use a physical, fractional-step period.
        # Retain legacy integer periods only when importing unanchored files.
        from .remesh import remesh
        return remesh(config, config["spacing_nm"])["config"]
    return config


def _build(kind, spacing_nm=None, **options):
    if not isinstance(kind, str) or kind not in BY_TYPE:
        raise ValueError("Unknown device example")
    if spacing_nm is None:
        spacing_nm = (80 if kind.startswith("lantern_") or kind == "hc_arf" else 60) if kind in _VOLUMES else 30
    if not isinstance(spacing_nm, (int, float)) or not math.isfinite(spacing_nm) or spacing_nm <= 0:
        raise ValueError("Grid spacing must be finite and positive")
    if kind in {"directional_coupler", "mzi", "arc", "ring", "awg_input", "awg_output"}:
        average = options.pop("yee_average", kind.startswith("awg_"))
        config = _coupled(kind, spacing_nm, **options)
        if average:
            config["yee_average"] = True
        return config
    if kind == "phc_waveguide":
        return _phc(spacing_nm, **options)
    if kind == "fwg":
        return _focusing(spacing_nm, **options)
    if kind in _VOLUMES:
        average = options.pop("yee_average", kind != "hc_arf")
        config = _volume(kind, spacing_nm, **options)
        if average:
            config["yee_average"] = True
        return config
    if kind in _DESIGN:
        polarization = options.pop("polarization", "y")
        if polarization not in ("y", "z"):
            raise ValueError("The x-propagating planar examples require Ey or Ez")
        average = options.pop("yee_average", kind in ("ysplitter", "mmi") and polarization == "y")
        config = _ports(kind, spacing_nm, **options)
        if average:
            config["yee_average"] = True
        config["sources"][0]["polarization"] = polarization
        for probe in config["detectors"]:
            probe["component"] = "E" + polarization
        return config
    return _other(kind, spacing_nm)


def export_projects(destination, *, include_experimental=False, capture=False, all_dimensions=False,
                    include_soi=False):
    """Export the same validated configuration served to the browser per type."""
    from pathlib import Path
    from zipfile import ZIP_DEFLATED, ZipFile
    from .project import dumps, validate

    target = Path(destination)
    selected = {kind: example(kind, capture=capture) for kind in BY_TYPE if kind in QUALIFIED}
    if include_soi:
        for kind in sorted(SOI):
            selected[kind] = example(kind)
            selected[kind + "_10nm"] = example(kind, 10)
    if include_experimental:
        selected.update({kind: control(kind, capture=capture) for kind in sorted(CONTROLS)})
        selected.update({"experimental_" + kind: star_experiment(kind)
                         for kind in ("awg_input", "awg_output")})
    if all_dimensions:
        for kind in sorted(QUALIFIED | (CONTROLS if include_experimental else set())):
            factory = control if kind in CONTROLS else example
            for dimension in dimensions(kind)[1:]:
                selected[f"{kind}_{dimension}d"] = factory(kind, dimension=dimension, capture=capture)
    projects = {name + ".json": dumps(validate(project)["config"]).encode("utf-8")
                for name, project in selected.items()}
    if target.suffix.lower() == ".zip":
        target.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(target, "x", compression=ZIP_DEFLATED) as output:
            for name, data in projects.items():
                output.writestr(name, data)
    else:
        target.mkdir(parents=True, exist_ok=True)
        for name in projects:
            if (target / name).exists():
                raise FileExistsError(target / name)
        for name, data in projects.items():
            with (target / name).open("xb") as output:
                output.write(data)
    return len(projects)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Export the workbench's standalone example projects")
    parser.add_argument("destination", help="Directory or new .zip file")
    parser.add_argument("--include-experimental", action="store_true",
                        help="Include unqualified templates for further experiments")
    parser.add_argument("--capture", action="store_true",
                        help="Include optional port recordings for supported planar guides")
    parser.add_argument("--all-dimensions", action="store_true",
                        help="Also export finite-height and periodic 3D counterparts as *_3d.json")
    parser.add_argument("--include-soi", action="store_true",
                        help="Include 20 nm and 10 nm SOI strip and rib models")
    args = parser.parse_args()
    count = export_projects(args.destination, include_experimental=args.include_experimental,
                            capture=args.capture, all_dimensions=args.all_dimensions,
                            include_soi=args.include_soi)
    print(f"Exported {count} projects to {args.destination}")
