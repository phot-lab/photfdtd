"""Bounded parametric templates from PhotFDTD component constructors.

Constructors work in their native x/y/z coordinates using a cell-sized
geometry context, without allocating a simulation. Material tags (1 and 2)
are independent of optical constants. Preview and solve share the same map.
"""
from functools import lru_cache
import math
from types import SimpleNamespace

import numpy as np


def param(label, label_en, default, lo, hi, step=.01):
    return dict(label=label, label_en=label_en, default=default, min=lo, max=hi, step=step)


WIDTH = param("相对宽度", "Relative width", .16, .08, .28)
GAP = param("相对间隙", "Relative gap", .08, .04, .22)
DUTY = param("占空比", "Duty cycle", .5, .15, .85, .05)
COUNT = param("周期数", "Periods", 4, 2, 12, 1)
CORE = param("纤芯半径比", "Core radius ratio", .18, .10, .21)
CHANNELS = param("阵列端口数", "Array ports", 6, 3, 12, 1)


def device(kind, label, en, secondary=False, **params):
    return dict(type=kind, label=label, label_en=en, secondary=secondary, params=params)


DEVICES = [
    device("waveguide", "条形波导", "Strip waveguide"),
    device("box", "长方体", "Box"),
    device("sbend", "S 弯波导", "S-bend", width=WIDTH),
    device("taper", "片上渐变波导", "On-chip taper", width=WIDTH),
    device("ysplitter", "Y 分支", "Y-splitter", width=WIDTH),
    device("arc", "圆弧波导", "Arc", width=WIDTH,
           angle=param("张角 (°)", "Sweep (°)", 90, 30, 330, 1)),
    device("directional_coupler", "方向耦合器", "Directional coupler", width=WIDTH, gap=GAP),
    device("ring", "环形谐振器", "Ring resonator", width=WIDTH, gap=GAP),
    device("mmi", "多模干涉器", "MMI", inputs=param("输入数", "Inputs", 1, 1, 2, 1),
           outputs=param("输出数", "Outputs", 2, 1, 6, 1)),
    device("mzi", "马赫–曾德尔干涉仪", "Mach–Zehnder", width=WIDTH, gap=GAP),
    device("circle", "实芯圆柱波导", "Solid-core cylindrical guide"),
    device("fiber", "双层光纤", "Step-index fiber", True,
           core=param("纤芯半径比", "Core radius ratio", .5, .1, .9)),
    device("ellipsoid", "实芯椭圆波导", "Elliptical dielectric guide",
           ratio=param("短长轴比", "Axis ratio", .65, .15, 1)),
    device("cone", "锥台", "Conical taper", ratio=param("端面半径比", "End radius ratio", .3, 0, 1)),
    device("tff", "高低折射率薄膜叠层", "Thin-film stack", True, periods=COUNT, duty=DUTY),
    device("grating", "一维布拉格反射光栅", "1D Bragg reflector", periods=COUNT, duty=DUTY),
    device("fwg", "面内菲涅耳聚焦光栅", "In-plane Fresnel grating", periods=COUNT, duty=DUTY,
           angle=param("张角 (°)", "Sweep (°)", 60, 15, 150, 1)),
    device("hexagonal_pc", "有限六角晶柱散射阵列", "Finite hexagonal rod array",
           side=param("每边晶柱数", "Rods per side", 3, 2, 7, 1),
           radius=param("半径 / 晶格常数", "Radius / pitch", .28, .15, .45)),
    device("awg_input", "输入星形耦合器（独立）", "Input star coupler", channels=CHANNELS),
    device("awg_output", "输出星形耦合器（独立）", "Output star coupler", channels=CHANNELS,
           outputs=param("输出数", "Outputs", 3, 2, 6, 1)),
    device("lantern_3mode", "三芯光子灯笼", "3-core lantern", True, core=CORE),
    device("lantern_6mode", "六芯光子灯笼", "6-core lantern", True, core=CORE),
    device("hc_arf", "空芯反谐振光纤", "Hollow-core ARF",
           count=param("管数", "Capillaries", 6, 4, 8, 1)),
    device("phc_waveguide", "平面光子晶体线缺陷波导", "Planar PhC line-defect guide",
           pitch_cells=param("晶格常数 (格)", "Lattice pitch (cells)", 6, 4, 32_000_000, 1),
           radius_cells=param("孔半径 (格)", "Hole radius (cells)", 1.5, 1, 256, .25),
           rows=param("单侧排数", "Rows per side", 2, 2, 12, 1),
           port_cells=param("端口宽度 (格)", "Port width (cells)", 7, 1, 32_000_000, 1),
           transition_cells=param("过渡长度 (格)", "Port taper (cells)", 0, 0, 256, 1),
           aperture_cells=param("入口宽度 (格，0 为端口宽)", "Mouth (cells, 0 = port)", 0, 0, 256, 1),
           defect=param("去中心行 (0/1)", "Remove central row (0/1)", 1, 0, 1, 1)),
]
BY_TYPE = {d["type"]: d for d in DEVICES}
for _key in ("tff", "grating"):
    BY_TYPE[_key]["params"]["exact_layers"] = param(
        "直接按格划分各层", "Cell-resolved layers", 0, 0, 1, 1)
BY_TYPE["tff"]["params"]["periods"] = dict(COUNT, min=1)



# A nonzero port width opts in to physical, cell-resolved ports. Legacy
# normalized constructor parameters remain valid for existing projects.
PORT = param("端口宽度 (格，0 为模板)", "Port width (cells, 0 = template)", 0, 0, 32_000_000, 1)
TRANSITION = param("过渡长度 (格)", "Transition length (cells)", 0, 0, 32_000_000, 1)
FLARE = param("渐变端面宽度 (格)", "Flared width (cells)", 0, 0, 32_000_000, 1)
for _key in ("sbend", "taper", "ysplitter", "mmi"):
    BY_TYPE[_key]["params"]["port_cells"] = PORT
for _key in ("ysplitter", "mmi"):
    BY_TYPE[_key]["params"].update(transition_cells=TRANSITION, flare_cells=FLARE)

for _key in ("arc", "directional_coupler", "mzi", "ring", "awg_input", "awg_output"):
    BY_TYPE[_key]["params"]["port_cells"] = PORT
for _key in ("directional_coupler", "mzi", "ring"):
    BY_TYPE[_key]["params"]["gap_cells"] = param("耦合间隙 (格)", "Coupling gap (cells)", 0, 0, 32_000_000, 1)
BY_TYPE["ring"]["params"]["straight_cells"] = param(
    "单侧直耦合段 (格，0 为圆环)", "Straight coupling length per side (cells, 0 = circle)", 0, 0, 32_000_000, 1)
for _key in ("directional_coupler", "mzi"):
    BY_TYPE[_key]["params"]["transition_cells"] = TRANSITION

for _key in ("awg_input", "awg_output"):
    BY_TYPE[_key]["params"]["flare_cells"] = FLARE
    BY_TYPE[_key]["params"]["horn_cells"] = param(
        "倾斜喇叭口长度 (格，0 为旧版)", "Tilted horn length (cells, 0 = legacy)", 0, 0, 512, 1)
    BY_TYPE[_key]["params"]["feed_cells"] = param(
        "馈入口宽度 (格，0 为等宽)", "Feed aperture (cells, 0 = equal)", 0, 0, 512, 1)
for _key in ("circle", "ellipsoid", "fiber", "cone"):
    BY_TYPE[_key]["params"]["centered"] = param(
        "按截面中心栅格化 (0/1)", "Rasterize about center (0/1)", 0, 0, 1, 1)
BY_TYPE["cone"]["params"]["lead_cells"] = param(
    "输入直段 (格)", "Uniform input length (cells)", 0, 0, 32_000_000, 1)
BY_TYPE["cone"]["params"]["tail_cells"] = param(
    "居中锥台输出直段 (格)", "Centered cone exit length (cells)", 0, 0, 32_000_000, 1)
BY_TYPE["mmi"]["params"]["pitch_cells"] = param(
    "输出间距 (格，0 为等分)", "Output pitch (cells, 0 = uniform)", 0, 0, 32_000_000, 1)
BY_TYPE["fwg"]["params"].update(
    focal_cells=param("设计焦距 (格，0 为弧形模板)", "Design focus (cells, 0 = arcs)", 0, 0, 32_000_000, 1),
    wavelength_cells=param("背景波长 (格)", "Wavelength in background (cells)", 36, 1, 32_000_000))
for _key in ("lantern_3mode", "lantern_6mode"):
    BY_TYPE[_key]["params"]["taper_ratio"] = param(
        "缩径端半径比", "Output radius ratio", 1., .25, 1.)


def _smooth(u):
    """Raised cosine has zero slope at both straight interfaces."""
    return .5 - .5 * np.cos(np.pi * np.clip(u, 0, 1))


def _bands(obj, p, x):
    """Transverse intervals in cell-edge coordinates, sampled at arbitrary x."""
    axis = "xyz".index(obj.get("axis", "x"))
    length, width = obj["size"][axis], obj["size"][int(axis == 0)]
    kind = obj["type"]
    center, port = width / 2, p["port_cells"]
    if port > width:
        raise ValueError("端口宽度超出器件范围 / Port wider than device")
    u = x / length
    if kind == "sbend":
        # The cut along y is wider than the normal section by 1/cos(theta).
        offset = width - port
        y = port / 2 + offset * _smooth(u)
        slope = .5 * np.pi * offset / length * np.sin(np.pi * u)
        half = .5 * port * np.sqrt(1 + slope**2)
        yield y - half, y + half
    elif kind == "taper":
        half = .5 * (port + (width - port) * _smooth(u))
        yield center - half, center + half
    elif kind == "ysplitter":
        transition = p["transition_cells"] or length / 4
        flare = p["flare_cells"] or 1.7 * port
        if width <= 2 * port or transition >= length or not port <= flare < width:
            raise ValueError("请检查 Y 分支宽度与过渡长度 / Check Y widths and transition")
        spread = _smooth((x - transition) / (length - transition))
        opening = .5 * (width - 2 * port) * spread
        half = .5 * (port + (flare - port) * _smooth(x / transition))
        outer = half + (center - half) * spread
        yield center - outer, center - opening
        yield center + opening, center + outer
    elif kind == "mmi":
        transition = p["transition_cells"] or length / 6
        flare = p["flare_cells"] or 1.5 * port
        if 2 * transition >= length or max(p["inputs"], p["outputs"]) * max(flare, port) >= width:
            raise ValueError("MMI 端口重叠或过渡段过长 / MMI ports overlap or tapers too long")
        body = (x >= transition) & (x <= length - transition)
        yield np.where(body, 0, np.nan), np.where(body, width, np.nan)
        for n, distance, pitch in ((p["inputs"], x, 0), (p["outputs"], length - x, p["pitch_cells"])):
            pitch = pitch or width / n
            if n > 1 and (pitch < max(flare, port) or (n - 1) * pitch + max(flare, port) > width):
                raise ValueError("MMI 输出间距不适用 / Check MMI output pitch")
            half = .5 * (port + (flare - port) * _smooth(distance / transition))
            half = np.where(distance <= transition + 1e-10, half, np.nan)
            for i in range(n):
                y = center + round((i - .5 * (n - 1)) * pitch)
                yield y - half, y + half
    elif kind in ("directional_coupler", "mzi"):
        transition = p["transition_cells"] or length / (3 if kind == "directional_coupler" else 6)
        gap = p["gap_cells"] or round(p["gap"] * width)
        if gap + 2 * port >= width:
            raise ValueError("耦合间隙过大 / Coupler gap exceeds the device width")
        end = length if kind == "directional_coupler" else length * .46
        if end <= 2 * transition:
            raise ValueError("过渡段过长 / Coupler transitions too long")
        # A symmetric pair of S bends leads into a constant-gap section.
        distance = x if kind == "directional_coupler" else np.minimum(x, length - x)
        bend = np.minimum(distance, end - distance)
        offset = .5 * (width - 2 * port - gap)
        y = .5 * port + offset * _smooth(bend / transition)
        slope = .5 * np.pi * offset / transition * np.sin(np.pi * np.clip(bend / transition, 0, 1))
        half = .5 * port * np.sqrt(1 + slope**2)
        yield y - half, y + half
        yield width - y - half, width - y + half
    elif kind == "arc":
        if p["angle"] != 90 or length != width or port >= width:
            raise ValueError("精确端口要求正方形 90° 弯 / Exact ports require a square 90° arc")
        inner = np.sqrt(np.maximum((width - port)**2 - x**2, 0))
        outer = np.sqrt(np.maximum(width**2 - x**2, 0))
        yield inner, outer
    elif kind == "ring":
        gap = p["gap_cells"] or round(p["gap"] * width)
        radius = center - port - gap
        straight = p["straight_cells"]
        if radius <= port or 2*radius + straight > length:
            raise ValueError("请检查环半径及间隙 / Ring does not fit in the specified box")
        yield np.zeros_like(x), np.full_like(x, port)
        yield np.full_like(x, width - port), np.full_like(x, width)
        # Distance to the central spine segment yields two straight
        # coupling regions tangent to the two semicircular end bends.
        d = np.maximum(0., np.abs(x - length / 2) - straight/2)
        inner = np.sqrt(np.maximum((radius - port)**2 - d**2, 0))
        outer = np.where(d <= radius, np.sqrt(np.maximum(radius**2 - d**2, 0)), np.nan)
        yield center - outer, center - inner
        yield center + inner, center + outer
    elif kind in ("awg_input", "awg_output"):
        # Single free-propagation star with tapered feed horns on the two
        # sides. Reversing it interchanges array and access waveguides.
        if kind == "awg_output":
            x = length - x
        ports = p.get("outputs", 1)
        if p["horn_cells"]:
            # Aim both sets of horn axes at the center of the opposite
            # facet, then ease the curvature to zero on the outer leads.
            taper = p["horn_cells"]
            focal = length - 2*taper
            if focal <= 0:
                raise ValueError("自由传播区过短 / Free-propagation region too short")
            pitch = round((width-1) / p["channels"])
            inner_pitch = pitch / (1 + taper/(2*focal))
            flare = p["flare_cells"] or .85 * inner_pitch
            feed = p["feed_cells"] or flare
            nmax = max(ports, p["channels"])
            max_slope = (nmax-1)*inner_pitch/(2*focal)
            if (max(port, flare, feed)*np.hypot(1, max_slope) >= inner_pitch or
                    (nmax-1)*pitch+port > width):
                raise ValueError("星形喇叭口重叠 / Star apertures overlap")
            active = (x >= taper) & (x <= length-taper)
            # The slab margins extend beyond the outermost mouths.
            half = .5*width
            yield np.where(active, center-half, np.nan), np.where(active, center+half, np.nan)
            for n, d, mouth in ((ports, x, feed), (p["channels"], length-x, flare)):
                u = np.clip(1-d/taper, 0., 1.)
                w = mouth + (port-mouth)*_smooth(u)
                # Integrated slope g'(u)=1-3u²+2u³ has zero derivative
                # at the slab and at each parallel strip termination.
                g = u - u**3 + .5*u**4
                for i in range(n):
                    offset = round((i-.5*(n-1))*pitch)
                    theta = offset / (focal + taper/2)
                    y = center + offset + theta*taper*(g-.5)
                    slope = theta*(1-3*u*u+2*u**3)
                    h = np.where(d <= taper, .5*w*np.hypot(1, slope), np.nan)
                    yield y-h, y+h
            return
        radius = .62 * length
        pitch = width / p["channels"]
        flare = p["flare_cells"] or .75 * pitch
        if port >= flare or flare >= pitch or width >= 2 * radius:
            raise ValueError("星形耦合区过短或端口过宽 / Check star length or port width")
        left = (length - radius) / 2
        u = (x - left) / radius
        half = .5 * width * (.60 + .4 * _smooth(u))
        active = (u >= -1e-12) & (u <= 1 + 1e-12)
        yield np.where(active, center - half, np.nan), np.where(active, center + half, np.nan)
        for n, d in ((ports, x), (p["channels"], length - x)):
            aperture = port + (flare - port) * _smooth(d / left)
            half = np.where(d <= left + 1e-10, aperture / 2, np.nan)
            for i in range(n):
                y = center + round((i - .5 * (n - 1)) * pitch)
                yield y - half, y + half


def _planar(obj, p):
    axis = "xyz".index(obj.get("axis", "x"))
    length, width = obj["size"][axis], obj["size"][int(axis == 0)]
    y = np.arange(width)[None, :] + .5
    cells = np.zeros((length, width), dtype=np.uint8)
    for i, (low, high) in enumerate(_bands(obj, p, np.arange(length) + .5)):
        if obj["type"] == "ring" and p["straight_cells"] and i == 2:
            # Reverse the interval on the lower arc. Ties on curved
            # surfaces now include the inner radius on both sides.
            cells[(low[:, None] < y) & (y <= high[:, None])] = 1
        else:
            cells[(low[:, None] <= y) & (y < high[:, None])] = 1
    return cells.T[:, None, :]


def _outlines(obj, p):
    length = obj["size"][0]
    # These outlines are display geometry; retain exact joining points below.
    x = np.linspace(0.,length,min(length+1,8193))
    if obj["type"] in ("mmi", "awg_input", "awg_output"):
        join = ((p["transition_cells"] or length / 6) if obj["type"] == "mmi"
                else p["horn_cells"] or .19 * length)
        x = np.unique(np.r_[x, join, length - join])
    if obj["type"] == "ring":
        # Sample the same curves as the solver at every column center.
        # Also include the actual tangent points and the inner and outer
        # extrema. These can fall halfway between integer grid lines.
        width = obj["size"][1]
        gap = p["gap_cells"] or round(p["gap"] * width)
        outer = width / 2 - p["port_cells"] - gap
        radii = np.array([outer, outer-p["port_cells"]])
        arc = radii[:, None] * np.sin(np.linspace(0., np.pi/2, 97))
        offset = p["straight_cells"]/2 + arc.ravel()
        x = np.unique(np.r_[x, x[:-1]+.5, length/2-offset, length/2+offset].round(10))
    polygons = []
    for i, (low, high) in enumerate(_bands(obj, p, x)):
        # Outside a bend one of its edges can still be the centerline.
        # A drawable interval needs two finite edges. Never serialize
        # the NaN that _bands uses to represent an absent interval.
        valid = np.isfinite(low) & np.isfinite(high)
        if obj["type"] == "ring" and i < 2:
            valid[1:-1] = False  # one rectangle per straight bus
        if valid.any():
            points = np.column_stack([np.r_[x[valid], x[valid][::-1]],
                                      np.r_[low[valid], high[valid][::-1]]]).round(5)
            # A closed polygon already joins its last vertex to its first.
            keep = np.any(points != np.roll(points, 1, axis=0), axis=1)
            polygons.append(points[keep].tolist())
    return polygons


def parameters(obj):
    if obj.get("type") == "gds":
        return {}
    kind = obj["type"]
    if not isinstance(kind, str) or kind not in BY_TYPE:
        raise ValueError("未知器件类型 / Unknown component")
    if obj.get("axis", "x") not in ("x", "y", "z"):
        raise ValueError("无效轴向 / Invalid axis")
    schema = BY_TYPE[kind]["params"]
    values = obj.get("params", {})
    if not isinstance(values, dict) or values.keys() - schema.keys():
        raise ValueError("未知器件参数 / Unknown component parameter")
    p = {}
    for key, d in schema.items():
        value = values.get(key, d["default"])
        if (type(value) not in (int, float) or not d["min"] <= value <= d["max"]
                or d["step"] == 1 and value != int(value)):
            raise ValueError(f"{key} 超出范围 / Out of range ({d['min']}–{d['max']})")
        p[key] = int(value) if d["step"] == 1 else value
    return p


def _constructor(kind, p):
    import photfdtd as ph
    from photfdtd.fiber import Circle

    # A dimensionless unit cell turns constructor lengths into template cells.
    grid = ph.Grid.__new__(ph.Grid)
    grid._grid_xlength = grid._grid_ylength = grid._grid_zlength = 256
    grid.background_index = 1.
    grid._grid = SimpleNamespace(grid_spacing=1., grid_spacing_x=1.,
                                 grid_spacing_y=1., grid_spacing_z=1.)
    g = dict(grid=grid, x=128, y=128, z=128)
    main = dict(g, refractive_index=2.)
    planar = dict(main, ylength=1)
    width = round(64 * p.get("width", .16))
    gap = round(32 * p.get("gap", .08)) * 2
    if kind == "sbend":
        return ph.Sbend(**planar, xlength=64, zlength=96, width=width, direction=1)
    if kind == "taper":
        return ph.Taper(**planar, xlength_upper=64, xlength_lower=width, zlength=96)
    if kind == "ysplitter":
        return ph.Ysplitter(**planar, xlength=64, zlength=96, width=width,
                            width_sbend=width, xlength_taper=2*width,
                            zlength_taper=25, zlength_waveguide=15)
    if kind == "arc":
        return ph.Arc(**planar, outer_radius=64, width=width, angle_psi=p["angle"])
    if kind == "directional_coupler":
        return ph.DirectionalCoupler(**planar, xlength=64, zlength=96,
                                     width_1=width, gap=gap, zlength_rectangle=32)
    if kind == "ring":
        return ph.Ring(**planar, outer_radius=32, width_s=max(2, width//2),
                       gap=gap, length_s=96)
    if kind == "mmi":
        return ph.Mmi(**planar, xlength=64, zlength=48, width_wg=5, width_port=8,
                      n=p["inputs"], m=p["outputs"], ln=16, lm=16, l_port=8)
    if kind == "mzi":
        return ph.Mzi(**planar, xlength=64, zlength_DC=64, couplelength_DC=16,
                      width_1=width, couplelength=40, gap_DC=gap)
    if kind == "circle":
        return Circle(**main, length=1, radius=32)
    if kind == "fiber":
        return ph.Fiber(**g, length=1, radius=[round(32*p["core"]), 32],
                        refractive_index=[2., 1.5])
    if kind == "ellipsoid":
        return ph.Ellipsoid(**main, length=1, a=32, b=round(32*p["ratio"]))
    if kind == "cone":
        return ph.Cone(**main, length=64, radius_lower=32, radius_upper=round(32*p["ratio"]))
    if kind == "tff":
        dh = round(24 * p["duty"])
        return ph.TFF(**g, xlength=2, ylength=2, zlength=24*p["periods"],
                      low_index=1.5, high_index=2., dl=24-dh, dh=dh, layers=2*p["periods"])
    if kind == "grating":
        return ph.Grating(**main, xlength=2, ylength=2, zlength=24*p["periods"],
                          duty_cyle=p["duty"], n_periods=p["periods"], period=24)
    if kind == "fwg":
        period = 8
        return ph.FWG(**planar, outer_radius=period*(p["periods"]+2), period=period,
                      duty_cycle=p["duty"], angle_phi=-p["angle"]/2,
                      angle_psi=p["angle"], number=p["periods"])
    if kind == "hexagonal_pc":
        return ph.Hexagonal_PC(**main, n_side=p["side"], H_number=0,
                               zlength=1, a=16, radius=round(16*p["radius"]))
    if kind.startswith("awg_"):
        opts = dict(main, lam0=16, d=10, delta_angle_1=6., delta_x=10, w=4, h=1,
                    L_FPR=96, Ng=p["channels"], W_taper_array=8, L_taper_array=10, L_array=20)
        if kind == "awg_input":
            return ph.AWG_input(**opts, W_taper_in=10, L_taper_in=12, L_in=16)
        return ph.AWG_output(**opts, Nch=p["outputs"], W_taper_out=8, L_taper_out=12, L_out=16)
    if kind.startswith("lantern_"):
        modes = ["LP01", "LP11a", "LP11b"]
        if kind == "lantern_6mode":
            modes += ["LP21a", "LP21b", "LP02"]
        opts = dict(g, length=1, n_cladding=1.5, r_cladding=32, taper_ratio=1)
        for mode in modes:
            opts["r_" + mode] = round(32 * p["core"])
            opts["n_" + mode] = 2.
        if kind == "lantern_3mode":
            return ph.Lantern_3Mode(**opts, distance=30)
        return ph.Lantern_6Mode(**opts, r=18, priority=[1] * 7)
    raise ValueError("未定义几何 / Unknown geometry")


@lru_cache(maxsize=32)
def _template(kind, values):
    """Assign primary/secondary tags and merge nested component primitives."""
    device = _constructor(kind, dict(values))
    parts = []
    for item in device._internal_objects:
        if item is None or isinstance(item, (int, float)):
            continue
        arr = np.asarray(item.permittivity)
        xyz = np.array([item.x, item.y, item.z], dtype=int)
        parts.append((xyz, arr))
    origin = np.min([p for p, _ in parts], axis=0)
    extent = np.max([p + a.shape for p, a in parts], axis=0) - origin
    if np.any(extent <= 0) or math.prod(map(int,extent)) > 2_000_000:
        raise ValueError("器件包围盒异常 / Invalid template dimensions")
    tags = np.zeros(tuple(extent), dtype=np.uint8)
    # Fibers in the library list their core before the enclosing cladding.
    if kind == "fiber":
        parts = [part for i in range(0, len(parts), 2) for part in parts[i:i+2][::-1]]
    for pos, arr in parts:
        sub = tags[tuple(slice(a, a + b) for a, b in zip(pos-origin, arr.shape))]
        sub[np.isclose(arr, 4)] = 1
        sub[np.isclose(arr, 2.25)] = 2
    if not tags.any():
        raise ValueError(f"{kind} 模板为空 / Empty component template")
    return tags


def _kinoform(obj, p):
    """Phase-wrapped cylindrical Fresnel grating, plane exit at +x.

    One 2π relief depth is set by the longitudinal size of the object;
    the nominal focal coordinate is measured from its planar exit.
    """
    axis = "xyz".index(obj.get("axis", "x"))
    length, width = obj["size"][axis], obj["size"][int(axis == 0)]
    y = np.arange(width) - (width - 1) / 2
    f = p["focal_cells"]
    opd = np.hypot(f, y) - f
    surface = length * np.mod(opd / p["wavelength_cells"], 1.)
    return (np.arange(length) + .5 >= surface[:, None, None]).astype(np.uint8)


def _lantern(obj, p):
    """Multicore input and scaled cores in a tapered common cladding."""
    axis = "xyz".index(obj.get("axis", "x"))
    length = obj["size"][axis]
    ny, nz = [n for i, n in enumerate(obj["size"]) if i != axis]
    if min(ny, nz) < 8:
        raise ValueError("灯笼需三维横截面 / Lantern requires a resolved 3D cross section")
    y = np.arange(ny)[:, None] - (ny - 1) / 2
    z = np.arange(nz)[None, :] - (nz - 1) / 2
    # Three equally spaced cores, or five on a ring and one on axis.
    count = 3 if obj["type"] == "lantern_3mode" else 5
    angles = np.arange(count) * 2 * np.pi / count
    centers = list(zip(.56 * np.sin(angles), .56 * np.cos(angles)))
    if count == 5:
        centers.append((0., 0.))
    t = (np.arange(length) + .5) / length
    radii = min(ny, nz) / 2 * (1 - (1 - p["taper_ratio"]) * _smooth((t - .15) / .7))
    if radii[-1] * p["core"] < 1:
        raise ValueError("缩径端纤芯未分辨 / Increase resolution at the lantern waist")
    tags = np.zeros((length, ny, nz), dtype=np.uint8)
    distance2 = y*y + z*z
    for section, r in zip(tags, radii):
        section[distance2 < r*r] = 2
        for cy, cz in centers:
            section[(y - cy*r)**2 + (z - cz*r)**2 < (p["core"] * r)**2] = 1
    return np.moveaxis(tags, 0, 2)


def _centered_solid(obj, p):
    """Rasterize the actual centered cross section, also for an even aperture."""
    axis = "xyz".index(obj.get("axis", "x"))
    length = obj["size"][axis]
    ny, nz = [n for i, n in enumerate(obj["size"]) if i != axis]
    y = np.arange(ny)[:, None] - (ny - 1) / 2
    z = np.arange(nz)[None, :] - (nz - 1) / 2
    radius = min(ny, nz) / 2
    kind = obj["type"]
    if kind == "ellipsoid":
        z = z / p["ratio"]
    distance2 = y*y + z*z
    if kind == "cone":
        lead, tail = p["lead_cells"], p["tail_cells"]
        taper = length - lead - tail
        if taper <= 0:
            raise ValueError("直段过长 / Uniform leads must be shorter than the cone")
        tags = np.empty((length, ny, nz), dtype=np.uint8)
        for i, section in enumerate(tags):
            fraction = min(1., max(0., (i + .5 - lead) / taper))
            section[:] = distance2 < (radius * (1 - fraction * (1 - p["ratio"])))**2
        return np.moveaxis(tags, 0, 2)
    tags = (distance2 < radius**2).astype(np.uint8)
    if kind == "fiber":
        tags *= 2
        tags[distance2 < (radius * p["core"])**2] = 1
    return tags[:, :, None]


def _phc_line(obj, p):
    """Triangular cladding-hole array, optionally with one missing row.

    Locate each row's first and last holes symmetrically inside the slab.
    Both the defect and its filled control use identical butt-coupled ports.
    """
    a = "xyz".index(obj.get("axis", "x"))
    length, width = obj["size"][a], obj["size"][int(a == 0)]
    pitch, r, rows = p["pitch_cells"], p["radius_cells"], p["rows"]
    setback, port = p["transition_cells"], p["port_cells"]
    dy = pitch * np.sqrt(3.) / 2
    span = length - 2*setback
    if 2*r >= pitch or rows*dy+r > width/2 or port > width or span < 2*pitch:
        raise ValueError("请检查光子晶体波导的孔径、排数与尺寸 / Check PhC diameter, rows and dimensions")
    x = np.arange(length)[:, None]+.5-length/2
    y = np.arange(width)[None, :]+.5-width/2
    mouth = p["aperture_cells"] or port
    if mouth > width:
        raise ValueError("端口宽度超出晶格 / PhC port is too wide")
    width_at_x = port + (mouth-port)*_smooth((length/2-abs(x))/max(1, setback))
    slab = (abs(x) < span/2) | (abs(y) < width_at_x/2)
    for j in range(-rows, rows+1):
        if j == 0 and p["defect"]:
            continue
        u = x - (j % 2)*pitch/2
        xc = np.rint(u/pitch)*pitch + (j % 2)*pitch/2
        inside = (x-xc)**2 + (y-j*dy)**2 < r*r
        slab[inside & (abs(xc) <= span/2 - r)] = False
    return slab.T[:, None, :].astype(np.uint8)


def _hollow_tubes(obj, p):
    """Glass capillaries fused to one jacket, with a connected air core.

    Build directly on the target grid. Scaling a low-resolution tube
    template can remove glass pixels and connect a capillary to the core.
    """
    from scipy.ndimage import label

    axis = "xyz".index(obj.get("axis", "x"))
    ny, nz = [n for i, n in enumerate(obj["size"]) if i != axis]
    if min(ny, nz) < 48:
        raise ValueError("空芯光纤横截面至少需 48×48 格 / Hollow fiber needs at least 48×48 cells")
    y = np.arange(ny)[:, None] - (ny-1)/2
    z = np.arange(nz)[None, :] - (nz-1)/2
    radius = min(ny, nz)/2 - 1.5
    wall = max(2., .033*radius)
    jacket = radius - max(3., .11*radius)
    count = p["count"]
    ratio = .82 * np.sin(np.pi/count)
    center = (jacket+.65*wall) / (1+ratio)
    tube = ratio * center
    distance = y*y+z*z
    glass = (distance < radius**2) & (distance >= jacket**2)
    for theta in 2*np.pi*np.arange(count)/count:
        r2 = (y-center*np.cos(theta))**2 + (z-center*np.sin(theta))**2
        glass |= (r2 < tube**2) & (r2 >= (tube-wall)**2)
    # At a fused contact the intersection of discretized circles can
    # leave a one-cell void. A resolved bore spans many cells. Fill only
    # isolated singletons, then require every physical cavity to survive.
    air, _ = label(~glass)
    glass |= np.bincount(air.ravel())[air] == 1
    if label(glass)[1] != 1 or label(~glass)[1] != count+2:
        raise ValueError("空芯管壁未分辨，请加密网格 / Refine the grid to resolve the capillary walls")
    return glass[:, :, None].astype(np.uint8)


def prepare(obj):
    if obj["type"] == "gds":
        from ._gds_mesh import raster
        return raster(obj)
    p = parameters(obj)
    if p.get("exact_layers"):
        n = obj["size"]["xyz".index(obj.get("axis", "x"))]
        pairs = int(p["periods"])
        tags = np.full(n, 2 if obj["type"] == "tff" else 0, np.uint8)
        for k in range(pairs):
            a, b = round(k*n/pairs), round((k+1)*n/pairs)
            mid = round((k+p["duty"])*n/pairs)
            if not a < mid < b:
                raise ValueError("网格无法分辨膜层 / Unresolved individual layers")
            tags[a:mid] = 1
        return tags[None, None, :]
    if obj["type"] in ("box", "waveguide"):
        return None
    if obj["type"] == "phc_waveguide":
        return _phc_line(obj, p)
    if obj["type"] == "hc_arf":
        return _hollow_tubes(obj, p)
    if p.get("centered"):
        return _centered_solid(obj, p)
    if p.get("tail_cells"):
        raise ValueError("输出直段需要居中锥台 / Exit length requires a centered cone")
    if p.get("focal_cells"):
        return _kinoform(obj, p)
    if p.get("taper_ratio", 1.) != 1.:
        return _lantern(obj, p)
    if p.get("port_cells"):
        return _planar(obj, p)
    tags = _template(obj["type"], tuple(p.items()))
    if p.get("lead_cells"):
        # Extrude the true input face before resampling the taper. This
        # leaves an invariant slice for the cross-sectional mode solve.
        length = obj["size"]["xyz".index(obj.get("axis", "x"))]
        lead = p["lead_cells"]
        if lead >= length:
            raise ValueError("输入直段过长 / Uniform input must be shorter than the cone")
        taper = length - lead
        indices = (2*np.arange(taper)+1)*tags.shape[2] // (2*taper)
        return tags[:, :, np.r_[np.zeros(lead, dtype=int), indices]]
    return tags


def mask_for(obj, preview=False, native=None):
    size = tuple(obj["size"])
    if native is None:
        native = prepare(obj)
    if native is None:
        if not preview:
            return None
        native = np.ones((1, 1, 1), dtype=np.uint8)
    axis = "xyz".index(obj.get("axis", "x"))
    native = np.moveaxis(native, 2, axis)
    indices = []
    full = math.prod(size) <= 1_500_000
    for n, length in zip(native.shape, size):
        samples = min(length, 128) if preview and not full else length
        # Preview subsamples exactly the same discrete cells as the solver.
        cells = (np.arange(samples)*2 + 1)*length // (2*samples)
        indices.append((cells*2 + 1)*n // (2*length))
    mask = native[np.ix_(*indices)]
    if not mask.any():
        raise ValueError("器件未覆盖任何网格，请增大尺寸 / No material cells, increase device size")
    return mask


def preview(obj, *, outlines=True):
    from .jobs import available_mib
    size = obj["size"]
    # Analytic mask builders may simultaneously hold float coordinate and
    # boolean arrays before subsampling. Simple boxes need only index vectors.
    if obj["type"] not in ("box","waveguide","gds"):
        scratch = 64*math.prod(size)+192*sum(size)
        if available_mib()<550+scratch/2**20:
            raise ValueError("几何预览内存不足 / Insufficient RAM to rasterize this preview")
    if obj["type"] == "gds":
        # One XY mask and one Z run per filled column, including thick
        # extrusions. No interpolation of database geometry for display.
        from . import _gds_mesh
        mask = _gds_mesh.raster(obj)
        if np.count_nonzero(mask) > 250000:
            raise ValueError("预览列数超过 25 万 / More than 250,000 occupied preview columns")
        x, y = np.nonzero(mask[:, :, 0])
        result = dict(shape=obj["size"], runs=[[i,j,0,obj["size"][2],1]
                      for i,j in zip(x.tolist(), y.tolist())])
        if outlines:
            result["outlines"] = [ring.tolist() for ring in _gds_mesh.outlines(obj)]
        return result
    mask = mask_for(obj, True)
    # Compute runs in bulk. For thin slabs, every active pixel used to
    # trigger a separate diff call, including 100k+ cells in long couplers.
    if mask.shape[2] == 1:
        if available_mib()<550+np.count_nonzero(mask)*256/2**20:
            raise ValueError("几何预览内存不足 / Insufficient RAM for the preview records")
        x, y = np.nonzero(mask[:, :, 0])
        runs = np.empty((len(x), 5), dtype=np.int32)
        runs[:, 0], runs[:, 1], runs[:, 2] = x, y, 0
        runs[:, 3], runs[:, 4] = 1, mask[x, y, 0]
    else:
        changes = mask[:, :, :-1] != mask[:, :, 1:]
        start = mask != 0
        start[:, :, 1:] &= changes
        end = mask != 0
        end[:, :, :-1] &= changes
        if available_mib()<550+np.count_nonzero(start)*256/2**20:
            raise ValueError("几何预览内存不足 / Insufficient RAM for the preview records")
        x, y, lo = np.nonzero(start)
        hi = np.nonzero(end)[2] + 1
        runs = np.column_stack((x, y, lo, hi-lo, mask[x, y, lo]))
    result = dict(shape=list(mask.shape), runs=runs.tolist())
    p = parameters(obj)
    if outlines and p.get("port_cells") and obj.get("axis", "x") == "x" and obj["type"] != "phc_waveguide":
        result["outlines"] = _outlines(obj, p)
    return result
