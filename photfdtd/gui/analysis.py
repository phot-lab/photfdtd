"""Explicit workbench measurements, independent of project and component names."""
from copy import deepcopy
from math import isfinite

import numpy as np

from . import devices, materials
from ._modes import slab_mode

SPECTRUM = {"min_nm", "max_nm", "samples"}
SCHEMA = {
    "rt": {"reflection", "transmission"},
    "focus": {"exit_x", "axis_y", "plane", "focus_nm"},
    "ports": {"input", "outputs", "directions"},
}


def suggest(config, kind):
    """Suggest editable fields even when the drawing is not yet runnable."""
    if not isinstance(config, dict) or not isinstance(kind, str) or kind not in SCHEMA:
        raise ValueError("未知分析类型 / Unknown analysis")
    if kind == "rt":
        return dict(kind=kind, reflection=0, transmission=1)
    try:
        probes = config.get("detectors", [])
        if kind == "focus":
            nx, ny, _ = config.get("shape", [128, 72, 1])
            face = max((o["start"][0]+o["size"][0] for o in config.get("objects", [])),
                       default=nx//2)
            dx = config.get("spacing_nm", 30)
            plane = next((i for i, d in enumerate(probes) if d["position"][0] > face), 0)
            dist = (probes[plane]["position"][0]-face)*dx if probes else 0
            return dict(kind=kind, plane=plane, exit_x=face, axis_y=ny//2,
                        focus_nm=dist if dist > 0 else 1500)
        src = config.get("sources", [{}])[0]
        sx, sy, _ = src.get("position", [0, 0, 0])
        middle = sy+src.get("size", [1, 1, 1])[1]//2
        lines = [i for i, d in enumerate(probes) if d.get("type") == "line"]
        inlet = next((i for i in lines if sx < probes[i]["position"][0]
                      < config.get("shape", [128])[0]//2 and
                      probes[i]["position"][1] <= middle <
                      probes[i]["position"][1]+probes[i]["size"][1]), len(probes))
        if (inlet == len(probes) and (config.get("optical") == "ring" or
                (config.get("capture", {}).get("kind") == "ports" and input_probe(config)))):
            inlet = -1
        out = [i for i in lines if i != inlet][:8]
        directions = [1 if probes[i]["position"][0] > config.get("shape", [128])[0]//2
                      else -1 for i in out]
        return dict(kind=kind, input=inlet, outputs=out or [inlet+1], directions=directions or [1])
    except (KeyError, TypeError, IndexError, AttributeError, ValueError):
        if kind == "focus":
            return dict(kind=kind, plane=0, exit_x=64, axis_y=36, focus_nm=1500)
        return dict(kind=kind, input=0, outputs=[1], directions=[1])


def input_probe(config):
    """Return an optional y-directed probe lying within the launch lead."""
    if "_mesh_input" in config:
        return config["_mesh_input"]
    try:
        src = config["sources"][0]
        if (src.get("profile") != "mode" or src["type"] != "line"
                or src["size"][0] != 1 or src["size"][1] < 3):
            return None
        x, y, z = src["position"]
        stop = min([config["shape"][0]-config["pml"]] + [
            edge for obj in config["objects"]
            for edge in (obj["start"][0], obj["start"][0]+obj["size"][0]) if edge > x])
        target = min(stop-2, x+max(2, round(780/config["spacing_nm"])))
        if target < x+2:
            return None
        return dict(name="Input mode", type="line", position=[target, y, z],
                    size=src["size"].copy(), component="Ey")
    except (KeyError, TypeError, IndexError, AttributeError, ZeroDivisionError, ValueError):
        return None


def _number(v):
    return type(v) in (int, float) and -1.e12 < v < 1.e12 and isfinite(v)


def _index(v, n):
    return type(v) is int and 0 <= v < n


def check_fields(c):
    a = c["analysis"]
    kind = a.get("kind") if isinstance(a, dict) else None
    if not isinstance(kind, str) or kind not in SCHEMA:
        raise ValueError("未知分析类型 / Unknown analysis")
    required = SCHEMA[kind] | {"kind"}
    optional = set() if kind == "focus" else SPECTRUM.copy()
    if kind != "ports":
        optional.add("reference_keep")
    if not required <= a.keys() <= (required | optional):
        raise ValueError("测量字段不完整或不支持 / Check analysis fields")
    if a.keys() & SPECTRUM:
        center = c["sources"][0]["wavelength_nm"]
        if not (SPECTRUM <= a.keys() and _number(a["min_nm"]) and _number(a["max_nm"])
                and .8*center <= a["min_nm"] < a["max_nm"] <= 1.3*center
                and type(a["samples"]) is int and 2 <= a["samples"] <= 401):
            raise ValueError("波段限制 0.8–1.3 倍中心波长，2–401 点 / "
                             "Use 0.8–1.3 times the carrier wavelength and 2–401 samples")
    keep = a.get("reference_keep", [])
    if (not isinstance(keep, list) or not all(_index(i, len(c["objects"])) for i in keep)
            or len(set(keep)) != len(keep)):
        raise ValueError("请检查参考结构索引 / Check reference object indices")
    if kind == "focus" and (not _index(a["exit_x"], c["shape"][0])
                             or not _index(a["axis_y"], c["shape"][1])
                             or not _index(a["plane"], len(c["detectors"]))):
        raise ValueError("焦点监测坐标无效 / Check observation coordinates")
    return kind


def wavelengths(c):
    src, a = c["sources"][0], c["analysis"]
    center = src["wavelength_nm"]
    if src["waveform"] == "continuous" or a["kind"] == "focus":
        return np.array([float(center)])
    if "samples" in a:
        return np.linspace(a["min_nm"], a["max_nm"], a["samples"])
    if a["kind"] == "rt":
        return center*(np.arange(80, 131)/100.)
    span = min(50., center*.05)
    return np.linspace(center-span, center+span, 201)


def reference(c):
    copy = deepcopy(c)
    keep = set(c["analysis"].get("reference_keep", []))
    copy["objects"] = [o for i, o in enumerate(copy["objects"]) if i in keep]
    return copy


def indices(c):
    """Resolve the same last-painted material priority as the FDTD worker."""
    volume = c["shape"][2] > 1
    n = np.full(c["shape"][:2], c["background_n"], dtype=float)
    if "_mesh_edges_nm" in c:
        from .conformal import blocks
        if volume:
            raise ValueError("Only planar guided power is available on a variable mesh")
        for region,eps in blocks(c):
            n[region[:2]] = np.sqrt(eps[:,:,0,1])
        return np.round(n,11)
    for obj in c["objects"]:
        # A 3D R/T reduction can use one transverse sample only after
        # checking that no partial, segmented or curved layer is present.
        if volume and (any(obj["start"][1:]) or obj["size"][1:] != c["shape"][1:]):
            raise ValueError("三维膜层须覆盖完整 YZ 截面 / All layers must span the entire YZ plane")
        x, y, _ = obj["start"]
        w, h, _ = obj["size"]
        target = n[x:x+w, y:y+h]
        tags = devices.mask_for(obj)
        if volume and tags is not None and not np.all(tags == tags[:, :1, :1]):
            raise ValueError("三维膜层横向必须均匀 / Layers must be uniform across YZ")
        if tags is None:
            target.fill(obj["n"])
        else:
            target[tags[:, :, 0] == 1] = obj["n"]
            target[tags[:, :, 0] == 2] = obj.get("n2", 1.46)
    return n


def _det(c, number):
    if not _index(number, len(c["detectors"])):
        raise ValueError("探测器索引无效 / Select an existing detector")
    d = c["detectors"][number]
    if d.get("type") == "current" or d.get("size", [1])[0] != 1:
        raise ValueError("请选择单个 x 截面的场探测器 / Use a field probe in one x plane")
    return d


def _rt(c, n):
    a, src = c["analysis"], c["sources"][0]
    r, t = (_det(c, a[k])["position"][0] for k in ("reflection", "transmission"))
    if (src.get("profile", "plane") != "plane" or src["position"][1] != 0
            or src["size"][1] != c["shape"][1] or not src["position"][0] < r < t
            or not np.all(n == n[:, :1]) or not np.all(n[:r+2] == n[0, 0])
            or not np.all(n[t-1:] == n[-1, 0])):
        raise ValueError("R/T 需要全宽均匀 Ey 线源和横向均匀层。按 +x 排列源、R、样品、T，"
                         "探测面两侧须同质，基底延伸到右边界 / Use full-width normal incidence, "
                         "uniform layers, and homogeneous leads ordered source, R, sample, T")
    if a.get("reference_keep"):
        ref = indices(reference(c))
        if not np.all(ref == ref[:, :1]) or not np.all(ref[:r+2] == n[0, 0]):
            raise ValueError("参考结构不满足法向分层条件 / Reference must preserve a uniform incident lead")
    elif n[0, 0] != c["background_n"]:
        raise ValueError("请在参考结构中保留入射介质 / Keep the incident medium in the reference")


def _focus(c, n):
    a, src, p = c["analysis"], c["sources"][0], c["pml"]
    x, y = n.shape
    face, row = a["exit_x"], a["axis_y"]
    probe = _det(c, a["plane"])["position"][0]
    if not (_index(face, x) and _index(row, y) and src.get("profile") == "gaussian"
            and src["position"][0] < face < probe < x-p and p <= row < y-p
            and _number(a["focus_nm"]) and 0 < a["focus_nm"] <= (x-p-1-face)*c["spacing_nm"]
            and np.all(n[:src["position"][0]+1] == c["background_n"])
            and np.all(n[face:] == n[-1, 0])):
        raise ValueError("聚焦分析需要高斯 Ey 线源、非吸收区内的观察轴、均匀出射区域和可见设计焦面 / "
                         "Use a Gaussian Ey line, a valid axis, uniform exit region and an in-range focus")
    if a.get("reference_keep"):
        ref = indices(reference(c))
        if (not np.all(ref[:src["position"][0]+1] == c["background_n"])
                or not np.all(ref[face:] == ref[-1, 0])):
            raise ValueError("参考结构需保持入射和出射区域均匀 / Use homogeneous leads in the reference")


def windows(c):
    a = c["analysis"]
    for i in [a["input"], *a["outputs"]]:
        probe = _det(c, i)
        if probe.get("type") != "line" or probe["size"][1] < 3:
            raise ValueError("导模测量需沿 y 的线探测器 / Select y-directed line detectors")
        x, y, _ = probe["position"]
        yield x, y, y+probe["size"][1]


def check_port_arrival(c, n, positions):
    """Earliest straight-through transit followed by the measurement window.

    The minimum index at each x gives an optimistic propagation estimate.
    A meander, high group index or cavity can still require much longer.
    """
    from .ring import _count
    src = c["sources"][0]
    x0 = src["position"][0]
    last = max(positions)
    delta = 299792458e9*materials._time_step(c)
    step = (np.diff(c["_mesh_edges_nm"][0])[x0:last] if "_mesh_edges_nm" in c
            else c["spacing_nm"])
    optical_nm = np.sum(n[x0:last].min(axis=1)*step)
    window = (_count(c) if src["waveform"] == "continuous" else
              int(np.ceil(8*src["wavelength_nm"]/delta)))
    required = int(np.ceil(optical_nm/delta)) + window
    if c["steps"] < required:
        raise ValueError(f"端口到波后需留出完整分析窗，请延长至至少 {required} 步 / "
                         f"Allow port transit and the analysis window (at least {required} steps)")


def _ports(c, n):
    from .ring import _count
    a, src, p = c["analysis"], c["sources"][0], c["pml"]
    ids, signs = a["outputs"], a["directions"]
    if not (src.get("profile") == "mode" and src.get("direction") == 1
            and isinstance(ids, list) and isinstance(signs, list)
            and 1 <= len(ids) == len(signs) <= 8
            and all(type(v) is int and v in (-1, 1) for v in signs)):
        raise ValueError("端口功率需 +x 单向 Ey 导模和 1–8 个带方向的输出 / "
                         "Use a +x Ey mode and 1–8 signed output ports")
    ports = list(windows(c))
    x0, y0, y1 = ports[0]
    sx, sy, _ = src["position"]
    launch = n[sx, sy:sy+src["size"][1]]
    guided = np.flatnonzero(launch > max(launch[0], launch[-1])) + sy
    if not (x0 > sx+1 and guided.size and y0 < guided[0] and guided[-1] < y1-1
            and np.all(n[sx-1:x0+2, y0:y1] == n[sx, y0:y1])):
        raise ValueError("输入探测器须位于激励后同一直段 / Place the input probe in the launch lead after the source")
    dx, dt = c["spacing_nm"]*1.e-9, materials._time_step(c)
    wl = wavelengths(c)
    for i, (x, lo, hi) in enumerate(ports):
        strip = n[x, lo:hi]
        core = strip > max(strip[0], strip[-1])
        if not (p < x < n.shape[0]-p-1 and np.any(core)
                and np.count_nonzero(np.diff(core)) == 2
                and np.all(n[x-1:x+2, lo:hi] == strip)):
            raise ValueError("每个端口需覆盖单独芯层、两侧包层及同质直段 / "
                             "Span a single core with cladding on both sides in a uniform straight lead")
        if i:
            sign = signs[i-1]
            if (sign*(x-x0) <= 0 or any(lo < b and hi > a0 and sign == prev
                    for (_, a0, b), prev in zip(ports[:i], [-1, *signs]))):
                raise ValueError("各输出需独立，方向应背离测量区 / "
                                 "Use disjoint output windows directed away from the device")
        eps = strip**2
        if c.get("conformal"):
            from .conformal import guide_profile
            eps = guide_profile(c,x,lo,hi)
        from .mesh import transverse
        widths = transverse(c,x,lo,hi)
        for nm in {wl[0], wl[-1]}:
            slab_mode(eps, dx, dt, nm*1.e-9, in_plane=True, average=c.get("yee_average", False),
                      widths=widths)
    check_port_arrival(c, n, (x for x, _, _ in ports))
    count = _count(c)
    samples = 2*count*sum(hi-lo for _, lo, hi in ports)
    if count > c["steps"]:
        raise ValueError("端口时间窗不足或超过采样上限 / Invalid port time window or too many samples")
    from .ring import port_bytes
    return port_bytes(c, samples)*(1 if c["backend"] == "numpy" else 2) + count*16*32


def valid_source(c, kind):
    src = c["sources"][0]
    if c["shape"][2] == 1:
        return src["type"] == "line" and src["size"][0] == 1
    return (kind == "rt" and c["shape"][2] >= 3 and src["type"] == "plane"
            and not any(src["position"][1:]) and src["size"] == [1, *c["shape"][1:]])


def check(c):
    kind = check_fields(c)
    src = c["sources"][0]
    if (not valid_source(c, kind) or c["shape"][1] < 3 or not c["pml"]
            or len(c["sources"]) != 1
            or src["polarization"] != "y" or not src["amplitude"]
            or c.get("background_k") or any(o.get("k") for o in c["objects"])):
        raise ValueError("测量需要无损结构、PML 和一条 Ey 线源，三维 R/T 需完整 YZ 面源 / "
                         "Use a lossless device, PML and one Ey line or a full YZ plane for 3D R/T")
    if c["steps"]*materials._time_step(c)*299792458 < (20 if kind == "ports" else 10)*src["wavelength_nm"]*1e-9:
        raise ValueError("测量时窗过短 / Extend the measurement window")
    n = indices(c)
    if wavelengths(c).min() <= 2*c["spacing_nm"]*n.max():
        raise ValueError("网格无法分辨最短介质波长 / Mesh too coarse for the shortest material wavelength")
    if kind == "ports":
        return _ports(c, n)
    if kind == "rt":
        _rt(c, n)
    else:
        _focus(c, n)
    from .optics import check_arrival
    check_arrival(c, n)
    return 0
