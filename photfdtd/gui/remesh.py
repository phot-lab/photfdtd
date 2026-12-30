"""Change resolution without changing design units or accumulating drift.

Coordinates are measured from the low cell face. Geometry and sampled
intervals have half-open bounds. A zero-dimensional sample on an active
axis is located at the center of its chosen cell. A collapsed axis has no
physical span. The metadata records target and last realization separately
so an edit can establish a new target without resetting unrelated axes.
"""
from copy import deepcopy
import math

import numpy as np

from . import devices, materials
from .project import dumps, number, validate


def _round(value):
    return math.floor(value + .5 + 1.e-10)


def _dt(c):
    return materials._time_step(c) * 1.e15


def _point(item, axis):
    return item.get("size", [1]*3)[axis] == 1


def _point_offset(c, group, index, axis):
    if group == "sources" and "xyz"[axis] in c.get("symmetry", {}):
        # The driven tangential E node lies on the lower cell boundary.
        return .5 if c["sources"][index]["polarization"] == "xyz"[axis] else 0.
    # Focus plots measure distance between two indexed Ey planes. Keep
    # their separation on the same grid convention when changing dx.
    analysis = c.get("analysis", {})
    if group == "detectors" and axis == 0 and (
            c.get("optical") == "fwg" and index == 0
            or analysis.get("kind") == "focus" and index == analysis["plane"]):
        return 0.
    return .5


def _key(group, index, item):
    return f"{group[0]}{index}.{item.get('type', 'point')}.{item.get('axis', 'x')}."


def _values(c):
    """Compact snapshot of physical dimensions only. No fields or masks."""
    dx = c["spacing_nm"]
    values = dict(pml=c["pml"]*dx, duration=c["steps"]*_dt(c))
    if c.get("analysis", {}).get("kind") == "focus":
        values["focus.exit_x"] = c["analysis"]["exit_x"]*dx
        values["focus.axis_y"] = (c["analysis"]["axis_y"]+.5)*dx
    for a, n in enumerate(c["shape"]):
        values[f"domain{a}"] = dx*n if n > 1 else 0.
    for group in ("objects", "sources", "detectors"):
        for i, item in enumerate(c[group]):
            prefix = _key(group, i, item)
            obj = group == "objects"
            if obj and item["type"] == "gds":
                continue  # Database contours already store their physical anchor.
            for a, lo in enumerate(item["start" if obj else "position"]):
                if c["shape"][a] == 1:
                    continue
                if not obj and _point(item, a):
                    values[prefix+f"p{a}"] = (lo+_point_offset(c, group, i, a))*dx
                else:
                    values[prefix+f"l{a}"] = lo*dx
                    # A mirrored tangential scalar line spans both terminal
                    # *nodes*. Its last physical point is hi-1, not hi.
                    nodal = (group == "sources" and item["type"] == "line"
                             and "xyz"[a] in c.get("symmetry", {})
                             and item["polarization"] != "xyz"[a])
                    values[prefix+f"h{a}"] = (lo+item["size"][a]-int(nodal))*dx
            if obj:
                for k, v in devices.parameters(item).items():
                    if k.endswith("_cells"):
                        values[prefix+k] = v*dx
    return values


def check_anchor(anchor):
    """Validate saved anchors without recursively parsing another project."""
    bad = "无效物理基准 / Invalid physical reference"
    if (not isinstance(anchor, dict) or set(anchor) != {"version", "fields", "waves"}
            or type(anchor["version"]) is not int or anchor["version"] != 1
            or not isinstance(anchor["fields"], dict) or len(anchor["fields"]) > 6000
            or not isinstance(anchor["waves"], dict) or len(anchor["waves"]) > 32):
        raise ValueError(bad)
    for key, pair in anchor["fields"].items():
        if (not isinstance(key, str) or len(key) > 80 or not isinstance(pair, list)
                or len(pair) != 2 or any(type(x) not in (int, float) or not 0 <= x <= 1.e12
                                        for x in pair)):
            raise ValueError(bad)
    for key, wave in anchor["waves"].items():
        if (not isinstance(key, str) or not isinstance(wave, list) or len(wave) != 2
                or type(wave[0]) not in (float, int) or not 1.e-8 < wave[0] < 1.e6
                or not isinstance(wave[1], list) or not 1 <= len(wave[1]) <= 100000
                or any(type(x) not in (float, int) or not -1.e12 <= x <= 1.e12 for x in wave[1])):
            raise ValueError(bad)


def _targets(c, actual):
    old = c.get("_physical", {}).get("fields", {})
    targets = {}
    for k, now in actual.items():
        pair = old.get(k)
        if pair and math.isclose(pair[1], now, rel_tol=1e-12, abs_tol=1e-12):
            unit = _dt(c) if k == "duration" else c["spacing_nm"]
            if abs(pair[0]-now) > 2*unit + 1.e-9:
                raise ValueError("物理基准与当前网格不符 / Invalid physical reference for " + k)
            targets[k] = pair[0]
        else:
            targets[k] = now
    return targets


def _legacy_cw(item):
    return (item["type"] != "soft" and item["waveform"] == "continuous"
            and not (item.get("profile") == "mode"
                     and (item["type"] == "plane" or item.get("direction"))))


def report(config):
    actual = _values(config)
    targets = _targets(config, actual)
    dt = _dt(config)
    errors = {k: abs(targets[k]-v) for k, v in actual.items() if k != "duration"}
    for key, low in actual.items():
        if key[-2:-1] == "l" and key[-1] in "012":
            high = key[:-2]+"h"+key[-1]
            errors[key[:-2]+"size"+key[-1]] = abs(
                actual[high]-low-(targets[high]-targets[key]))
    maximum = max(errors.values())
    notes = []
    if maximum > 1.e-8:
        notes.append(dict(zh=f"格点量化后，坐标或参数最大偏差 {maximum:.6g} nm",
                          en=f"Largest coordinate or parameter rounding error: {maximum:.6g} nm"))
    delta = actual["duration"] - targets["duration"]
    if abs(delta) > 1.e-9:
        notes.append(dict(zh=f"整步时长偏差 {delta:+.6g} fs",
                          en=f"Whole-step duration error: {delta:+.6g} fs"))
    for i, item in enumerate(config["sources"]):
        if not _legacy_cw(item) or config.get("optical") or config.get("analysis") or config.get("capture"):
            continue
        wavelength = item["wavelength_nm"]
        step_nm = 299.792458*dt
        legacy = _round(wavelength/step_nm)*step_nm
        if not math.isclose(legacy, wavelength, rel_tol=1.e-10):
            notes.append(dict(
                zh=f"源 {i+1} 使用设定波长 {wavelength:g} nm，旧版按整步计算为 {legacy:.7g} nm",
                en=f"Source {i+1}: {wavelength:g} nm requested, {legacy:.7g} nm with legacy cycle rounding"))
    return dict(shape_nm=[targets[f"domain{a}"] for a in range(3)],
                actual_shape_nm=[actual[f"domain{a}"] for a in range(3)],
                pml_nm=targets["pml"], actual_pml_nm=actual["pml"],
                duration_fs=targets["duration"], actual_duration_fs=actual["duration"],
                dt_fs=dt, last_e_fs=(config["steps"]-1)*dt,
                last_h_fs=(config["steps"]-.5)*dt, max_error_nm=maximum, notes=notes)


def _sample(wave, dt, steps):
    old_dt, values = wave
    if math.isclose(dt, old_dt, rel_tol=1e-12):
        return values[:steps]
    # The worker supplies zero after the last voltage sample. Interpolate
    # through that first zero to keep the pulse support on the time axis.
    count = min(steps, math.ceil(len(values)*old_dt/dt - 1.e-10))
    return np.interp(np.arange(max(1, count))*dt, np.arange(len(values)+1)*old_dt,
                     values+[0.], right=0.).tolist()


def _regions(c, ref, dx):
    if c.get("analysis", {}).get("kind") == "focus":
        c["analysis"]["exit_x"] = _round(ref["focus.exit_x"]/dx)
        c["analysis"]["axis_y"] = _round(ref["focus.axis_y"]/dx-.5)
    for group in ("objects", "sources", "detectors"):
        for i, item in enumerate(c[group]):
            obj = group == "objects"
            if obj and item["type"] == "gds":
                from ._gds_mesh import remesh as remesh_layer
                remesh_layer(item, dx)
                continue
            prefix = _key(group, i, item)
            pos = item["start" if obj else "position"]
            for a, n in enumerate(c["shape"]):
                if n == 1:
                    continue
                if not obj and _point(item, a):
                    # Equidistant samples choose the higher center except
                    # at the upper exterior boundary.
                    offset = _point_offset(c, group, i, a)
                    pos[a] = min(n-1, _round(ref[prefix+f"p{a}"]/dx-offset))
                    if group == "sources" and "xyz"[a] in c.get("symmetry", {}):
                        pos[a] = n//2
                else:
                    lo = _round(ref[prefix+f"l{a}"]/dx)
                    hi = _round(ref[prefix+f"h{a}"]/dx)
                    if obj:
                        # A centered splitter must stay on the same mirror plane
                        # as the source. Independent rounding can shift it by
                        # half a cell on odd transverse domains.
                        normal = "xyz".index(item.get("axis", "x"))
                        transverse = int(normal == 0)
                        symmetric = (a == transverse and item["type"] in
                                     ("ysplitter", "mmi", "taper", "phc_waveguide", "fwg"))
                    else:
                        symmetric = item.get("profile") == "mode" or c.get("optical") == "fwg"
                    if symmetric and math.isclose(
                            ref[prefix+f"l{a}"]+ref[prefix+f"h{a}"], ref[f"domain{a}"], abs_tol=1e-8):
                        hi = n-lo
                    if "xyz"[a] in c.get("symmetry", {}):
                        domain = ref[f"domain{a}"]
                        if obj:
                            # Quantize the far side *from* its own outer
                            # boundary. Independent round-half-up can move
                            # one of two symmetric material interfaces.
                            def mirrored(value):
                                return (n-_round((domain-value)/dx)
                                        if value > domain/2 else _round(value/dx))
                            lo, hi = (mirrored(ref[prefix+f"{k}{a}"]) for k in ("l","h"))
                        elif group == "sources":
                            shift = int(item["type"] != "plane" and item["polarization"] != "xyz"[a])
                            lo = max(lo, c["pml"]+shift)
                            hi = n+shift-lo
                    if not obj and not (group == "sources" and "xyz"[a] in c.get("symmetry", {})):
                        # A source or monitor can terminate precisely on
                        # the old inner PML face. Quantizing N and PML
                        # separately can displace that face by one cell.
                        # Only follow the face if the physical PML target
                        # was unchanged. Explicit enlargement must validate.
                        target = ref[f"domain{a}"] - ref["pml"]
                        periodic = a in (1, 2) and (c.get("optical") in ("tff", "grating") or
                                               c.get("analysis", c.get("capture", {})).get("kind") == "rt")
                        if not periodic and math.isclose(ref[prefix+f"h{a}"], target, abs_tol=1e-8):
                            hi = n - c["pml"]
                    if hi-lo < (1 if obj else 2):
                        raise ValueError(f"{group}[{i}] 的跨度无法保留 / "
                                         f"{group}[{i}] extent collapses on {'xyz'[a]}")
                    pos[a], item["size"][a] = lo, hi-lo
            if obj:
                schema = devices.BY_TYPE[item["type"]]["params"]
                for k, value in devices.parameters(item).items():
                    if not k.endswith("_cells") or not value:
                        continue
                    target = ref[prefix+k]/dx
                    scaled = _round(target) if schema[k]["step"] == 1 else target
                    if not scaled:
                        raise ValueError(f"{k} 小于可表示尺寸 / Grid cannot resolve {k}")
                    if k in item.get("params", {}) or scaled != value:
                        item.setdefault("params", {})[k] = scaled


def _runs(values):
    edges = np.diff(np.r_[False, values.astype(bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def _facets(item):
    """Only inspect the two port faces of a planar component."""
    p = devices.parameters(item)
    axis = "xyz".index(item.get("axis", "x"))
    cross = int(axis == 0)
    length, width = item["size"][axis], item["size"][cross]
    if item["type"] == "phc_waveguide":
        tags = devices.prepare(item)[:, 0, :].T
        return _runs(tags[0]), _runs(tags[-1])
    x = np.array([.5, length-.5])
    y = np.arange(width)+.5
    cut = np.zeros((2, width), dtype=bool)
    for low, high in devices._bands(item, p, x):
        cut |= (low[:, None] <= y) & (y < high[:, None])
    return _runs(cut[0]), _runs(cut[-1])


def _join_ports(original, c, ref):
    """An attached straight strip must match the same rasterized port."""
    for idx, body in enumerate(c["objects"]):
        kind = body["type"]
        p = devices.parameters(body)
        if not p.get("port_cells"):
            continue
        old = original["objects"][idx]
        a = "xyz".index(body.get("axis", "x"))
        b = int(a == 0)
        if kind in ("mmi", "ysplitter", "taper", "phc_waveguide"):
            # A centered strip has the same parity as the body. Keep
            # mirror pairs centered on an integer or half-integer axis.
            width = body["size"][b]
            if (width-p["port_cells"]) % 2:
                nominal = p["port_cells"]
                target = ref[_key("objects", idx, old)+"port_cells"]/c["spacing_nm"]
                options = [v for v in (nominal-1, nominal+1) if 0 < v <= width]
                if not options:
                    raise ValueError("端口无法表示 / Grid cannot resolve centered ports")
                body["params"]["port_cells"] = min(options, key=lambda v: abs(v-target))
        before, after = _facets(old), _facets(body)
        for axis, transverse, side, first, last in (
                (a, b, 0, before[0], after[0]), (a, b, 1, before[1], after[1])):
            if kind == "arc" and side:
                # A quarter bend exits the low transverse edge.
                axis, transverse, side = b, a, 0
                first = [(old["size"][a]-devices.parameters(old)["port_cells"], old["size"][a])]
                last = [(body["size"][a]-p["port_cells"], body["size"][a])]
            if len(first) != len(last):
                raise ValueError(f"{kind} 端口数量改变 / Port count changes on this grid")
            for j, lead in enumerate(original["objects"]):
                if lead["type"] != "waveguide":
                    continue
                if (lead["start"][axis]+(1-side)*lead["size"][axis] !=
                        old["start"][axis]+side*old["size"][axis]):
                    continue
                u = lead["start"][transverse]-old["start"][transverse]
                pair = (u, u+lead["size"][transverse])
                if pair not in first:
                    continue
                lo, hi = last[first.index(pair)]
                strip = c["objects"][j]
                strip["start"][transverse] = body["start"][transverse]+lo
                strip["size"][transverse] = hi-lo


def remesh(config, spacing_nm, pml_nm=None, duration_fs=None, mesh_regions=None):
    """Validate and return a new project. No changes to the caller on failure."""
    dx = number(spacing_nm, "网格间距 (nm)", .01, 1.e6)
    old = validate(deepcopy(config), _remeshing=True, _allow_layout=True)["config"]
    actual = _values(old)
    ref = _targets(old, actual)
    if pml_nm is not None:
        ref["pml"] = number(pml_nm, "PML (nm)", 0, 1.28e8)
    if duration_fs is not None:
        ref["duration"] = number(duration_fs, "时长 (fs)", 0, 1.e12)
    c = deepcopy(old)
    c.pop("_physical", None)
    c["spacing_nm"] = dx
    if mesh_regions is not None:
        if not isinstance(mesh_regions,list):
            raise ValueError("网格区域应为列表 / Mesh regions must be a list")
        if mesh_regions:
            c["mesh_regions"] = deepcopy(mesh_regions)
        else:
            c.pop("mesh_regions",None)
    shape = [1 if n == 1 else _round(ref[f"domain{a}"]/dx) for a, n in enumerate(old["shape"])]
    for axis in old.get("symmetry", {}):
        a = "xyz".index(axis)
        # A single even tangential node needs even N. A single even
        # normal component lives at a cell centre and needs odd N.
        if any(_point(src,a) or src.get("profile") == "gaussian" for src in old["sources"]):
            if shape[a]%2 != old["shape"][a]%2:
                shape[a] = min((shape[a]-1,shape[a]+1),
                               key=lambda n: abs(n*dx-ref[f"domain{a}"]))
    if any(n > 1 and m < 2 for n, m in zip(old["shape"], shape)):
        raise ValueError("网格过粗导致有效轴退化 / Coarse mesh collapses an active axis")
    if math.prod(shape) > 32_000_000:
        raise ValueError("网格超过限制 / Mesh exceeds 32 million cells")
    c["shape"] = shape
    c["pml"] = _round(ref["pml"]/dx)
    if ref["pml"] and not c["pml"]:
        raise ValueError("正厚度 PML 无法表示 / Cannot resolve positive PML thickness")
    c["steps"] = _round(ref["duration"]/_dt(c))
    number(c["steps"], "仿真步数", 2, 100000, True)
    waves = {}
    if dx != old["spacing_nm"]:
        _regions(c, ref, dx)
        _join_ports(old, c, ref)
        # A positive separation between two objects cannot disappear.
        # In particular, coarse grids must not fuse adjacent waveguides.
        for i, obj in enumerate(old["objects"]):
            for j, other in enumerate(old["objects"][:i]):
                def separated(first, second):
                    return any(a+n < b or b+m < a for a, n, b, m in zip(
                        first["start"], first["size"], second["start"], second["size"]))
                if separated(obj, other) and not separated(c["objects"][i], c["objects"][j]):
                    raise ValueError(f"网格无法分辨器件间隙 / Mesh closes the gap between objects {j+1} and {i+1}")
    for i, item in enumerate(c["sources"]):
        if item["type"] == "soft":
            key = str(i)
            wave = old.get("_physical", {}).get("waves", {}).get(key)
            if wave is None or _sample(wave, _dt(old), old["steps"]) != item["samples"]:
                wave = [_dt(old), item["samples"]]
            waves[key] = wave
            item["samples"] = _sample(wave, _dt(c), c["steps"])
            if any(wave[1]) and not any(item["samples"]):
                raise ValueError("电压信号在新时轴上完全消失 / New sampling misses the entire voltage signal")
    realized = _values(c)
    fields = {k: [ref[k], value] for k, value in realized.items() if k in ref}
    c["_physical"] = dict(version=1, fields=fields, waves=waves)
    result = validate(c, _allow_layout=True)
    result["report"] = report(result["config"])
    if waves:
        result["report"]["notes"].append(dict(
            zh="电压样本按原物理时间轴线性插值，信号窗外补零",
            en="Voltage samples interpolated on the original time axis with zero extension"))
    if len(dumps(result["config"]).encode("utf-8")) > 255*1024:
        raise ValueError("重网格后的项目超过 255 KiB / Remeshed project exceeds 255 KiB")
    return result

