"""Project format shared by the HTTP service and isolated FDTD worker."""
import json
import math
import time
import warnings
from . import devices, materials

BACKENDS = ("numpy", "torch.float32", "torch.float64", "torch.cuda.float32", "torch.cuda.float64")
FIELD_COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "|E|", "|H|")


def channels(item):
    return FIELD_COMPONENTS + (("I",) if item.get("type") == "current" else ())


DEFAULT = dict(
    name="硅条形波导", shape=[128, 72, 40], spacing_nm=40, background_n=1.444,
    pml=6, schema_version=2, steps=900, backend="numpy",
    objects=[dict(name="硅芯", type="waveguide", start=[0, 30, 17], size=[128, 12, 6],
                  material="Si", n=3.4757, k=0.)],
    sources=[dict(name="S1", type="plane", position=[16, 6, 6], size=[1, 60, 28],
                  polarization="y", profile="mode",
                  wavelength_nm=1550, amplitude=1, waveform="continuous")],
    detectors=[dict(name="D1", position=[102, 36, 20], component="Ey")],
)


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def save(path, value):
    """Readers see either the previous or the complete new JSON document."""
    temp = path.with_suffix(".tmp")
    temp.write_text(dumps(value), encoding="utf-8")
    # Windows can temporarily deny replacement while a status poll is
    # reading the previous snapshot. Never remove the last valid snapshot.
    for retry in range(8):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if retry == 7:
                raise
            time.sleep(min(.002 * 2**retry, .05))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value, label, lo, hi, integer=False):
    if (type(value) not in ((int,) if integer else (int, float))
            or not lo <= value <= hi):
        raise ValueError(f"{label} 必须是 {lo} 到 {hi} 之间的{'整数' if integer else '数值'}")
    return value


def vector(values, label, lo):
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"{label} 需要三个整数 [x, y, z]")
    return [number(x, label, lo, 32_000_000, True) for x in values]


def check_keys(item, template, label, optional=()):
    if (not isinstance(item, dict) or not item.keys() >= template.keys() - set(optional)
            or (item.keys() - template.keys()) - set(optional)):
        raise ValueError(f"{label} 需要以下字段 / Check required fields: {', '.join(template)}")
    name = item["name"]
    if (not isinstance(name, str) or not name.strip() or not name.isprintable()
            or len(name) > 80):
        raise ValueError(f"{label} 的名称需为 1 至 80 个可打印字符")


def validate_object(item, shape=None, dx=None):
    is_gds = isinstance(item, dict) and item.get("type") == "gds"
    check_keys(item, DEFAULT["objects"][0], "器件",
               ("axis", "params", "n2", "material", "k") + (("gds",) if is_gds else ()))
    devices.parameters(item)
    start = vector(item["start"], "起点", 0)
    size = vector(item["size"], "尺寸", 1)
    if math.prod(size)>32_000_000:
        raise ValueError("器件超过 3200 万格 / Object exceeds 32M cells")
    if shape and any(a + b > n for a, b, n in zip(start, size, shape)):
        raise ValueError("器件超出网格范围 / Object extends outside the grid")
    number(item["n"], "n", 1, 100)
    number(item.get("n2", 1.46), "n2", 1, 100)
    if is_gds:
        from . import _gds_mesh
        _gds_mesh.validate(item, dx, shape)
        _gds_mesh.raster(item)


def _check_region(label, item, shape, pml, pos, size, periodic_y=False):
    """Require the entire probe/source stencil to be outside the PML."""
    kind = item.get("type", "point")
    previous = kind in ("current", "soft")
    modal = item.get("profile") == "mode" and (
        kind == "plane" or kind == "line" and item.get("direction", 0))
    for axis, start, span, cells in zip("xyz", pos, size, shape):
        # A collapsed axis contributes a single sample without absorbing
        # cells. Active axes still need their stencil neighbours at PML=0.
        margin = pml if cells > 1 and not (periodic_y and axis in ("y", "z")) else 0
        adjacent = int(bool(modal and cells > 1 and span == 1))
        paired = kind == "plane" and not modal and span == 1 and cells > 1
        low = margin + max(int(previous and cells > 1), adjacent, int(paired))
        stop = cells - margin - adjacent
        if start >= low and start + span <= stop:
            continue
        if low + span > stop:
            raise ValueError(
                f"{label} 的 {axis} 轴无可用起点，长度 {span} 格，可用 {max(0, stop-low)} 格。"
                f"请缩短跨度或扩大网格，避开 PML / {label} {axis} spans {span} cells, "
                f"only {max(0, stop-low)} available outside PML with required neighbours")
        raise ValueError(
            f"{label} 的 {axis} 轴采样区域含相邻格必须避开 PML，起点范围 "
            f"[{low}, {stop-span}]，当前 {start} / {label} {axis} must stay outside PML "
            f"including neighbours. Start in [{low}, {stop-span}], got {start}")


def validate(c, *, _remeshing=False, _allow_layout=False):
    """Reject unsupported models before allocating any field buffers."""
    check_keys(c, DEFAULT, "项目", ("background_material", "background_k", "pml_model", "schema_version",
                                  "yee_average", "phase_fit", "conformal", "conformal_tensor", "mesh_regions",
                                  "_physical", "optical", "analysis", "capture", "symmetry"))
    if "mesh_regions" in c and not isinstance(c["mesh_regions"],list):
        raise ValueError("网格区域应为列表 / Mesh regions must be a list")
    if "analysis" in c and ("optical" in c or not isinstance(c["analysis"], dict)):
        raise ValueError("请选择一种测量方式 / Use either analysis or legacy optical settings")
    if "capture" in c and (not isinstance(c["capture"], dict) or "optical" in c or "analysis" in c):
        raise ValueError("采集计划不能与旧分析同时设置 / Use one recording plan")
    periodic_y = (c.get("optical") in ("tff", "grating") or
                  c.get("analysis", c.get("capture", {})).get("kind") == "rt")
    if "_physical" in c:
        from .remesh import check_anchor
        check_anchor(c["_physical"])
    if type(c.get("yee_average", False)) is not bool:
        raise ValueError("yee_average 必须是布尔值 / Expected boolean yee_average")
    if type(c.get("phase_fit",False)) is not bool:
        raise ValueError("phase_fit 必须是布尔值 / Expected boolean phase_fit")
    if type(c.get("conformal", False)) is not bool:
        raise ValueError("conformal 必须是布尔值 / Expected boolean conformal")
    if type(c.get("conformal_tensor",False)) is not bool:
        raise ValueError("conformal_tensor 必须是布尔值 / Expected boolean conformal_tensor")
    version = c.get("schema_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("项目格式版本不支持 / Unsupported project version")
    if "pml_model" in c and c["pml_model"] not in ("matched", "legacy"):
        raise ValueError("PML 模型无效 / Unknown PML model")
    if version < 2 or "pml_model" in c:
        # Only migrate input copies. Saved results and their original metadata
        # are historical records and must remain unchanged.
        c = dict(c, schema_version=2)
        if c.pop("pml_model", "legacy") == "legacy" and c["pml"]:
            warnings.warn("旧项目已迁移至匹配 PML，重新计算可能改变反射和场分布。 / "
                          "Migrated to matched PML. Reflections and fields may change on rerun.",
                          RuntimeWarning, stacklevel=2)
    if c["backend"] not in BACKENDS:
        raise ValueError("不支持该计算后端")
    shape = vector(c["shape"], "网格尺寸", 1)
    x, y, z = shape
    if c.get("conformal_tensor") and (not c.get("conformal") or z != 1 or periodic_y):
        raise ValueError("非对角耦合仅支持非周期 XY 共形网格 / Coupling requires a non-periodic XY conformal grid")
    cells = x * y * z
    if sum(n > 1 for n in shape) < 2 or cells > 32_000_000:
        raise ValueError("请使用二维或三维网格，总格点数不超过 3200 万")
    dx = number(c["spacing_nm"], "网格间距 (nm)", 0.01, 1e6)
    number(c["background_n"], "背景折射率", 1, 100)
    steps = number(c["steps"], "仿真步数", 2, 100000, True)
    pml = number(c["pml"], "PML 层数", 0, 128, True)
    if pml == 1 and not _remeshing:
        raise ValueError("PML 至少需要两层，或设为 0 / Use at least two PML layers, or zero")
    if any(n > 1 and n <= 2 * pml for n in (shape[:1] if periodic_y else shape)):
        raise ValueError("每个有效轴的网格数必须大于两侧 PML 层数之和")

    raw_samples = 0
    soft_samples = 0
    mode_area = 0
    for key, capacity in (("objects", 256), ("sources", 32), ("detectors", 64)):
        group = c[key]
        if not isinstance(group, list) or len(group) > capacity:
            raise ValueError(f"{key} 需为数组，最多 {capacity} 项")
        if key == "sources" and not group:
            if (not _allow_layout or not any(o["type"] == "gds" for o in c["objects"])
                    or any(k in c for k in ("optical", "capture", "analysis", "symmetry"))):
                raise ValueError("至少需要一个激励源 / Add a source before running FDTD")
        if key == "detectors" and len(group) * steps > 500000:
            raise ValueError("探测器总采样数不能超过 50 万")
        excited = []
        for i, item in enumerate(group):
            label = f"{key}[{i}]"
            if key == "objects":
                validate_object(item, shape, dx)
                continue
            extra = ("size", "type", "component") if key == "detectors" else ("size", "profile", "samples", "phase_deg", "direction")
            check_keys(item, DEFAULT[key][0], label, extra)
            kind = item.get("type", "point")
            pos = vector(item["position"], "位置", 0)
            size = vector(item.get("size", [1, 1, 1]), "size", 1)
            extent = sum(n > 1 for n in size)
            if not isinstance(kind, str) or extent != dict(point=0, soft=0, current=0,
                                                           line=1, plane=2, block=extent).get(kind):
                raise ValueError(f"{label} 尺寸和类型不符 / Check source or detector dimensions")
            _check_region(label, item, shape, pml, pos, size, periodic_y)
            if key == "detectors":
                if (kind not in ("point", "line", "block", "current")
                        or item.get("component", "Ez") not in channels(item)):
                    raise ValueError(f"{label} 探测模式无效 / Invalid probe or field component")
                if kind in ("line", "block"):
                    raw_samples += size[0] * size[1] * size[2] * steps
                    if raw_samples > 16_000_000:
                        raise ValueError("逐格探测样本超过 1600 万 / Too many probe samples")
                continue
            pol = item["polarization"]
            if kind not in ("point", "line", "plane", "soft") or pol not in ("x", "y", "z"):
                raise ValueError(f"{label} 类型或偏振无效 / Invalid source type or polarization")
            if kind == "plane" and size["xyz".index(pol)] == 1:
                raise ValueError("面源偏振必须平行于源面 / Plane source polarization must lie in plane")
            if kind == "plane" and 1 in shape:
                raise ValueError("二维模型请使用线源 / Plane sources require a 3D grid")
            if kind == "soft":
                samples = item.get("samples")
                if pol != "z" or not isinstance(samples, list) or not 1 <= len(samples) <= steps:
                    raise ValueError("软源要求 z 偏振及有效电压序列 / Use z-polarization and 1..steps voltage samples")
                for v in samples:
                    number(v, "V", -1e12, 1e12)
                soft_samples += steps
            components = {pol}
            direction = item.get("direction", 0)
            if (type(direction) is not int or direction not in (-1, 0, 1)
                    or (direction and (kind != "line" or item.get("profile") != "mode"))):
                raise ValueError("方向仅用于模式线源 / Direction requires a modal line source")
            if item.get("profile") == "mode":
                from ._modes import mode_axes, vector_axes
                for obj in c["objects"]:
                    if obj["type"] == "hc_arf" and all(
                            a < b + m and b < a + n
                            for a, n, b, m in zip(pos, size, obj["start"], obj["size"])):
                        raise ValueError("空芯反谐振光纤需要泄漏模求解，请改用独立馈入段 / "
                                         "No hollow-core leaky-mode solver. Use a separate input guide")
                if kind == "plane":
                    u, v, _ = vector_axes(shape, item, pml)
                    components = {"xyz"[u], "xyz"[v]}
                    mode_area = max(mode_area, size[u] * size[v])
                else:
                    mode_axes(shape, item)
            elif item.get("profile", "plane") not in ("plane", "gaussian"):
                raise ValueError("空间分布无效 / Invalid spatial profile")
            number(item.get("phase_deg", 0), "phase_deg", -360, 360)
            if item["waveform"] not in ("continuous", "gaussian"):
                raise ValueError(f"{label} 波形需为 continuous 或 gaussian")
            number(item["amplitude"], "振幅", -1e12, 1e12)
            number(item["wavelength_nm"], "波长 (nm)", 2 * dx, 1e9)
            for other, span, occupied in excited:
                if occupied & components and all(a < b + m and b < a + n
                                            for a, n, b, m in zip(pos, size, other, span)):
                    raise ValueError("同偏振源不能重叠 / Sources of equal polarization cannot overlap")
            excited.append((pos, size, components))

    if not c["sources"]:
        # Layout drafts have a material lookup wavelength but no excitation.
        wavelengths = {o["gds"]["wavelength_nm"] for o in c["objects"] if o["type"] == "gds"}
        if len(wavelengths) != 1:
            raise ValueError("材料查表波长不一致 / Inconsistent layout lookup wavelengths")
        c = materials.resolve_config(dict(c, sources=[dict(wavelength_nm=wavelengths.pop())]))
        c["sources"] = []
    else:
        c = materials.resolve_config(c)
    if c.get("conformal"):
        if c.get("symmetry"):
            raise ValueError("共形界面暂不支持镜像缩域 / Conformal interfaces require the full domain")
        if c.get("background_k") or any(obj.get("k") for obj in c["objects"]):
            raise ValueError("共形界面仅适用于无损模型 / Conformal interfaces require a lossless grid")
        from .conformal import check
        check(c)
    _,fit_info = materials.phase_materials(c)
    design = c
    mesh_info = None
    if c.get("mesh_regions") and not _remeshing:
        from .mesh import map_config
        for det in c["detectors"]:
            det.setdefault("component", "E" + c["sources"][0]["polarization"] if c["sources"] else "Ez")
        for obj in c["objects"]:
            if obj["type"] != "gds" and devices.BY_TYPE[obj["type"]]["secondary"]:
                obj.setdefault("n2",1.46)
        c,mesh_info = map_config(c)
        shape = c["shape"]
        cells = math.prod(shape)
        raw_samples = steps * sum(math.prod(d["size"]) for d in c["detectors"]
                                  if d.get("type") in ("line","block"))
        if raw_samples > 16_000_000:
            raise ValueError("探测器采样超限。总探测格数×步数超1600万。缩小探测范围或缩短仿真时间。 / "
                             "Detector sample limit exceeded. Refined detector cells × time steps > 16 million. "
                             "Reduce the detector span or shorten the simulation.")
        mode_area = max((math.prod(s["size"]) for s in c["sources"]
                         if s["type"]=="plane" and s.get("profile")=="mode"),default=0)
    ring_bytes = 0
    if "capture" in c:
        from .recordings import check
        check(c, remeshing=_remeshing)
    elif "analysis" in c:
        from .analysis import check, check_fields
        if _remeshing:
            # A new grid or time step may fix the old measurement. Validate
            # all physical conditions on the resulting project, unconditionally.
            check_fields(c)
        else:
            ring_bytes = check(c)
    elif c.get("optical") == "ring":
        from .ring import check
        ring_bytes = check(c)
    elif "optical" in c:
        from .optics import check
        check(c)
    if c.get("yee_average") and (c.get("background_k") or any(obj.get("k") for obj in c["objects"])):
        raise ValueError("界面平均仅适用于无损模型 / Interface averaging requires a lossless grid")
    for det in c["detectors"]:
        # The legacy field now controls only the initial view.
        det.setdefault("component", "I" if det.get("type") == "current"
                       else "E" + c["sources"][0]["polarization"] if c["sources"] else "Ez")
    for obj in c["objects"]:
        if obj["type"] != "gds" and devices.BY_TYPE[obj["type"]]["secondary"]:
            obj.setdefault("n2", 1.46)

    # Conservative working set, including the Python runtime and output staging.
    word = 4 if c["backend"].endswith("32") else 8
    from .symmetry import check as mirror_check
    mirror = mirror_check(c)
    allocated = mirror["shape"] if mirror else shape
    working_cells = math.prod(allocated)
    walls = sum((1 if "xyz"[a] in c.get("symmetry", {}) else 2) * pml * (working_cells // n)
                for a,n in enumerate(allocated[:1] if periodic_y else allocated) if n > 1)
    samples = len(c["detectors"]) * steps
    mib = 2**20
    runtime = 220 if c["backend"] == "numpy" else 620
    # Six signed fields per cell, one host copy for device probes, and
    # bounded scratch while reducing vector magnitudes and writing NPZ.
    data = ((working_cells * 20 + walls * 10 + (8 if c["backend"] == "numpy" else 14) * raw_samples)
            * word + samples * 512 + soft_samples * 1024)
    # SuperLU and ARPACK workspaces for the largest sequential 3D source
    # solve. Account for double-precision CPU storage on every backend.
    extra = 0
    details = {"phase_fit":fit_info} if fit_info else {}
    if not _remeshing and ("optical" in c or "analysis" in c or "capture" in c):
        from .recordings import budget, describe, kind, storage
        scratch, extra = budget(c)
        ring_bytes = max(ring_bytes, scratch)
        if kind(c) == "ports":
            plan = storage(c, describe(c), raw_samples)
            details.update(recording=plan, temporary_mib=plan["temporary_mib"])
            if plan["streamed"]:
                data -= (8 if c["backend"] == "numpy" else 14)*raw_samples*word
                ring_bytes = plan["working_mib"]*mib
        if c.get("optical") in ("tff", "grating") or c.get("analysis", {}).get("kind") == "rt":
            extra += steps*8*8
    if not details and raw_samples:
        from ._spool import STREAM_AT
        size = 6*raw_samples*word
        if size >= STREAM_AT:
            # Large field monitors follow the same bounded worker path
            # as guided-port recordings, without creating an optical plan.
            chunk = min(2048, max(1, (12*mib)//(size//steps)))
            data -= (8 if c["backend"] == "numpy" else 14)*raw_samples*word
            data += max(32*mib, 3*size//steps)
            details.update(temporary_mib=math.ceil(size/mib), recording=dict(
                kind="fields", sample_count=steps, samples=6*raw_samples,
                chunk_steps=chunk, streamed=True, temporary_mib=math.ceil(size/mib)))
    if mirror:
        details["symmetry_info"] = mirror
        data += 3*cells + 9*word*min(cells,max(1 << 18,shape[1]*shape[2]))
    data += mode_area*16384 + ring_bytes
    if c.get("conformal"):
        # Geometry slabs hold both the transverse span and extrusion axis.
        details["conformal_mib"] = 48 + math.ceil(96 * working_cells / min(allocated) / mib)
        if c.get("conformal_tensor"):
            details["conformal_mib"] += math.ceil((56*cells+1600*min(cells,65536))/mib)
        data += details["conformal_mib"] * mib
    if mesh_info is not None:
        details["mesh"] = mesh_info
    return dict(config=design, **details, estimated_mib=runtime + math.ceil(data / mib),
                output_mib=math.ceil(((6 * cells + 10 * samples + 7 * raw_samples) * word
                                      + samples * 100 + extra) / mib))
