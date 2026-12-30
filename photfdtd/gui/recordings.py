"""Capture optical data once, then reduce the read-only arrays as often as needed.

The measurement describes a quantity. The capture describes the available
fields and their reference, with no monitor pairing or wavelength grid.
"""
from contextlib import nullcontext
from copy import deepcopy
import gc
import json
import math
import os

import numpy as np

from . import _spool, analysis, materials, optics, ring

PROBES = ("trace", "spectrum", "phase", "profile")
LEGACY = {"tff": "rt", "grating": "rt", "fwg": "focus", "ring": "ports"}


class MissingData(ValueError):
    """The requested measurement cannot be recovered from this recording."""


def kind(c):
    if "optical" in c:
        return LEGACY.get(c["optical"])
    return c.get("analysis", c.get("capture", {})).get("kind")


def _window(det):
    x, lo, _ = det["position"]
    return [x, lo, lo+det["size"][1]]


def _detector(window):
    x, lo, hi = window
    return dict(type="line", name="Input mode", component="Ey",
                position=[x, lo, 0], size=[1, hi-lo, 1])


def describe(c):
    """Describe and deduplicate the physical sampling windows."""
    channel = kind(c)
    if not channel:
        return None
    plan = c.get("capture", c.get("analysis", {}))
    meta = dict(version=1, kind=channel, shape=list(c["shape"]), steps=c["steps"],
                dt_s=materials._time_step(c), input_probe=None, detectors=[],
                reference_keep=sorted(plan.get("reference_keep", [])))
    if channel == "focus":
        meta["center_nm"] = c["sources"][0]["wavelength_nm"]
        meta["detectors"] = [i for i,d in enumerate(c["detectors"])
                             if d.get("type") != "current" and d.get("size", [1])[0] == 1]
        return meta
    if channel == "rt":
        xs = []
        for i, d in enumerate(c["detectors"]):
            if (d.get("type") != "current" and d.get("size", [1])[0] == 1
                    and d["position"][0] > c["pml"]):
                meta["detectors"].append(i)
                xs.append(d["position"][0])
        meta["planes"] = sorted(set(xs))
        return meta
    windows = []
    if c.get("optical") == "ring":
        windows = [list(v) for v in ring._windows(c)]
        meta["input_probe"] = _detector(windows[0])
    else:
        meta["input_probe"] = analysis.input_probe(c)
        if meta["input_probe"]:
            windows.append(_window(meta["input_probe"]))
    for i, d in enumerate(c["detectors"]):
        if (d.get("type") == "line" and d["size"][1] >= 3
                and c["pml"] < d["position"][0] < c["shape"][0]-c["pml"]-1):
            meta["detectors"].append(i)
            window = _window(d)
            if window not in windows:
                windows.append(window)
    meta["windows"] = windows
    meta["sample_count"] = ring._count(c)
    return meta


def check(c, *, remeshing=False):
    """Validate a capture without prematurely choosing an analysis."""
    plan = c["capture"]
    if (not isinstance(plan, dict) or plan.get("kind") not in ("rt", "focus", "ports")
            or set(plan) - {"kind", "reference_keep"}):
        raise ValueError("未知采集设置 / Invalid capture settings")
    mode = plan["kind"]
    keep = plan.get("reference_keep", [])
    if (not isinstance(keep, list) or not all(analysis._index(i, len(c["objects"])) for i in keep)
            or len(keep) != len(set(keep)) or (keep and mode == "ports")):
        raise ValueError("参考对象无效 / Invalid reference objects")
    if remeshing:
        return
    s = c["sources"][0]
    if (len(c["sources"]) != 1 or not c["pml"] or not analysis.valid_source(c, mode)
            or c["shape"][1] < 3 or s["polarization"] != "y"
            or not s["amplitude"] or c.get("background_k") or any(o.get("k") for o in c["objects"])):
        raise ValueError("请使用无损结构、PML 和一条 Ey 线源，三维 R/T 需完整 YZ 面源 / "
                         "Use a lossless device, PML and one Ey line or a full YZ plane for 3D R/T")
    if c["steps"]*materials._time_step(c)*299792458 < (20 if mode == "ports" else 10)*s["wavelength_nm"]*1e-9:
        raise ValueError("采集时窗过短 / Extend the recording window")
    expected = {"rt": "plane", "focus": "gaussian", "ports": "mode"}[mode]
    if s.get("profile", "plane") != expected:
        raise ValueError("激励不符合采集类型 / Required source profile: " + expected)
    meta = describe(c)
    if mode == "ports":
        if meta["sample_count"] > c["steps"]:
            raise ValueError("采样不足两个完整 CW 分析窗 / Extend the recording by one time step")
        if s.get("direction") != 1 or len(meta["windows"]) < 2:
            raise ValueError("需要 +x 导模及独立的输入与输出线 / Use a +x mode and distinct port lines")
        if c.get("conformal_tensor"):
            from .conformal import check_port
            for x,lo,hi in meta["windows"]:
                check_port(c,0,x,lo,hi)
        if "_mesh_edges_nm" in c:
            from .mesh import transverse
            for x,lo,hi in meta["windows"]:
                transverse(c,x,lo,hi)
        analysis.check_port_arrival(c, analysis.indices(c), (w[0] for w in meta["windows"]))
        return
    n = analysis.indices(c)
    x = s["position"][0]
    baseline = n[0, 0] if mode == "rt" else c["background_n"]
    if not np.all(n[:x+1] == baseline):
        raise ValueError("请保持入射区域均匀 / The incidence region must be uniform")
    ref = analysis.indices(_reference(c, meta)) if keep else None
    if ((ref is not None and not np.all(ref[:x+1] == baseline))
            or (ref is None and baseline != c["background_n"])):
        raise ValueError("参考结构须保留同一入射介质 / Match the incident medium in the reference")
    if mode == "rt" and (s["size"][1] != c["shape"][1] or len(meta["planes"]) < 2
                         or not np.all(n == n[:, :1]) or
                         (ref is not None and not np.all(ref == ref[:, :1]))):
        raise ValueError("R/T 采集需要全宽均匀分层、平面波及不同 x 位置的探测器 / "
                         "Use full-width uniform layers, a plane wave and distinct x probes")


def storage(c, meta, raw_samples):
    """Account for full, uncompressed probe and port arrays separately."""
    width = sum(hi-lo for _, lo, hi in meta["windows"])
    count = 2*meta["sample_count"]*width
    stored = ring.port_bytes(c, count)
    word = 4 if c["backend"].endswith("32") else 8
    total = stored + 6*raw_samples*word
    streamed = total >= _spool.STREAM_AT
    stride = word*(2*width + 6*raw_samples//c["steps"])
    # Up to 12 MiB of staging plus one bounded host transfer, phase
    # batches, modal weights and reductions. Detector means are separate.
    chunk = max(1, min(2048, (12 << 20)//max(1, stride)))
    working = (32 << 20) + 1024*meta["sample_count"] if streamed else (
        2*stored + 1024*c["steps"] + (8 if c["backend"] == "numpy" else 14)*raw_samples*word)
    return dict(kind="ports", window_count=len(meta["windows"]), samples=count,
                sample_count=meta["sample_count"], stored_mib=math.ceil(stored/2**20),
                working_mib=math.ceil(working/2**20), streamed=streamed,
                temporary_mib=math.ceil(total/2**20) if streamed else 0, chunk_steps=chunk)


def budget(c):
    """Conservative working and archive bytes for additional optical samples."""
    meta = describe(c)
    if meta is None:
        return 0, 0
    word = 4 if c["backend"].endswith("32") else 8
    if meta["kind"] == "rt":
        count = 2*c["steps"]*len(meta["planes"])
    elif meta["kind"] == "focus":
        count = 2*math.prod(c["shape"])
    else:
        count = 2*meta["sample_count"]*sum(hi-lo for _, lo, hi in meta["windows"])
        ring.port_bytes(c, count)
    if meta["kind"] != "ports" and count > 32_000_000:
        raise ValueError("光学采集超过 3200 万样本，请缩小采样面或时窗 / "
                         "Reduce optical apertures or recording duration")
    stored = count*word*(1 if meta["kind"] == "ports" else 2)
    workspace = stored + count*word + 1024*c["steps"]
    return workspace, stored


def _reference(c, meta):
    keep = set(meta["reference_keep"])
    copy = deepcopy(c)
    copy["objects"] = [obj for i,obj in enumerate(copy["objects"]) if i in keep]
    return copy


class Recorder:
    """One sampling operation per distinct physical monitor, not per result."""
    def __init__(self, c, grid, meta, owner=None):
        from .worker import host
        self.meta = meta
        self.kind = meta["kind"]
        self.taps = []
        self.eps = []
        self.start = 0
        def allocate(shape):
            if isinstance(grid.E, np.ndarray):
                return np.empty(shape, grid.E.dtype)
            return grid.E.new_empty(shape)

        if self.kind == "focus":
            self.field = grid.E[:, :, 0, 1]
            self.real, self.imag = self.field*0., self.field*0.
            src = c["sources"][0]
            period = src["wavelength_nm"]*1e-9/299792458/grid.time_step
            self.weights = optics._phase(c["steps"], period, src["waveform"] == "continuous")
        elif self.kind == "rt":
            y, z = [n//2 for n in c["shape"][1:]]
            self.samples = allocate((c["steps"], len(meta["planes"]), 2))
            for i, x in enumerate(meta["planes"]):
                self.taps.append((self.samples[:, i, :], grid.E[x,y,z,1:2],
                                  grid.H[x-1,y,z,2:3], grid.H[x,y,z,2:3]))
        else:
            count = meta["sample_count"]
            self.start = c["steps"]-count
            for x, lo, hi in meta["windows"]:
                raw = (_spool.Buffer(owner, grid.E, count, (hi-lo,), channels=2)
                       if owner else allocate((2, count, hi-lo)))
                self.taps.append((raw, grid.E[x,lo:hi,0,1],
                                  grid.H[x-1,lo:hi,0,2], grid.H[x,lo:hi,0,2]))
                profile = 1/host(grid.inverse_permittivity_region((x,slice(lo,hi),0)))
                self.eps.append(profile[:,[1,0]] if c.get("conformal") else profile[:,1])

    def sample(self, q):
        if self.kind == "focus":
            w = self.weights[q]
            if w:
                self.real += float(w.real)*self.field
                self.imag += float(w.imag)*self.field
        elif self.kind == "rt":
            for out, ey, lo, hi in self.taps:
                out[q,:1] = ey
                out[q,1:] = .5*(lo+hi)
        elif q >= self.start:
            i = q-self.start
            for out, ey, lo, hi in self.taps:
                if isinstance(out, _spool.Buffer):
                    out.push(i, ey, .5*(lo+hi))
                else:
                    out[0,i] = ey
                    out[1,i] = .5*(lo+hi)

    def finish(self, role):
        from .worker import host
        if self.kind == "focus":
            return {"focus_"+role: host(self.real)+1j*host(self.imag)}
        if self.kind == "rt":
            return {"rt_"+role: host(self.samples)}
        out = {}
        for i, (tap, eps) in enumerate(zip(self.taps, self.eps)):
            out[f"port_{i}"] = (_spool.Port(tap[0]) if isinstance(tap[0], _spool.Buffer) else host(tap[0]))
            out[f"port_eps_{i}"] = eps
        return out


def reference(c, meta, progress):
    from .worker import setup
    grid = setup(_reference(c, meta))
    monitor = Recorder(c, grid, meta)
    for q in range(c["steps"]):
        grid.step()
        monitor.sample(q)
        if q % 256 == 255:
            progress(q+1)
    arrays = monitor.finish("reference")
    del monitor, grid
    gc.collect()
    return arrays


def _path(source):
    return isinstance(source, (str, os.PathLike))


def _open(source):
    return np.load(source, allow_pickle=False) if _path(source) else nullcontext(source)


def _has(archive, key):
    return key in getattr(archive, "files", archive)


def _read(archive, key):
    if not _has(archive, key):
        raise MissingData("缺少采集数据，请按需重新仿真 / Missing recording: " + key)
    return archive[key]


def _json(value):
    return value if isinstance(value, dict) else json.loads(str(value))


def _rt(c, meta, archive, dt):
    info = c.get("analysis", {})
    selected = [info.get("reflection", 0), info.get("transmission", 1)]
    xs = [c["detectors"][i]["position"][0] for i in selected]
    values = []
    for role in ("sample", "reference"):
        if meta is None:
            pair = _read(archive, role+"_Ey_Hz")
            if pair.shape != (c["steps"], 4):
                raise MissingData("旧档缺少完整通量时序 / Incomplete legacy flux traces")
        else:
            if any(x not in meta["planes"] for x in xs):
                raise MissingData("未采集该 R/T 截面 / Missing flux plane")
            raw = _read(archive, "rt_"+role)
            if raw.shape != (c["steps"], len(meta["planes"]), 2):
                raise MissingData("通量时序不完整 / Incomplete flux traces")
            pair = np.column_stack([raw[:,meta["planes"].index(x),:] for x in xs])
        values.append(pair)
    return values


def _focus_fields(c, archive, role):
    spec = c.get("analysis", {})
    if spec:
        start, row = spec["exit_x"], spec["axis_y"]
    else:
        obj = c["objects"][0]
        start = obj["start"][0]+obj["size"][0]
        row = c["shape"][1]//2
    plane = c["detectors"][spec.get("plane",0)]["position"][0]
    data = _read(archive, "focus_"+role)
    if data.shape != tuple(c["shape"][:2]) or data.dtype.kind != "c":
        raise MissingData("缺少完整复电场 / Incomplete complex Ey plane")
    p = c["pml"]
    return abs(data[start:-p, row])**2, abs(data[plane, p:-p])**2


def reduce_fields(c, meta, archive, dt, source=None):
    """Evaluate one authorized analysis from previously captured fields."""
    if kind(c) == "rt":
        sample, ref = _rt(c, meta, archive, dt)
        return optics.evaluate(c, sample, ref, dt)
    if kind(c) == "focus":
        return optics.evaluate(c, _focus_fields(c, archive, "sample"),
                               _focus_fields(c, archive, "reference"), dt)
    windows = analysis.windows(c) if "analysis" in c else ring._windows(c)
    data, eps = [], []
    for window in windows:
        if list(window) not in meta["windows"]:
            raise MissingData("缺少该端口相邻磁场 / Missing staggered port fields")
        i = meta["windows"].index(list(window))
        key = f"port_{i}"
        if _path(source) and _has(archive, key):
            from .plots import _field_array
            sample = _field_array(source, archive, key)
        else:
            sample = _read(archive, key)
        profile = _read(archive, f"port_eps_{i}")
        width = window[2]-window[1]
        eps_shape = (width,2) if c.get("conformal") else (width,)
        if sample.shape != (2, meta["sample_count"], width) or profile.shape != eps_shape:
            raise MissingData("端口时序不完整 / Incomplete port history")
        data.append(sample)
        eps.append(profile)
    return ring.projected(c, data, eps, dt)


def _request(c, meta, spec):
    """Resolve virtual planes without modifying the recording or project."""
    wanted = deepcopy(spec)
    wanted.pop("name", None)
    mode = wanted["kind"]
    if mode != kind(c) or (meta is None and mode != "rt"):
        raise MissingData("未采集该分析所需的数据 / This analysis needs different recorded fields")
    if meta is not None and (meta.get("version") != 1 or meta.get("kind") != mode
                             or meta.get("steps") != c["steps"] or meta.get("shape") != c["shape"]):
        raise MissingData("采集信息不兼容 / Incompatible capture metadata")
    if mode != "ports":
        recorded = (meta or c.get("analysis", {})).get("reference_keep", [])
        wanted.setdefault("reference_keep", recorded)
        keep = wanted["reference_keep"]
        if not isinstance(keep, list) or not all(type(i) is int for i in keep):
            raise ValueError("参考对象索引无效 / Invalid reference indices")
        if sorted(keep) != sorted(recorded):
            raise MissingData("参考结构不同，需要重新采集 / Requested reference was not recorded")
    if mode == "rt" and meta is None:
        old = c.get("analysis", {})
        if any(wanted.get(key) != old.get(key, i) for i,key in enumerate(("reflection","transmission"))):
            raise MissingData("旧项目仅保存了原测量截面 / Legacy archive contains only the original pair")
    if mode == "ports" and wanted.get("input") == -1:
        inlet = meta.get("input_probe")
        if not inlet:
            raise MissingData("未采集自动输入线 / No automatic incident port was recorded")
        wanted["input"] = len(c["detectors"])
        c["detectors"].append(inlet)
    if mode == "focus" and "plane_x" in wanted:
        x = wanted.pop("plane_x")
        if not analysis._index(x, c["shape"][0]) or "plane" in wanted:
            raise ValueError("请选择一种观察面定义 / Use either a plane index or a detector")
        wanted["plane"] = len(c["detectors"])
        c["detectors"].append(dict(name="Plane", position=[x, wanted.get("axis_y", 0), 0]))
    c.pop("capture", None)
    c.pop("optical", None)
    c["analysis"] = wanted
    analysis.check(c)
    return c


def recalculate(source, spec):
    """Read an NPZ file, loaded npz or mapping. Never step a grid or write files."""
    if not isinstance(spec, dict) or spec.get("kind") not in (*PROBES, "rt", "focus", "ports"):
        raise ValueError("请选择分析类型 / Select an analysis type")
    if spec["kind"] in PROBES:
        from . import probe_analysis
        return probe_analysis.recalculate(source, spec)
    with _open(source) as archive:
        c = deepcopy(_json(_read(archive, "config")))
        dt = float(_read(archive, "dt_s"))
        meta = _json(archive["capture"]) if _has(archive,"capture") else None
        if (not math.isfinite(dt) or dt <= 0 or
                (meta is not None and (not isinstance(meta, dict) or
                 not math.isclose(dt, meta.get("dt_s", 0.), rel_tol=1.e-9) or
                 not math.isclose(dt, materials._time_step(c), rel_tol=1.e-9)))):
            raise MissingData("记录与时间步长不匹配 / Inconsistent recording time step")
        prepared = _request(c, meta, spec)
        return reduce_fields(prepared, meta, archive, dt, source)


def estimate_mib(source, spec):
    """Additional headroom for one serialized, read-only reanalysis."""
    if not isinstance(spec, dict):
        raise ValueError("无效分析 / Invalid analysis")
    if spec.get("kind") in PROBES:
        from . import probe_analysis
        return probe_analysis.estimate_mib(source, spec)
    with _open(source) as archive:
        cfg = _json(_read(archive, "config"))
        meta = _json(archive["capture"]) if _has(archive,"capture") else None
        steps = cfg["steps"]
        count = 0
        if meta:
            if meta["kind"] == "ports":
                count = 2*meta["sample_count"]*sum(hi-lo for _, lo, hi in meta["windows"])
            elif meta["kind"] == "focus":
                count = 2*math.prod(cfg["shape"])
            else:
                count = 2*steps*len(meta["planes"])
        word = 4 if meta and meta["kind"] == "ports" and cfg["backend"].endswith("32") else 8
        return 64 + math.ceil((count*word + 1024*steps)/2**20)
