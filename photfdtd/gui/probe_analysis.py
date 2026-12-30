"""Read only the archived projection or detector channel selected by the user."""
import math
from os import PathLike
from zipfile import ZIP_STORED

import numpy as np

from . import plots
from .project import FIELD_COMPONENTS, channels

KINDS = ("trace", "spectrum", "phase", "profile")
_PHASE_FLOOR = 1e-6


def estimate_mib(path, spec):
    """Allow for one FFT, JSON serialization and a mapped field line.

    A non-native, compressed member has to be expanded first. A caller
    supplying an open NpzFile also opts out of path-based memory mapping.
    """
    reserve = 32
    with plots._archive(path) as archive:
        if not hasattr(archive, "zip"):
            return reserve
        profile = spec.get("kind") == "profile"
        names = (("E", "H") if profile else ("probe_traces","traces"))
        for key in names:
            if key in archive:
                entry = archive.zip.getinfo(key+".npy")
                if not isinstance(path,(str,PathLike)) or entry.compress_type != ZIP_STORED:
                    reserve = max(reserve,32+math.ceil(entry.file_size/2**20))
    return reserve


def _missing(message):
    # Late import: the archive reader also delegates probe analyses here.
    from .recordings import MissingData
    raise MissingData(message)


def _bounds(spec, x, prefix, unit):
    lo = spec.get(prefix+"_min_"+unit, 0.)
    hi = spec.get(prefix+"_max_"+unit, float(x[-1]))
    if not (all(type(k) in (int, float) and 0 <= k < 1e100 for k in (lo, hi)) and lo <= hi):
        raise ValueError("区间应为非负有限值，起点不大于终点 / Invalid analysis range")
    # Decimal times read from JSON may differ from an exact sample by one ulp.
    eps = 8 * np.finfo(float).eps * max(1., float(x[-1]))
    left = int(np.searchsorted(x, lo-eps))
    right = int(np.searchsorted(x, hi+eps, side="right"))
    if left >= right:
        raise ValueError("区间未覆盖任何采样点 / No samples in the selected range")
    return slice(left, right)


def _profile(path, archive, spec, cfg, dt):
    axis, pos, comp = spec["axis"], spec["position"], spec["component"]
    if (axis not in ("x","y","z") or not isinstance(pos,list) or len(pos) != 3
            or not all(type(i) is int and 0 <= i < n for i,n in zip(pos,cfg["shape"]))
            or comp not in FIELD_COMPONENTS):
        raise ValueError("剖面坐标、分量或方向无效 / Invalid profile position, component or axis")
    i = "xyz".index(axis)
    if cfg["shape"][i] < 2:
        raise ValueError("请选择有多个格点的剖面方向 / Select a non-degenerate axis")
    key = comp.strip("|")[0]
    if key not in archive:
        _missing("此结果缺少末帧场 / Final field not recorded")
    field = plots._field_array(path, archive, key)
    if field.shape != tuple(cfg["shape"])+(3,) or np.iscomplexobj(field):
        raise ValueError("末帧场尺寸无效 / Invalid final field")
    section = list(pos)
    section[i] = slice(None)
    vectors = field[tuple(section)].astype(float,copy=False)
    values = (np.linalg.norm(vectors,axis=1) if comp.startswith("|") else
              vectors[:,"xyz".index(comp[1])])
    if not np.isfinite(values).all():
        raise ValueError("剖面包含非有限值 / Nonfinite profile values")
    axes, _ = plots._spatial_axes(cfg, comp)
    x = axes[i]
    t = (cfg["steps"]-1+plots._sample_offset(comp))*dt*1e15
    details = dict(x_unit="µm", axis=axis, position=pos.copy(), time_fs=t)
    if "_mesh_edges_nm" in cfg:
        details["position_um"] = [float(a[p]) for a,p in zip(axes, pos)]
    return x, values, details


def _detector(path, archive, spec, cfg, dt):
    kind, number, comp = spec["kind"], spec["detector"], spec["component"]
    if type(number) is not int or not 0 <= number < len(cfg.get("detectors",[])):
        raise ValueError("探测器编号无效 / Invalid detector")
    item = cfg["detectors"][number]
    if comp not in channels(item):
        raise ValueError("探测器分量无效 / Invalid detector component")
    if "probe_traces" not in archive and comp != item.get("component"):
        _missing("旧任务只记录原分量 / The legacy archive contains only the original component")
    try:
        _, values = plots._read_channel(path, archive, cfg, number, comp)
    except KeyError:
        _missing("探测器数据未记录 / Detector samples are missing")
    time = (np.arange(len(values)) + plots._sample_offset(comp))*(dt*1e15)
    span = _bounds(spec, time, "t", "fs")
    t, values = time[span], values[span]
    detail = dict(detector=number, label=item["name"], x_unit="fs",
                  spatial_mean=any(n > 1 for n in item.get("size", [])),
                  start_fs=float(t[0]), end_fs=float(t[-1]), samples=len(t))
    if kind == "trace":
        return t, values, detail
    if len(t) < 2:
        raise ValueError("频谱至少需要两个时间采样点 / Select at least two time samples")
    freq, magnitude, coeff = plots._spectrum(values, dt, complex_bins=True)
    band = _bounds(spec, freq, "f", "thz")
    detail.update(x_unit="THz", bin_thz=float(freq[1]), window="Hann" if len(t)>=4 else "rectangular")
    if kind == "spectrum":
        return freq[band], magnitude[band], detail
    # A real signal is fitted to A cos(2π f t + φ). Remove the time origin
    # of the selected segment, including the Yee half-step on H and I.
    ac = magnitude.copy()
    ac[0] = 0
    if len(t)%2 == 0:
        ac[-1] = 0
    floor = float(np.max(ac))*_PHASE_FLOOR
    ac = ac[band]
    valid = (ac > 0) & (ac >= floor)
    if not valid.any():
        raise ValueError("此频段无可辨识的相位 / No resolved phase in this band")
    freq = freq[band]
    phase = np.angle(coeff[band]*np.exp(-2j*np.pi*freq*t[0]*1e-3), deg=True)
    phase[~valid] = np.nan
    detail.update(y_unit="deg", phase_floor=floor, peak_bin=int(np.argmax(ac)))
    return freq, phase, detail


def recalculate(path, spec):
    """Evaluate a saved probe without reading the whole field or changing the job."""
    if not isinstance(spec,dict) or spec.get("kind") not in KINDS:
        raise ValueError("未知探测器分析 / Unknown probe analysis")
    kind = spec["kind"]
    required = {"kind","component"}
    optional = set()
    if kind == "profile":
        required.update(("axis","position"))
    else:
        required.add("detector")
        optional.update(("t_min_fs","t_max_fs"))
        if kind != "trace":
            optional.update(("f_min_thz","f_max_thz"))
    if not required <= spec.keys() <= required | optional:
        raise ValueError("分析字段不完整或不支持 / Invalid probe settings")
    with plots._archive(path) as archive:
        cfg = plots._config(archive)
        dt = float(archive["dt_s"])
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid sampling period")
        reader = _profile if kind == "profile" else _detector
        x, y, detail = reader(path, archive, spec, cfg, dt)
        if kind == "phase":
            peak = detail.pop("peak_bin")
            series = [None if not np.isfinite(v) else float(v) for v in y]
        else:
            peak = int(np.argmax(np.abs(y)))
            series = y.tolist()
        detail.setdefault("y_unit","a.u.")
        return dict(kind=kind, component=spec["component"], x=x.tolist(), y=series,
                    peak_x=float(x[peak]),peak_y=float(y[peak]),**detail)
