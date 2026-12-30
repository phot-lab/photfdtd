"""Headless, quantitative plots and exports for the FDTD workbench.

Uniform archives retain zero-based grid reference coordinates. Refined
archives report the actual Yee component locations. Staggered components
are not interpolated. q labels the electric update; the magnetic update is
half a step later, including probes derived from H. Field and detector values stay in solver units.
"""

from contextlib import contextmanager
import csv
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
from threading import RLock

import numpy as np

from .project import FIELD_COMPONENTS, channels

_COMPONENTS = FIELD_COMPONENTS
_PLANES = ("xy", "xz", "yz")
_RENDER_LOCK = RLock()


def _sample_offset(component):
    return 0.5 if component == "I" or component.strip("|").startswith("H") else 0.0


def _spatial_axes(config, component):
    """Sample locations and display cell boundaries in µm, in xyz order."""
    raw = config.get("_mesh_edges_nm")
    if raw is None:
        step = float(config["spacing_nm"]) / 1000
        return (tuple(np.arange(n) * step for n in config["shape"]),
                tuple((np.arange(n + 1) - .5) * step for n in config["shape"]))
    if len(raw) != 3:
        raise ValueError("Expected three mesh edge arrays")
    points, edges = [], []
    for axis, n, values in zip("xyz", config["shape"], raw):
        e = np.asarray(values, dtype=float) / 1000
        if e.shape != (n + 1,) or not np.isfinite(e).all() or (np.diff(e) <= 0).any():
            raise ValueError(f"Invalid mesh edges for {axis}")
        # The z-directed current probe uses a loop around the Ez edge.
        half = (component.startswith("|") or
                (component == "I" and axis == "z") or
                (component.startswith("E") and component[-1] == axis) or
                (component.startswith("H") and component[-1] != axis))
        points.append((e[1:] + e[:-1]) * .5 if half and n > 1 else e[:-1])
        edges.append(e)
    return tuple(points), tuple(edges)


def _spectrum(values, dt, *, complex_bins=False):
    """Single-sided DFT amplitude corrected for the window's coherent gain."""
    n = len(values)
    # Periodic Hann; a rectangular window is well-defined for even a single sample.
    window = np.hanning(n + 1)[:-1] if n >= 4 else np.ones(n)
    # Keep DC separate. Otherwise a constant offset alone would create a
    # spurious first positive-frequency bin after the Hann multiplication.
    mean = np.mean(values, dtype=np.float64)
    coeff = np.fft.rfft((values.astype(np.float64, copy=False) - mean) * window)
    amplitude = np.abs(coeff)
    amplitude /= window.sum()
    amplitude[0] = abs(mean)
    # DC and the even-length Nyquist bin have no negative-frequency partner.
    amplitude[1:(n + 1) // 2] *= 2
    pair = np.fft.rfftfreq(n, d=dt) * 1e-12, amplitude
    return (*pair, coeff) if complex_bins else pair


def _validate_samples(config, traces, dt_s):
    dt = float(dt_s)
    steps = int(config["steps"])
    if not math.isfinite(dt) or dt <= 0 or steps < 1:
        raise ValueError("Require a positive sampling interval and step count.")
    traces = np.asarray(traces)
    detectors = config.get("detectors", [])
    if not detectors and not traces.size:
        traces = traces.reshape(0, steps)
    if traces.shape != (len(detectors), steps):
        raise ValueError("Detector traces must have shape (detectors, steps).")
    if np.iscomplexobj(traces) or not np.isfinite(traces).all():
        raise ValueError("Real, finite detector samples required.")
    return traces, dt


def _detector_data(item, values, dt):
    component = item["component"]
    q = np.arange(len(values), dtype=np.float64)
    time_fs = (q + _sample_offset(component)) * (dt * 1e15)
    frequency, amplitude = _spectrum(values, dt)
    return dict(item, time_fs=time_fs.tolist(), values=values.tolist(),
                frequency_thz=frequency.tolist(), amplitude=amplitude.tolist())


def build_result(config, E, H, traces, dt_s):
    """Return the JSON manifest. Full 3D fields stay in the worker archive."""
    traces, dt = _validate_samples(config, traces, dt_s)
    shape = tuple(config["shape"])
    if len(shape) != 3 or any(tuple(field.shape) != shape + (3,) for field in (E, H)):
        raise ValueError("Expected E and H with shape (nx, ny, nz, 3).")
    steps = config["steps"]
    detectors = [_detector_data(item, values, dt)
                 for item, values in zip(config.get("detectors", []), traces)]
    return dict(config=config, shape=list(shape), spacing_nm=config["spacing_nm"],
                dt_s=dt, steps=steps, components=list(_COMPONENTS), detectors=detectors,
                field_dtype=str(E.dtype), field_units="simulation units",
                time_E_fs=(steps - 1) * dt * 1e15, time_H_fs=(steps - 0.5) * dt * 1e15,
                frequency_step_thz=1e-12 / (steps * dt), nyquist_thz=0.5e-12 / dt,
                window="periodic Hann" if steps >= 4 else "rectangular",
                amplitude_scale="DC = abs(mean), AC = abs(DFT(window * (x - mean))) / sum(window), "
                                "doubled except Nyquist",
                coordinates=("Yee samples on cumulative edges, magnitudes at cell centres "
                             "without interpolation, inactive axes at zero"
                             if "_mesh_edges_nm" in config else
                             "mesh index × spacing, no Yee interpolation"))

@contextmanager
def _archive(result):
    if isinstance(result, (str, os.PathLike)):
        with np.load(result, allow_pickle=False) as archive:
            yield archive
    else:
        yield result


def _config(archive):
    raw = archive["config"]
    if isinstance(raw, dict):
        return raw
    return json.loads(np.asarray(raw).item())


def _field_array(result, archive, key):
    """Read an uncompressed worker NPZ through a read-only memory mapping.

    NumPy normally inflates a full array even when only one plane is selected.
    Read the local ZIP header because its extra fields can differ from those
    in the central directory (notably ZIP64).
    """
    import struct
    import zipfile

    if not isinstance(result, (str, os.PathLike)):
        return archive[key]
    with zipfile.ZipFile(result) as bundle:
        entry = bundle.getinfo(key + ".npy")
    if entry.compress_type != zipfile.ZIP_STORED:
        return archive[key]
    with open(result, "rb") as file:
        file.seek(entry.header_offset + 26)
        name_size, extra_size = struct.unpack("<HH", file.read(4))
        start = file.seek(name_size + extra_size, os.SEEK_CUR)
        version = np.lib.format.read_magic(file)
        if version not in ((1, 0), (2, 0)):
            return archive[key]
        reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = reader(file)
        offset = file.tell()
        if dtype.kind != "f" or int(np.prod(shape)) * dtype.itemsize != start + entry.file_size - offset:
            raise ValueError("Invalid real-valued field array.")
        return np.memmap(file, dtype=dtype, mode="r", offset=offset, shape=shape,
                         order="F" if fortran else "C")


def _integer(value, count, label):
    if isinstance(value, (bool, np.bool_)) or not str(value).isdigit():
        raise ValueError(f"{label} must be an integer between 0 and {count - 1}.")
    value = int(value)
    if value >= count:
        raise ValueError(f"{label} must be between 0 and {count - 1}.")
    return value


def _read_channel(result, archive, config, number, component):
    """Read a single measured trace without loading the spatial samples."""
    item = config["detectors"][number]
    if component is None:
        component = item["component"]
    if "probe_traces" not in archive:
        if component != item["component"]:
            raise ValueError("旧结果仅含原采样分量 / Only the original channel was recorded")
        traces, _ = _validate_samples(config, archive["traces"], archive["dt_s"])
        return item, traces[number]
    if component not in channels(item):
        raise ValueError("探测器分量无效 / Invalid detector component")
    if component == "I":
        values = archive[f"probe_current_{number}"]
    else:
        order = archive["probe_components"].tolist()
        values = _field_array(result, archive, "probe_traces")[number, order.index(component)]
    if values.shape != (config["steps"],) or not np.isfinite(values).all():
        raise ValueError("Invalid detector samples")
    return dict(item, component=component), values


def select_channel(path, manifest, detector, component):
    """Recompute only the displayed detector's time axis and spectrum."""
    number = _integer(detector, len(manifest["detectors"]), "Detector index")
    with _archive(path) as archive:
        item, values = _read_channel(path, archive, _config(archive), number, component)
        manifest["detectors"][number].update(_detector_data(item, values, manifest["dt_s"]))
    return manifest


def _chart_data(result, kind, component, plane, index, detector, optics=None):
    # A recalculated series is already a complete plot. Do not reopen its
    # parent archive, load the 3D fields or mutate the saved measurement.
    if optics is not None:
        if kind != "optics" or not isinstance(optics, dict):
            raise ValueError("Expected a selected optical measurement.")
        return dict(optics)
    with _archive(result) as archive:
        if kind == "optics":
            if "optics" not in archive:
                raise ValueError("该任务无归一化测量 / No optical measurement in this job")
            record = archive["optics"]
            return dict(record) if isinstance(record, dict) else json.loads(np.asarray(record).item())
        config = _config(archive)
        dt = float(archive["dt_s"])
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Sampling interval must be positive and finite.")
        if kind in ("trace", "spectrum"):
            items = config.get("detectors", [])
            if not items:
                raise ValueError("No detector traces were recorded for this run.")
            number = _integer(detector, len(items), "Detector index")
            item, values = _read_channel(result, archive, config, number, component)
            component = item["component"]
            if kind == "trace":
                x = (np.arange(len(values)) + _sample_offset(component)) * (dt * 1e15)
                y = values
            else:
                x, y = _spectrum(values, dt)
            return dict(kind=kind, config=config, dt=dt, component=component, x=x, y=y,
                        detector=number, item=item)
        if kind != "field":
            raise ValueError("Expected field, trace or spectrum.")
        if component is None:
            component = "Ez"
        if component in ("E", "H"):
            component = "|" + component + "|"
        if component not in _COMPONENTS:
            raise ValueError("Unknown field component.")
        if plane not in _PLANES:
            raise ValueError("Plane must be xy, xz or yz.")
        ndim = next(i for i, axis in enumerate("xyz") if axis not in plane)
        shape = tuple(config["shape"])
        count = shape[ndim]
        index = count // 2 if index is None else _integer(index, count, "Slice index")
        points, edges = _spatial_axes(config, component)
        field = _field_array(result, archive, component.strip("|")[0])
        if field.shape != shape + (3,) or np.iscomplexobj(field):
            raise ValueError("Expected a real field with shape (nx, ny, nz, 3).")
        region = [slice(None)] * 3
        region[ndim] = index
        sample = field[tuple(region)]
        magnitude = component.startswith("|")
        if magnitude:
            values = np.linalg.norm(sample.astype(np.float64, copy=False), axis=-1)
        else:
            values = sample[..., "xyz".index(component[-1])].astype(np.float64, copy=True)
        if not np.isfinite(values).all():
            raise ValueError("The selected field contains invalid samples.")
        t = (config["steps"] - 1 + _sample_offset(component)) * dt * 1e15
        return dict(kind=kind, config=config, dt=dt, component=component, magnitude=magnitude,
                    plane=plane, normal="xyz"[ndim], index=index, time_fs=t,
                    values=values, points=points, edges=edges, normal_um=points[ndim][index])


def export_data(result, format="npz", kind="field", component=None, plane="xy",
                index=None, detector=0, *, optics=None):
    """Export a complete native archive or just the plotted section in CSV."""
    if format == "npz":
        if optics is not None:
            raise ValueError("Use CSV to export a selected measurement.")
        if isinstance(result, (str, os.PathLike)):
            return Path(result).read_bytes()
        output = BytesIO()
        np.savez(output, E=result["E"], H=result["H"], traces=result["traces"],
                 dt_s=result["dt_s"], config=json.dumps(_config(result), ensure_ascii=False),
                 **{key: (json.dumps(result[key]) if isinstance(result[key],dict) else result[key])
                    for key in result if key.startswith(("probe_","port_"))
                    or key in ("optics","capture","design_config","sample_Ey_Hz","reference_Ey_Hz",
                               "rt_sample","rt_reference","focus_sample","focus_reference")})
        return output.getvalue()
    if format != "csv":
        raise ValueError("Expected csv or npz.")
    data = _chart_data(result, kind, component, plane, index, detector, optics)
    output = StringIO(newline="")
    writer = csv.writer(output)
    if kind == "optics":
        if data["kind"] in ("trace", "spectrum", "phase", "profile"):
            column = {"trace":"time_fs", "spectrum":"frequency_THz",
                      "phase":"frequency_THz", "profile":data.get("axis", "")+"_um"}
            key = {"phase":"phase_deg", "spectrum":"amplitude_sim"}.get(data["kind"],"value_sim")
            writer.writerow([column[data["kind"]], key, "component"])
            writer.writerows((x,y,data["component"]) for x,y in zip(data["x"],data["y"]))
            return output.getvalue().encode("utf-8")
        if data["kind"] == "ports":
            # Prefix each user label with a stable port id. A CSV header
            # must not begin with a formula supplied in a detector name.
            entries = _port_series(data)
            writer.writerow(["wavelength_nm", "T", "R", *(label for label,_ in entries)])
            columns = [data["wavelength_nm"], data["T"], data["R"], *(values for _,values in entries)]
            if len({len(column) for column in columns}) != 1:
                raise ValueError("Inconsistent spectral sample counts")
            writer.writerows(zip(*columns))
            return output.getvalue().encode("utf-8")
        # Structural metadata such as retained object ids is not a sample series.
        keys = [k for k,v in data.items() if isinstance(v,list) and k != "reference_keep"]
        writer.writerow(keys)
        from itertools import zip_longest
        writer.writerows(zip_longest(*(data[k] for k in keys), fillvalue=""))
        return output.getvalue().encode("utf-8")
    if kind == "field":
        u, v = plane
        x, y = (data["points"]["xyz".index(axis)] for axis in plane)
        writer.writerow([u + "_um", v + "_um", data["normal"] + "_um",
                         "time_fs", "component", "value_sim"])
        section = data["values"]
        for j in range(section.shape[1]):
            writer.writerows((x[i], y[j], data["normal_um"], data["time_fs"],
                              data["component"], value) for i, value in enumerate(section[:, j]))
    else:
        labels = ("time_fs", "value_sim") if kind == "trace" else ("frequency_THz", "amplitude_sim")
        writer.writerow([*labels, "detector_index", "component", "dt_s"])
        writer.writerows((x, y, data["detector"], data["component"], data["dt"])
                         for x, y in zip(data["x"], data["y"]))
    return output.getvalue().encode("utf-8")

_INK = "#192e42"
_MUTED = "#506579"
_LINE = "#99adba"
_ACCENT = "#066e80"


def _symbol(component):
    if component == "I":
        return "$I$"
    if component.startswith("|"):
        return "$|" + component[1] + "|$"
    return "$" + component[0] + "_{" + component[1] + "}$"


def _power_scale(values):
    peak = float(np.max(np.abs(values)))
    exponent = math.floor(math.log10(peak)) if peak else 0
    if -1 <= exponent <= 2:
        return 1., ""
    return 10.**exponent, r"$\times10^{" + str(exponent) + "}$ "


def _header(fig, title, detail):
    from matplotlib.lines import Line2D

    y = 1 - 0.225 / fig.get_figheight()
    fig.text(0.043, y, title, size=13, weight="semibold", va="center", color=_INK)
    fig.text(0.96, y, detail, size=9.3, color=_MUTED, ha="right", va="center")
    y = 1 - 0.435 / fig.get_figheight()
    fig.add_artist(Line2D([0.043, 0.96], [y, y], transform=fig.transFigure,
                          color="#ccd9e0", lw=0.75))


def _mark_probes(ax, data):
    """Overlay only probes intersecting the actual section, without rescaling it."""
    from matplotlib import patheffects
    from matplotlib.patches import Rectangle

    horizontal, vertical = ("xyz".index(axis) for axis in data["plane"])
    normal = "xyz".index(data["normal"])
    px, py = (data["points"][i] for i in (horizontal, vertical))
    ex, ey = (data["edges"][i] for i in (horizontal, vertical))
    halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    ax.set_autoscale_on(False)
    for i, probe in enumerate(data["config"].get("detectors", []), 1):
        start = probe["position"]
        size = probe.get("size", [1, 1, 1])
        if not start[normal] <= data["index"] < start[normal] + size[normal]:
            continue
        a, b = start[horizontal], start[vertical]
        w, h = size[horizontal], size[vertical]
        x = (px[a] + px[a+w-1]) * .5
        y = (py[b] + py[b+h-1]) * .5
        style = dict(lw=1., color=_INK, path_effects=halo, zorder=4)
        if w == h == 1:
            ax.plot(x, y, marker="o", ms=4., mfc="white", mec=_INK, **style)
        elif min(w, h) == 1:
            ax.plot([px[a], px[a+w-1]], [py[b], py[b+h-1]],
                    linestyle=(0, (3, 2)), **style)
        else:
            ax.add_patch(Rectangle((ex[a], ey[b]), ex[a+w]-ex[a], ey[b+h]-ey[b],
                                   fill=False, linestyle="--", **style))
        name = str(probe.get("name", ""))
        if not (name.isascii() and name.isprintable() and 0 < len(name) <= 8 and "$" not in name):
            name = f"D{i}"
        # Place the label on the side facing the interior of the image.
        if w > h:
            below = y > (ey[0]+ey[-1]) / 2
            offset, ha, va = (0, -5 if below else 5), "center", "top" if below else "bottom"
        else:
            left = x > (ex[0]+ex[-1]) / 2
            offset, ha, va = (-5 if left else 5, 0), "right" if left else "left", "center"
        ax.annotate(name, (x, y), xytext=offset, textcoords="offset points",
                    ha=ha, va=va, fontsize=8., color=_INK, weight="semibold", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=.9))


def _field_figure(data, vector, scale=None):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, FuncFormatter

    values = data["values"]
    nx, ny = values.shape
    plane = data["plane"]
    xs, ys = (data["edges"]["xyz".index(axis)] for axis in plane)
    ratio = (ys[-1] - ys[0]) / (xs[-1] - xs[0])
    width, height = 8.2, max(3.15, min(6.2, 6.25 * ratio + 1.26))
    fig = Figure(figsize=(width, height))
    component = data["component"]
    zh = data["zh"]
    unit = "仿真单位" if zh else "sim. units"
    quantity = (("电场" if zh else "Electric field") if "E" in component
                else ("磁场" if zh else "Magnetic field"))
    detail = (f"{plane.upper()}    ·    {data['normal']} = {data['normal_um']:.5g} µm"
              f"    ·    t = {data['time_fs']:.5g} fs")
    refined = "_mesh_edges_nm" in data["config"]
    if refined and data["magnitude"]:
        detail += "    ·    格心标记，未插值" if zh else "    ·    cell centres, no interpolation"
    _header(fig, f"{quantity}   {_symbol(component)}", detail)
    scalar, scale_text = _power_scale(values)
    a = values / scalar
    if min(nx, ny) == 1:
        # A degenerate plane is a line cut. Do not expand it into a false 2D map.
        ax = fig.add_axes([0.115, 0.22, 0.84, 0.55])
        abscissa = plane[int(nx == 1)]
        x = data["points"]["xyz".index(abscissa)]
        ax.plot(x, a.ravel(), lw=1.5, color=_ACCENT, marker="o" if len(x) < 30 else "")
        ax.grid(color="#e1e9ed", linewidth=0.6)
        ax.set(xlabel=f"{abscissa} (µm)", ylabel=scale_text + unit)
        return fig

    # Preserve aspect ratio and split excess horizontal space symmetrically.
    w = min(width - 2.18, (height - 1.26) / ratio)
    h = w * ratio
    left = (width - w - 0.70) / 2
    bottom = (height - h) / 2 + 0.025
    ax = fig.add_axes([left / width, bottom / height, w / width, h / height])
    cax = fig.add_axes([(left + w + 0.17) / width, bottom / height, 0.135 / width, h / height])
    limit = float(np.abs(a).max()) or 1.0
    if data["magnitude"]:
        vmin, cmap = 0., "viridis"
    else:
        vmin = -limit
        cmap = LinearSegmentedColormap.from_list(
            "signed_field", ["#153c7b", "#2479b6", "#a0d1e7", "#f9faf9",
                             "#f7baa0", "#d75940", "#8a1233"], N=257)
    # A point source can be orders of magnitude brighter than the guided
    # field. Retain the full signed range instead of clipping the source.
    # Only the display is transformed; all tick labels use the original data.
    high_contrast = (scale == "asinh" or
                     (scale is None and np.any(a) and np.percentile(np.abs(a), 95) < 0.15 * limit))
    ticks = np.linspace(vmin, limit, 5)
    if high_contrast:
        knee = limit * 1e-3
        a = np.arcsinh(a / knee)
        vmin, limit = np.arcsinh(np.array([vmin, limit]) / knee)
        ticks = np.linspace(vmin, limit, 5 if data["magnitude"] else 7)
    style = dict(cmap=cmap, vmin=vmin, vmax=limit)
    # A single image preserves cell boundaries without the white seams
    # produced when SVG/PDF viewers antialias adjacent vector polygons.
    # Its resolution follows savefig's DPI; labels and ticks remain vector.
    if refined:
        # Each index owns one primal cell. The CSV separately reports the
        # true staggered sample position inside or on the face of that cell.
        artist = ax.pcolormesh(xs, ys, a.T, shading="flat", edgecolors="none",
                               antialiased=False, rasterized=vector, **style)
    else:
        artist = ax.imshow(a.T, extent=[xs[0], xs[-1], ys[0], ys[-1]], origin="lower",
                           interpolation="nearest", **style)
    ax.set(xlabel=plane[0] + " (µm)", ylabel=plane[1] + " (µm)", aspect="equal")
    if data.get("ports"):
        _mark_probes(ax, data)
    for axis, length, cells in ((ax.xaxis, w, nx), (ax.yaxis, h, ny)):
        axis.set_major_locator(MaxNLocator(nbins=max(3, min(cells, int(length * 1.45))),
                                          min_n_ticks=2))
    def original_units(tick, _):
        value = np.sinh(tick) * knee if high_contrast else tick
        if abs(value) < 1e-12:
            return "0"
        return f"{value:.3g}".replace("-", "−")

    bar = fig.colorbar(artist, cax=cax, ticks=ticks, format=FuncFormatter(original_units))
    bar.outline.set_linewidth(0.4)
    if vector:
        bar.solids.set_rasterized(True)
    label = scale_text + unit
    if high_contrast:
        label += "   ·   asinh (峰值的 0.1%)" if zh else "   ·   asinh (0.1% peak)"
    elif scale == "linear":
        label += "   ·   线性" if zh else "   ·   linear"
    if high_contrast and h < 2.5:
        label = label.replace("   ·   ", "\n")
    bar.set_label(label, labelpad=4, size=8.8 if h < 2.5 else 9.6)
    return fig


def _spectrum_range(y):
    """Focus on bins at or above 1% of the peak, with surrounding samples."""
    n = len(y)
    if n < 16 or np.max(y) == 0:
        return 0, n
    above = np.flatnonzero(y >= 0.01 * np.max(y))
    first, last = int(above[0]), int(above[-1])
    pad = max(3, math.ceil((last - first) * 0.15))
    low, high = max(0, first - pad), min(n, last + pad + 1)
    if high - low < 10:
        low = max(0, min(n - 10, (low + high - 10) // 2))
        high = low + 10
    if high - low > 0.8 * n:
        return 0, n
    return low, high


def _port_series(data):
    """Number repeated names and distinguish waves measured toward +x and -x."""
    if not len(data["labels"]) == len(data["directions"]) == len(data["ports"]):
        raise ValueError("Inconsistent port metadata")
    return [(f"P{i} {'+x' if direction > 0 else '-x'} {name}", values)
            for i, (name, direction, values) in enumerate(
                zip(data["labels"], data["directions"], data["ports"]), 1)]


def _ports_figure(data, detail):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    zh = data["zh"]
    cw = data["waveform"] == "continuous"
    ports = _port_series(data)
    fig = Figure(figsize=(8.8, max(4.65, 2.3 + (.39 if cw else .26)*len(ports))))
    _header(fig, "端口导模功率" if zh else "Guided port power", detail)
    labels = ["总输出 T" if zh else "Total T", "反射 R" if zh else "Reflection R"]
    clean = []
    for name,_ in ports:
        text = " ".join(name.split())
        clean.append(text if len(text) <= 23 else text[:22] + "…")
    labels.extend(clean)
    levels = [data["T"], data["R"], *(values for _,values in ports)]
    colors = ["#006f83", "#bf5115", "#6753ad", "#258252", "#2563a0",
              "#b34360", "#607788", "#a36611", "#237a80", "#663555"]
    if cw:
        ax = fig.add_axes([.235,.16,.705,.66])
        values = [line[0] for line in levels]
        bars = ax.barh(labels, values, color=colors, height=.55)
        ax.bar_label(bars, labels=[f"{x:.4%}" for x in values], padding=4, fontsize=9)
        ax.invert_yaxis()
        ax.set(xlim=(min(0.,min(values)),max(1.,max(values))*1.19),
               xlabel="相对入射功率" if zh else "Fraction of incident power")
        ax.xaxis.set_major_formatter(PercentFormatter(1.))
        ax.tick_params(axis="y", labelsize=8.5)
        for tick in ax.get_yticklabels():
            tick.set_parse_math(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce4e9", lw=.6)
    else:
        ax = fig.add_axes([.10,.16,.615,.66])
        for i,(label, series) in enumerate(zip(labels,levels)):
            ax.plot(data["wavelength_nm"], series, color=colors[i % len(colors)], label=label,
                    lw=2.4 if i == 0 else 1.35, ls="--" if i >= 2 and i % 2 == 0 else "-")
        ax.set(xlabel="波长 (nm)" if zh else "Wavelength (nm)",
               ylabel="相对入射功率" if zh else "Fraction of incident power")
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.grid(color="#dce4e9", lw=.6)
        legend = ax.legend(loc="center left", bbox_to_anchor=(1.01,.5), frameon=False, fontsize=8)
        for item in legend.get_texts():
            item.set_parse_math(False)
    return fig


def _probe_figure(data):
    """Draw only the requested interval, with gaps for unresolved phase."""
    from matplotlib.figure import Figure

    kind, zh = data["kind"], data["zh"]
    title = {"trace": ("场时序", "Time trace"), "spectrum": ("幅度谱", "Amplitude spectrum"),
             "phase": ("相位谱", "Phase spectrum"), "profile": ("末帧剖面", "Final field profile")}
    heading = title[kind][0 if zh else 1] + "   " + _symbol(data["component"])
    x, y = np.asarray(data["x"]), np.asarray(data["y"],dtype=float)
    fig = Figure(figsize=(8.2, 4.32))
    detail = ""
    if kind == "profile":
        i = "xyz".index(data["axis"])
        if "position_um" in data:
            detail = ", ".join(f"{letter}={v:.5g} µm" for j,(letter,v) in
                               enumerate(zip("xyz",data["position_um"])) if j != i)
        else:
            detail = ", ".join(f"{letter}={v}" for j,(letter,v) in
                               enumerate(zip("xyz",data["position"])) if j != i)
        detail += f"   ·   t = {data['time_fs']:.5g} fs"
        xlabel = data["axis"]+" (µm)"
        note = "全轴数据 · 格点坐标" if zh else "Full axis · grid coordinates"
    else:
        detail = f"D{data['detector']+1}"
        if data["spatial_mean"]:
            detail += "   ·   空间均值" if zh else "   ·   Spatial mean"
        detail += f"   ·   {data['start_fs']:.5g}–{data['end_fs']:.5g} fs"
        xlabel = ("时间 (fs)" if zh else "Time (fs)") if kind == "trace" else (
            "频率 (THz)" if zh else "Frequency (THz)")
        note = f"N = {data['samples']}"
        if kind != "trace":
            note += f"   ·   {data['window']}   ·   Δf = {data['bin_thz']:.5g} THz"
    _header(fig,heading,detail)
    ax = fig.add_axes([.12,.21,.83,.62])
    ax.grid(axis="y",color="#dce5eb",lw=.7)
    ax.set_axisbelow(True)
    if kind == "phase":
        ax.scatter(x,y,s=12,color=_ACCENT,linewidths=0)
        ax.set(ylim=(-190,190),yticks=[-180,-90,0,90,180],ylabel="相位 (°)" if zh else "Phase (°)")
        note += "   ·   t = 0   ·   " + ("省略弱信号" if zh else "Weak bins omitted")
    else:
        scale, prefix = _power_scale(y)
        ax.plot(x,y/scale,color=_ACCENT,lw=1.35,marker="o" if len(x) < 25 else "",ms=3.2)
        ax.set_ylabel(prefix+("仿真单位" if zh else "sim. units"))
        if kind == "spectrum":
            ax.set_ylim(bottom=0.,top=max(y/scale)*1.08 or 1.)
    if len(x)>1:
        pad = (x[-1]-x[0])*.01
        ax.set_xlim(x[0]-pad, x[-1]+pad)
    ax.set_xlabel(xlabel)
    fig.text(.12,.036,note,fontsize=8,color=_MUTED)
    return fig


def _optical_figure(data):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter
    zh = data["zh"]
    kind = data["kind"]
    if kind in ("trace", "spectrum", "phase", "profile"):
        return _probe_figure(data)
    cw = data["waveform"] == "continuous"
    detail = ("CW" if cw else ("高斯脉冲" if zh else "Gaussian pulse")) + f"   ·   {data['center_nm']:g} nm"
    if kind == "ports":
        return _ports_figure(data, detail)
    fig = Figure(figsize=(8.2,4.65))
    colors = ("#006f83", "#bf5115", "#6253ac", "#4b5967")
    focus = kind in ("fwg","focus")
    if cw and not focus:
        if kind == "ring":
            title = "环形谐振器导模功率" if zh else "Ring · guided power"
            labels = ("直通 T","下载 D","反射 R","上载 Add") if zh else ("Through T","Drop D","Reflection R","Add")
            keys = ["T","D","R","add"]
        else:
            title = "法向入射功率" if zh else "Normal-incidence power"
            labels = (["FDTD R","理论 R","FDTD T","理论 T"] if zh else
                      ["FDTD R","Theory R","FDTD T","Theory T"])
            keys = ["R","theory_R","T","theory_T"]
            if kind in ("tff", "rt"):
                labels.append("裸界面 R" if zh else "Bare R")
                keys.append("reference_R")
            if "reference_measured_R" in data:
                labels.append("参考 R" if zh else "Ref. R")
                keys.append("reference_measured_R")
        _header(fig,title,detail)
        ax = fig.add_axes([.11,.14,.85,.68])
        levels = [data[key][0] for key in keys]
        bars = ax.bar(labels,levels,color=[*colors,"#5d8679","#90532b"][:len(keys)],width=.57)
        ax.bar_label(bars,labels=[f"{v:.4%}" for v in levels],padding=4,fontsize=8.5)
        ax.set(ylim=(min(0.,min(levels)),max(1.,max(levels))*1.13),
               ylabel="功率比" if zh else "Power fraction")
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce4e9",lw=.6)
        return fig
    if focus:
        lens = kind == "fwg"
        sample_label = ("光栅" if zh else "Grating") if lens else ("样品" if zh else "Sample")
        reference_label = ("参考" if zh else "Reference") if data.get("reference_keep") else (
            "无器件" if zh else "Blank")
        title = ("菲涅耳光栅场强" if zh else "Fresnel grating · intensity") if lens else (
            "轴向和横向场强" if zh else "Axial and transverse intensity")
        _header(fig, title, detail)
        two = "transverse" in data
        ax = fig.add_axes([.09,.16,.39 if two else .86,.62])
        x = data["x_nm"]
        ax.plot(x,data["intensity"],color=colors[0],label=sample_label)
        ax.plot(x,data["reference"],color=colors[1],ls="--",label=reference_label)
        if 0 <= data["focus_nm"] <= max(x):
            ax.axvline(data["focus_nm"],ls=":",color=colors[3],
                       label=("设计焦面 " if zh else "Design ")+f"{data['focus_nm']:g} nm")
        ax.plot([data["peak_nm"]],[max(data["intensity"])],"o",ms=4,color=colors[2],
                label=("峰值 " if zh else "Peak ")+f"{data['peak_nm']:g} nm")
        ax.set(xlabel="距出射面 (nm)" if zh else "Distance from exit (nm)",
               ylabel="归一化 |Ey|²" if zh else "Normalized |Ey|²", ylim=(0,None))
        axes = [ax]
        if two:
            cut = fig.add_axes([.573,.16,.39,.62])
            cut.plot(data["y_nm"],data["transverse"],color=colors[0],label=sample_label)
            cut.plot(data["y_nm"],data["transverse_reference"],ls="--",color=colors[1],
                     label=reference_label)
            width = f"{data['width_nm']:g} nm" if data['width_nm'] is not None else "N/A"
            cut.set(xlabel="横向位置 (nm)" if zh else "Transverse position (nm)", ylim=(0,None),
                    title=f"x = {data['plane_nm']:g} nm   ·   FWHM {width}")
            axes.append(cut)
    elif kind == "ring":
        _header(fig,"环形谐振器导模功率" if zh else "Ring · guided power",detail)
        ax = fig.add_axes([.11,.15,.85,.65])
        x = data["wavelength_nm"]
        for i,key in enumerate(("T","D","R","add")):
            if key in data:
                labels = ("直通","下载","反射","上载") if zh else ("Through","Drop","Reflection","Add")
                ax.plot(x,data[key],color=colors[i],marker="o" if cw else "",label=labels[i])
        ax.set(xlabel="波长 (nm)" if zh else "Wavelength (nm)",ylabel="功率比" if zh else "Power fraction")
        axes = [ax]
    else:
        _header(fig,"法向入射功率" if zh else "Normal-incidence power",detail)
        x = data["wavelength_nm"]
        axes = [fig.add_axes([left,.16,.375,.61]) for left in (.095,.596)]
        for i,(ax,key) in enumerate(zip(axes,("R","T"))):
            ax.plot(x,data[key],color=colors[i],lw=1.9,marker="o" if cw else "",label="FDTD")
            ax.plot(x,data["theory_"+key],color=colors[2],ls="--",marker="+" if cw else "",
                    ms=9,label="传输矩阵" if zh else "Transfer matrix")
            if i == 0 and kind in ("tff", "rt"):
                ax.plot(x,data["reference_R"],color=colors[3],ls=":",marker="s" if cw else "",
                        label="裸界面" if zh else "Bare interface")
                if "reference_measured_R" in data:
                    ax.plot(x,data["reference_measured_R"],color="#5d8679",ls="-.",
                            label="参考实测" if zh else "Measured reference")
            ax.set(xlabel="波长 (nm)" if zh else "Wavelength (nm)",
                   ylabel=(("反射率 R","透射率 T") if zh else ("Reflectance R","Transmittance T"))[i])
    for ax in axes:
        if not focus:
            ax.yaxis.set_major_formatter(PercentFormatter(1.))
            if cw:
                ax.set_xticks(x)
        ax.grid(color="#dce4e9",lw=.6)
        ax.legend(loc="best",framealpha=.9,fontsize=8)
    return fig


def _line_figure(data):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(8.2, 4.32))
    spectrum = data["kind"] == "spectrum"
    component = _symbol(data["component"])
    item, dt = data["item"], data["dt"]
    n = int(data["config"]["steps"])
    zh = data["zh"]
    size = item.get("size", [1, 1, 1])
    averaged = any(length > 1 for length in size)
    points, edges = _spatial_axes(data["config"], data["component"])
    coord = ", ".join(f"{(x[p] if n == 1 else (e[p] + e[p+n]) / 2):.4g}"
                      for p,n,x,e in zip(item["position"], size, points, edges))
    # The numeric detector ID and position also work when the name contains
    # characters unavailable in a headless system's font set.
    name = str(item.get("name", ""))
    if not name.isascii() or "$" in name or not name.isprintable() or len(name) > 15:
        name = ""
    label = name or ("探测器 " if zh else "Detector ") + str(data["detector"] + 1)
    if averaged:
        label += "  ·  空间均值，中心" if zh else "  ·  Spatial mean, center"
    else:
        label += "   ·  "
    label += f" ({coord}) µm"
    if spectrum:
        title = "幅度谱" if zh else "Amplitude spectrum"
    elif data["component"] == "I":
        title = "电流时域信号" if zh else "Current trace"
    else:
        title = "场时域信号" if zh else "Field trace"
    _header(fig, title + "   " + component, label)
    ax = fig.add_axes([0.118, 0.207, 0.835, 0.631])
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.grid(axis="y", color="#dce5eb", linewidth=0.65)
    ax.set_axisbelow(True)
    x, y = data["x"], data["y"]
    scalar, scale_text = _power_scale(y)
    y = y / scalar
    ax.set_ylabel(scale_text + ("仿真单位" if zh else "sim. units"))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, min_n_ticks=2))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=2))
    if spectrum:
        low, high = _spectrum_range(y)
        full_high = x[-1]
        x, y = x[low:high], y[low:high]
        ax.set_xlabel("频率 (THz)" if zh else "Frequency (THz)")
        ax.set_ylim(0, (float(y.max()) or 1.0) * 1.1)
        if len(x) <= 256:
            ax.vlines(x, 0, y, color="#8dbbc7", lw=1.1)
        ax.plot(x, y, color=_ACCENT, lw=1.25 if n >= 16 else 0,
                marker="o" if len(x) <= 256 else "",
                markersize=4.8 if len(x) <= 35 else 3.2, markeredgewidth=0)
        if zh:
            window = "周期 Hann 窗" if n >= 4 else "矩形窗"
            note = f"单边谱   ·   直流 = |均值|   ·   {window}"
        else:
            window = "periodic Hann" if n >= 4 else "rectangular"
            note = f"One-sided   ·   DC = |mean|   ·   {window}"
        note += f"   ·   N = {n}   ·   Δf = {1e-12 / (dt * n):.4g} THz"
        if low or x[-1] != full_high:
            shown, csv_to = ("显示", "CSV 至") if zh else ("Shown", "CSV to")
            note += f"   ·   {shown} {x[0]:.4g}–{x[-1]:.4g} THz   ·   {csv_to} {full_high:.4g} THz"
        elif n < 16:
            note += f"    ·    {len(x)} " + ("个频点" if zh else "frequency bins")
    else:
        ax.set_xlabel("采样时间 (fs)" if zh else "Sample time (fs)")
        ax.axhline(0, color=_LINE, lw=0.75)
        ax.plot(x, y, color=_ACCENT, lw=1.45, marker="o" if len(x) < 35 else "",
                markersize=3.2, markeredgewidth=0)
        method = "空间均值" if zh else "Spatial mean"
        if not averaged:
            method = "原始采样" if zh else "Raw detector samples"
        note = f"N = {n}    ·    Δt = {dt * 1e15:.5g} fs    ·    {method}"
    if len(x) > 1:
        ax.set_xlim(x[0], x[-1])
    fig.text(0.062, 0.035, note, color=_MUTED, size=8.3, va="bottom")
    return fig


def _chinese_font():
    """Fall back to English captions on installations without a CJK font."""
    from matplotlib.font_manager import fontManager

    available = {font.name for font in fontManager.ttflist}
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                   "PingFang SC", "SimHei", "WenQuanYi Micro Hei", "Noto Sans CJK JP"):
        if family in available:
            return family
    return None


def render_plot(result, kind="field", component=None, format="png", dpi=150,
                plane="xy", index=None, detector=0, lang="en", ports=False, scale=None,
                *, optics=None):
    """Return a PNG or vector PDF/SVG without importing pyplot or opening a GUI."""
    if lang not in ("en", "zh"):
        raise ValueError("语言应为 zh 或 en / Expected zh or en.")
    if format not in ("png", "pdf", "svg"):
        raise ValueError("Expected png, pdf or svg.")
    if not str(dpi).isdigit() or not 72 <= int(dpi) <= 600:
        raise ValueError("DPI must be an integer from 72 to 600.")
    data = _chart_data(result, kind, component, plane, index, detector, optics)
    with _RENDER_LOCK:
        import matplotlib as mpl
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        font = _chinese_font() if lang == "zh" else None
        data["zh"] = bool(font)
        if kind == "field":
            data["ports"] = ports
        style = {"font.family": font or "DejaVu Sans", "font.size": 9.5, "axes.labelsize": 10.2,
                 "axes.labelpad": 5, "axes.edgecolor": _LINE, "axes.linewidth": 0.75,
                 "axes.labelcolor": _INK, "xtick.color": _MUTED, "ytick.color": _MUTED,
                 "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
                 "mathtext.fontset": "dejavusans", "text.usetex": False,
                 "axes.facecolor": "white", "figure.facecolor": "white",
                 "pdf.fonttype": 42, "svg.fonttype": "path"}
        with mpl.rc_context(style):
            if scale not in (None, "linear", "asinh"):
                raise ValueError("Field scale must be linear or asinh")
            fig = (_field_figure(data, format != "png", scale) if kind == "field"
                   else _optical_figure(data) if kind == "optics" else _line_figure(data))
            try:
                FigureCanvasAgg(fig)
                output = BytesIO()
                fig.savefig(output, format=format, dpi=int(dpi), facecolor="white",
                            metadata={"Creator": "photfdtd"})
                return output.getvalue()
            finally:
                fig.clear()

