"""Independent, read-only mode history and headless exports.

A completed record is published by writing its small summary last. Never
deserialize a whole vector field while enumerating previous runs.
"""
import csv
from io import BytesIO, StringIO
from pathlib import Path
import shutil
import time
import uuid

import numpy as np

from . import project
from .jobs import Busy, JOB_ID, available_mib

_FIELDS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
_PARTS = ("auto", "real", "imag", "abs", "phase")


def _base(root):
    base = Path(root).resolve()/"modes"
    if base.is_symlink() or base.resolve() != base:
        raise KeyError("Invalid mode directory")
    return base


def _path(root, key, name):
    if not isinstance(key,str) or not JOB_ID.fullmatch(key):
        raise KeyError("Unknown mode record")
    path = _base(root)/key/name
    if path.resolve() != path or path.is_symlink() or not path.is_file():
        raise KeyError("Unknown mode record")
    return path


def store(root, request, result):
    """Commit a unique record, preserving the submitted project for reuse."""
    base = _base(root)
    base.mkdir(mode=0o700,exist_ok=True)
    if shutil.disk_usage(base).free < 96*2**20 or available_mib() < 735:
        raise Busy("模式存档空间或内存不足 / Not enough disk space or RAM for mode history")
    key = uuid.uuid4().hex
    folder = base/key
    folder.mkdir(mode=0o700)
    modes = result["modes"]
    summary = dict(id=key,created=time.time(),name=request["config"].get("name") or "Mode",
                   params=result["params"],axes=result["axes"],dimension=result["dimension"],
                   shape=result["shape"],count=len(modes),neff=[m["neff"] for m in modes])
    saved = dict(result,id=key,name=summary["name"],created=summary["created"])
    project.save(folder/"input.json",dict(config=request["config"],params=result["params"]))
    project.save(folder/"result.json",saved)
    project.save(folder/"summary.json",summary)
    return saved


def history(root):
    base = _base(root)
    if not base.exists():
        return []
    rows = []
    for folder in base.iterdir():
        try:
            path = _path(root,folder.name,"summary.json")
            if path.stat().st_size > 65536:
                continue
            summary = project.load(path)
            if summary["id"] == folder.name and isinstance(summary["created"],(int,float)):
                rows.append(summary)
        except (KeyError,ValueError,OSError,TypeError):
            continue
    return sorted(rows,key=lambda row:row["created"],reverse=True)


def _read(root, key, name, extra=0):
    _path(root,key,"summary.json")
    path = _path(root,key,name)
    if available_mib() < 650 + extra + 8*path.stat().st_size/2**20:
        raise Busy("读取模式结果的内存不足 / Insufficient memory for the requested modes")
    return project.load(path)


def load_result(root, key):
    return _read(root,key,"result.json")


def load_input(root, key):
    return _read(root,key,"input.json")


def _grid(result):
    nu,nv = result["shape"]
    left,right,bottom,top = result["extent_um"]
    return (left+(np.arange(nu)+.5)*((right-left)/nu),
            bottom+(np.arange(nv)+.5)*((top-bottom)/nv))


def _matrix(result, array):
    a = np.asarray(array,dtype=float)
    if a.shape != tuple(reversed(result["shape"])) or not np.isfinite(a).all():
        raise ValueError("模式截面数据无效 / Invalid mode cross section")
    return a


def _selected(result, number, component, part):
    from .plots import _integer
    i = _integer(number,len(result["modes"]),"Mode")
    if part not in _PARTS:
        raise ValueError("复数显示方式无效 / Invalid complex part")
    mode = result["modes"][i]
    if component == "index":
        # The section stores sqrt(1 / B_aa) for the propagation axis a.
        # This equals the material index only in an isotropic bulk region.
        label = "n"
        if result.get("config", {}).get("conformal"):
            label = "sqrt_1_over_B" + result["params"]["axis"] * 2
        return i, _matrix(result,result["index"]), label, "index"
    if component in ("magnitude","|E|","|H|"):
        letter = "H" if component == "|H|" else "E"
        mag = np.sqrt(sum(_matrix(result,mode[letter+axis])**2 for axis in "xyz"))
        return i,mag,"|E|" if letter=="E" else "|Z0H|","magnitude"
    if component not in _FIELDS:
        raise ValueError("未知电磁分量 / Invalid mode component")
    a = _matrix(result,mode[component])
    basis = result["components"][component]
    part = basis if part=="auto" else part
    if part == "abs":
        a = np.abs(a)
    elif part == "phase":
        a = np.where(a==0,np.nan,np.angle(a*1j if basis=="imag" else a,deg=True))
    elif part != basis:
        a = np.zeros_like(a)
    return i,a,("Z0" if component.startswith("H") else "")+component,part


def _npz(result):
    """Preserve physical axes and complex components using only numeric arrays and JSON."""
    data = {"index":_matrix(result,result["index"])}
    for axis,coord in zip(result["axes"],_grid(result)):
        data[axis+"_um"] = coord
    meta = {key:value for key,value in result.items() if key not in ("index","modes")}
    meta["modes"] = [{k:v for k,v in mode.items() if k not in (*_FIELDS,"magnitude")}
                     for mode in result["modes"]]
    data["metadata"] = project.dumps(meta)
    for k in ("neff","residual"):
        data[k] = np.array([mode[k] for mode in result["modes"]])
    for key in _FIELDS:
        a = np.stack([_matrix(result,m[key]) for m in result["modes"]])
        data[key] = a*1j if result["components"][key]=="imag" else a.astype(complex)
    data["magnitude"] = np.stack([_matrix(result,m["magnitude"]) for m in result["modes"]])
    buf = BytesIO()
    np.savez(buf,**data)
    return buf.getvalue()


def export_data(root, key, mode=0, component="Ey", part="auto", format="csv"):
    if format not in ("npz","csv"):
        raise ValueError("Expected npz or csv")
    result = _read(root,key,"result.json",32)
    if format=="npz":
        return _npz(result)
    i, a, name, selected = _selected(result,mode,component,part)
    horizontal, vertical = result["axes"]
    u,v = _grid(result)
    stream = StringIO(newline="")
    rows = csv.writer(stream)
    suffix = "phase_deg" if selected=="phase" else selected
    rows.writerow([horizontal+"_um",vertical+"_um",name if selected=="index" else
                   name.replace("Z0","Z0_")+"_"+suffix,"mode_index","neff","wavelength_nm"])
    for j, y in enumerate(v):
        rows.writerows((x,y,value if np.isfinite(value) else "",i,result["modes"][i]["neff"],
                        result["params"]["wavelength_nm"]) for x,value in zip(u,a[j]))
    return stream.getvalue().encode("utf-8")


def render_plot(root, key, mode=0, component="Ey", part="auto", format="svg",
                dpi=150, lang="zh"):
    """Draw one 1D or 2D section at actual global cell centers."""
    from .plots import _RENDER_LOCK, _chinese_font, _header, _INK
    if format not in ("png","svg","pdf") or lang not in ("en","zh"):
        raise ValueError("Unsupported plot type or language")
    if not str(dpi).isdigit() or not 72 <= int(dpi) <= 600:
        raise ValueError("Expected 72–600 dpi")
    result = _read(root,key,"result.json",max(48,8*(int(dpi)/100)**2))
    i, array, label, selected = _selected(result,mode,component,part)
    u,v = _grid(result)
    horizontal,vertical = result["axes"]
    with _RENDER_LOCK:
        import matplotlib as mpl
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        font = _chinese_font() if lang=="zh" else None
        style = {"font.family":font or "DejaVu Sans","font.size":10,"svg.fonttype":"path",
                 "pdf.fonttype":42,"axes.labelcolor":_INK,"axes.edgecolor":"#92a3b3",
                 "xtick.color":"#435e74","ytick.color":"#435e74","text.usetex":False}
        with mpl.rc_context(style):
            title = ("折射率截面" if font else "Refractive index") if selected=="index" else (
                f"模式 {i+1}" if font else f"Mode {i+1}")
            legend = {"phase":f"arg({label}) (°)", "real":f"Re({label})",
                      "imag":f"Im({label})","abs":f"|{label}|"}.get(selected,label)
            p = result["params"]
            if selected=="index" and label!="n":
                title = "共形截面" if font else "Conformal section"
                legend = r"$\sqrt{1/B_{" + p["axis"]*2 + "}}$"
            position = (p["position"]+.5)*result["spacing_nm"]/1000
            detail = f"{p['axis']} = {position:g} µm   ·   λ = {p['wavelength_nm']:g} nm"
            if selected!="index":
                detail += f"   ·   neff = {result['modes'][i]['neff']:.7f}"
            fig = Figure(figsize=(8.2,4.8))
            try:
                _header(fig,title+"   "+legend,detail)
                line = result["dimension"] == 1
                ax=fig.add_axes([.105,.18,.84 if line else .72,.635])
                ax.set_xlabel(horizontal+" (µm)")
                if line:
                    ax.plot(u,array[0],color="#087784",lw=1.65,
                            marker="o" if len(u)<45 else None,ms=3,
                            drawstyle="steps-mid" if selected=="index" else "default")
                    ax.set_ylabel(legend)
                    ax.set_xlim(result["extent_um"][:2])
                    ax.grid(axis="y",color="#dce5eb",lw=.7)
                    if selected=="phase":
                        ax.set_ylim(-190,190)
                else:
                    ax.set_ylabel(vertical+" (µm)")
                    limits = {}
                    cmap="viridis"
                    if selected=="phase":
                        cmap="twilight_shifted"
                        limits = dict(vmin=-180,vmax=180)
                    elif selected in ("real","imag"):
                        peak = float(np.abs(array).max()) or 1.
                        limits = dict(vmin=-peak,vmax=peak)
                        cmap="RdBu_r"
                    im = ax.imshow(array,origin="lower",extent=result["extent_um"],
                                   interpolation="nearest",cmap=cmap,aspect="equal",**limits)
                    bar = fig.colorbar(im,cax=fig.add_axes([.85,.18,.018,.635]))
                    if bar.solids is not None:
                        bar.solids.set_rasterized(True)
                info = " · ".join([f"Δ = {result['spacing_nm']:g} nm",
                                    f"{p['boundary'].upper()}",result["propagation"]])
                if selected!="index":
                    info += "   ·   "+("归一化场" if font else "Normalized fields")
                fig.text(.105,.035,info,size=8.5,color="#496477")
                FigureCanvasAgg(fig)
                stream=BytesIO()
                fig.savefig(stream,format=format,dpi=int(dpi),metadata={"Creator":"photfdtd"})
                return stream.getvalue()
            finally:
                fig.clear()
