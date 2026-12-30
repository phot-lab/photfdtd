"""Full-coordinate GUI adapter to staggered FDTD mirror domains.

The GUI specifies N material cells occupying [0,N]. Tangential electric
samples live on their N+1 boundaries and normal samples at half steps.
The final PEC node is a constraint, not an extra physical cell. Input,
probe, field and export indices remain 0..N-1 throughout.
"""
from math import prod
from threading import Lock

import numpy as np

from . import _spool, devices

_check_lock = Lock()


def _axes(c):
    return {"xyz".index(k): v for k, v in c["symmetry"].items()}


def _check_materials(c, axes):
    # Rasterize in exactly the worker's priority order. Test *materials*,
    # not names, object boxes or the possibly downsampled viewport.
    if not c["objects"]:
        return False
    # Only the integer tag volume is full-sized. Budget a second byte
    # mask, the level predicate and device-specific transient arrays.
    cells = prod(c["shape"])
    if cells >= 1 << 20:
        from .jobs import available_mib
        if available_mib() < 650 + 6*cells/(1 << 20):
            raise ValueError("镜像材料校验内存不足 / Insufficient memory for mirror validation")
    ids = {c["background_n"]: 0}
    labels = np.zeros(c["shape"], np.uint16)
    for obj in c["objects"]:
        section = tuple(slice(i, i+n) for i, n in zip(obj["start"], obj["size"]))
        dst = labels[section]
        tags = devices.mask_for(obj)
        if tags is None:
            dst[:] = ids.setdefault(obj["n"], len(ids))
        else:
            for level, key in ((1, "n"), (2, "n2")):
                if key in obj:
                    np.copyto(dst, ids.setdefault(obj[key], len(ids)), where=tags == level)
            del tags
    for a in axes:
        for index, plane in enumerate(labels):
            other = labels[-1-index] if a == 0 else np.flip(plane, axis=a-1)
            if not np.array_equal(plane, other):
                name = "XYZ"[a]
                raise ValueError(f"{name} 轴两侧实际材料不对称，请检查重叠和格点 / "
                                 f"Asymmetric material cells along {name}. Check overlap and rounding")
    return labels.min() != labels.max()


def check(c):
    signs = c.get("symmetry", {})
    if not isinstance(signs, dict) or any(
            k not in ("x","y","z") or type(s) is not int or s not in (-1,1)
            for k,s in signs.items()):
        raise ValueError("镜像轴须为 x、y、z，符号为 ±1 / Symmetry maps x, y, z to +1 or -1")
    if not signs:
        return None
    axes, shape = _axes(c), c["shape"]
    if any(key in c for key in ("analysis","capture","optical")):
        raise ValueError("镜像暂不支持专用采集和周期面，请切换为普通场采样 / "
                         "Use ordinary field probes without dedicated recording or periodic faces")
    if c.get("background_k") or any(o.get("k") for o in c["objects"]):
        raise ValueError("镜像要求无损介质 / Mirror reduction requires lossless materials")
    if any(d.get("type") == "current" for d in c["detectors"]):
        raise ValueError("镜像不支持电流探测器 / Current probes are unavailable with symmetry")
    for a in axes:
        if shape[a] < max(4, 2*c["pml"]+2):
            raise ValueError("镜像轴至少 4 格且 PML 间至少 2 格 / "
                             "Mirror axes need ≥4 cells and ≥2 interior cells")
    for i, src in enumerate(c["sources"]):
        kind, profile = src["type"], src.get("profile","plane")
        if kind == "soft" or kind == "plane" and profile != "mode":
            raise ValueError("镜像支持点源、线源、矢量导模面源 / "
                             "Use a point, line or vector mode plane with symmetry")
        size = src.get("size", [1]*3)
        pol = "xyz".index(src["polarization"])
        for a, sign in axes.items():
            label = f"S{i+1} · {'XYZ'[a]}"
            if profile == "mode" and size[a] == 1:
                raise ValueError(f"{label} 导模传播轴不能折叠 / {label} Cannot mirror a mode propagation axis")
            if sign != (-1 if pol == a else 1):
                raise ValueError(f"{label} 主电场分量须偶对称，请切换镜像符号 / "
                                 f"{label} The driven E component must be even. Reverse the mirror sign")
            # A vector port includes the low (zero) tangential boundary
            # sample. A scalar line/point specifies actual driven nodes.
            shift = int(pol != a and kind != "plane")
            if 2*src["position"][a]+size[a] != shape[a]+shift:
                raise ValueError(f"{label} 源未居中，需 2 × 起点 + 尺寸 = {shape[a]+shift} / "
                                 f"{label} Center the source on the Yee mirror plane "
                                 f"(2 × start + size = {shape[a]+shift})")
            if profile == "gaussian" and size[a] % 2 == 0:
                raise ValueError(f"{label} 空间高斯线源需奇数格 / {label} Use an odd Gaussian line span")
    # Multiple HTTP validations can race while the geometry editor is active.
    with _check_lock:
        heterogeneous = _check_materials(c, axes)
    if heterogeneous and not c.get("yee_average"):
        raise ValueError("非均匀镜像模型需开启 Yee 界面平均 / Enable Yee averaging for mirrored media")
    if heterogeneous and any(shape["xyz".index(s["polarization"])] == 1 for s in c["sources"]):
        raise ValueError("非均匀二维镜像模型请使用面内电偏振 / "
                         "Use in-plane E in nonuniform 2D mirror models")
    retained = [(n+1)//2+1 if a in axes else n for a,n in enumerate(shape)]
    return dict(shape=retained, full_shape=list(shape), fraction=prod(retained)/prod(shape))


def domain(c, full_reference):
    from photfdtd.fdtd._symmetry import MirrorDomain
    axes = c["symmetry"]
    nodes = tuple(n + int(k in axes) for k,n in zip("xyz",c["shape"]))
    mirror = MirrorDomain(nodes, {} if full_reference else axes, axes)
    # The GUI uses backward interface averages. Do not also apply the
    # forward averaging convention of the node-centred Python API.
    mirror.media_ready = True
    return mirror


def clip(obj, mask, shape):
    size = [min(n, m-i) for i,n,m in zip(obj["start"],obj["size"],shape)]
    if min(size) <= 0:
        return None, None
    if mask is not None:
        mask = mask[tuple(slice(n) for n in size)]
        if not mask.any():
            return None, None
    return dict(obj, size=size), mask


def cropped(grid, region):
    return tuple(slice(s.start, min(n,s.stop)) for s,n in zip(region,grid.shape))


def inverse_region(grid, region):
    # Solve modes on the complete aperture, never a truncated half port.
    mirror = getattr(grid,"_gui_mirror",None)
    if not mirror or not mirror.signs:
        return grid.inverse_permittivity_region(region)
    from photfdtd.fdtd.backend import backend as bd
    coords = [np.arange(s.start,s.stop) for s in region]
    plan = mirror.sampling_plan(coords,True,block=True)
    return bd.stack([grid.inverse_permittivity[index] for index,_ in plan], -1)


def verify_mode(grid, field, component):
    for name, sign in grid._gui_signs.items():
        axis = "xyz".index(name)
        if component == axis:
            values = field
            sign = -sign
        else:
            # Tangential E on the low aperture edge has a zero high ghost.
            if np.max(np.abs(field.take(0,axis=axis))) > 1.e-6:
                raise ValueError("模式面边缘不满足奇偶条件 / Incompatible mode aperture edge")
            values = field.swapaxes(0,axis)[1:].swapaxes(0,axis)
        if not np.allclose(values, sign*np.flip(values,axis), atol=1.e-6, rtol=1.e-6):
            raise ValueError(f"{name} 模式场不满足镜像要求 / Mode is not symmetric about {name}")


def _host(values):
    return values if isinstance(values,np.ndarray) else values.detach().cpu().numpy()


class Field(_spool.Member):
    """Write full-resolution NPY in slabs without a full host/device copy."""
    def __init__(self, grid, component):
        self.field = getattr(grid,component)
        self.electric = component == "E"
        self.mirror = grid._symmetry
        self.shape = tuple(grid._gui_shape)+(3,)
        self.dtype = np.dtype(str(self.field.dtype).split(".")[-1])

    def blocks(self):
        nx,ny,nz,_ = self.shape
        step = max(1,(1 << 18)//(ny*nz))
        for first in range(0,nx,step):
            coords = (np.arange(first,min(nx,first+step)),np.arange(ny),np.arange(nz))
            plan = self.mirror.sampling_plan(coords,self.electric,block=True)
            yield _host(self.mirror.gather(self.field,plan))

    def write(self,target):
        np.lib.format.write_array_header_1_0(target,dict(descr=self.dtype.str,
            fortran_order=False,shape=self.shape))
        for block in self.blocks():
            if not np.isfinite(block).all():
                raise ValueError("场中出现非有限值 / Non-finite field")
            target.write(memoryview(np.ascontiguousarray(block)).cast("B"))


def full_field(grid, component):
    """Explicit diagnostic expansion. Production export streams Field instead."""
    if not hasattr(grid,"_gui_shape"):
        return _host(getattr(grid,component))
    return np.concatenate(list(Field(grid,component).blocks()))
