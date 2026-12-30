"""Map a uniform design to a rectilinear Yee grid without moving the geometry."""
import math
from copy import deepcopy

import numpy as np


def widths(c):
    if "_mesh_edges_nm" in c:
        return tuple(np.diff(e) for e in c["_mesh_edges_nm"])
    from ..fdtd.mesh import widths_nm
    from .jobs import available_mib
    # Widths, edges, Python float lists, JSON encoder and serialized response
    # can coexist during preview. Check actual refined counts before allocation.
    budget = max(0,available_mib()-550)*2**20//192
    return widths_nm(c["shape"],c["spacing_nm"],c["mesh_regions"],c["pml"],max_axis_entries=budget)


def dt(c):
    return .99 / (299792458e9*math.sqrt(sum(1./min(w)**2 for w in widths(c) if len(w)>1)))


def _nearest(a,x):
    return int(np.argmin(np.abs(a-x)))


def _item(item, edges, dx, source=False):
    """Snap tangential E to low faces, normal E to centres, extents to faces."""
    result = deepcopy(item)
    size = item.get("size",[1]*3)
    label = ("E"+item["polarization"]) if source else item["component"]
    error = 0.
    for a,(i,l,e) in enumerate(zip(item["position"],size,edges)):
        if len(e)==2:
            continue
        if l>1:
            j, end = _nearest(e,i*dx), _nearest(e,(i+l)*dx)
            if end-j<2:
                raise ValueError("局部网格无法表示采样区 / Sampling extent is unresolved")
            result["size"][a] = end-j
            delta = max(abs(e[j]-i*dx),abs(e[end]-(i+l)*dx))
        else:
            center = (label[0] == "|" or
                      (label[0] == "E") == (label[-1] == "xyz"[a]))
            location = (i+.5*center)*dx
            samples = .5*(e[:-1]+e[1:]) if center else e[:-1]
            j = _nearest(samples,location)
            delta = abs(samples[j]-location)
        result["position"][a] = j
        error = max(error,float(delta))
    return result,error


def transverse(c, x, low, high):
    """Normalized y widths at an x-normal modal monitor."""
    if "_mesh_edges_nm" not in c:
        return None
    h = widths(c)
    _lead(h[0],x,c["spacing_nm"])
    return h[1][low:high]/c["spacing_nm"]


def _lead(w,x,dx):
    if not 0<x<len(w)-1 or not np.allclose(w[x-1:x+2],dx,rtol=1.e-9,atol=0):
        raise ValueError("请将模式源和测量面放在法向连续三个原步长网格中 / "
                         "Keep three nominal cells along the propagation axis at each port")


def map_config(c):
    """Return the worker view. All object contours remain in design coordinates."""
    from . import conformal, analysis, project, _modes
    if not c.get("mesh_regions"):
        return c, None
    if (c.get("conformal_tensor") or c.get("symmetry") or "optical" in c or
            c.get("analysis",c.get("capture",{})).get("kind") not in (None,"ports")):
        raise ValueError("局部网格支持全域对角共形、普通场及导模端口 / "
                         "Use a full domain with diagonal media and fields or modal ports")
    conformal.check(c)
    h = widths(c)
    shape = list(map(len,h))
    dx = c["spacing_nm"]
    edges = [np.r_[0.,np.cumsum(w)] for w in h]
    edge_lists = [e.tolist() for e in edges]
    mapped = dict(c,shape=shape,conformal=True,_mesh_edges_nm=edge_lists,
                  _mesh_design_shape=c["shape"])
    error = 0.
    for group in ("sources","detectors"):
        mapped[group]=[]
        for item in c[group]:
            kind = item.get("type","point")
            if kind in ("current","soft"):
                raise ValueError("局部网格不支持电流探测或电压源 / Use field probes and optical sources")
            new, delta = _item(item,edges,dx,group=="sources")
            error = max(error,delta)
            pos, size = new["position"],new.get("size",[1]*3)
            project._check_region(item["name"],new,shape,c["pml"],pos,size)
            if new.get("profile") == "mode":
                axis = (_modes.vector_axes(shape,new,c["pml"])[2] if kind=="plane"
                        else _modes.mode_axes(shape,new)[0])
                _lead(h[axis],pos[axis],dx)
            elif group=="sources" and kind in ("line","plane"):
                for w,i,l in zip(h,pos,size):
                    if l>1 and new.get("profile") == "gaussian" and not np.allclose(w[i:i+l],w[i]):
                        raise ValueError("高斯源横向需均匀 / Use a uniform aperture for a Gaussian source")
            mapped[group].append(new)
    if c.get("capture",{}).get("kind") == "ports":
        inlet = analysis.input_probe(c)
        mapped["_mesh_input"] = _item(inlet,edges,dx)[0] if inlet else None
    report = dict(shape=shape,edges_nm=edge_lists,min_nm=[float(w.min()) for w in h],
                  max_nm=[float(w.max()) for w in h],dt_fs=dt(mapped)*1e15,
                  sources=mapped["sources"],detectors=mapped["detectors"],
                  max_error_nm=error,material="conformal")
    return mapped,report
