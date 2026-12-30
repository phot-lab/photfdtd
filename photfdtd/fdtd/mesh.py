"""Separable, positive Yee cell widths. No volume-sized metric arrays."""

import math

import numpy as np


MAX_GRID_CELLS = 32_000_000


def _ramp(length, a, b, coarse, ratio, budget):
    """Plan the shortest graded gap without allocating candidate vectors."""
    if not length:
        return [] if max(a,b) <= ratio*min(a,b)*(1+1e-12) else None
    if length > budget:
        return None
    if a == b == coarse:
        return [(length,coarse)]
    total = length*coarse
    log_r = math.log(ratio)
    def growing(n, edge):
        # Sum min(coarse, edge*r**i), i=1..n.
        k = min(n, max(0, int(math.log(coarse/edge)/log_r)))
        return edge*ratio*math.expm1(k*log_r)/(ratio-1) + (n-k)*coarse
    def split(n, delta):
        return min(n,max(0,math.floor((n+1+delta/log_r)*.5)))
    def upper(n):
        k = split(n,math.log(b/a))
        return growing(k,a)+growing(n-k,b)
    lo, hi = length, budget
    if upper(hi) < total*(1-1e-13):
        return None
    while lo < hi:
        mid = (lo+hi)//2
        if upper(mid) >= total*(1-1e-13):
            hi = mid
        else:
            lo = mid+1
    n = lo
    k = split(n,math.log(a/b))
    minimum = -(a*math.expm1(-k*log_r)+b*math.expm1(-(n-k)*log_r))/(ratio-1)
    if (abs(math.log(a/b)) > (n+1)*log_r+1e-12 or minimum > total*(1+1e-12)):
        return None
    return [(n,a,b,coarse,log_r,total)]


def _gap(length, a, b, coarse, ratio, budget):
    if length<0 or length>budget:
        return None
    if a != b and (a==coarse or b==coarse):
        for span in range(1,min(length,128)+1):
            flat = length-span
            ramp = _ramp(span,a,b,coarse,ratio,budget-flat)
            if ramp is not None:
                coarse_run = [(flat,coarse)] if flat else []
                return coarse_run+ramp if a==coarse else ramp+coarse_run
    return _ramp(length,a,b,coarse,ratio,budget)


def _build_axis(plan):
    result = np.empty(sum(segment[0] for segment in plan))
    start = 0
    for n,*params in plan:
        out = result[start:start+n]
        start += n
        if len(params)==1:
            out.fill(params[0])
            continue
        a,b,coarse,log_r,total = params
        gain = np.exp(np.minimum(np.arange(1,n+1)*log_r,700))
        high = np.minimum(np.minimum(a*gain,b*gain[::-1]),coarse)
        low = np.maximum(a/gain,b/gain[::-1])
        span = high.sum()-low.sum()
        fraction = min(1.,max(0.,(total-low.sum())/span)) if span>0 else 1.
        out[:] = low+fraction*(high-low)
        out *= total/out.sum()
    return result


def widths_nm(shape,spacing_nm,mesh_regions,pml=0, *, max_axis_entries=None):
    """Refine selected intervals on a design grid without changing its extent.

    Lengths are in nm. A refinement region has axis, start_nm, end_nm,
    spacing_nm (maximum step), and optional growth (adjacent step ratio).
    Expand regions outwards to old grid lines. Touching intervals share
    the tighter limit. Retain at least pml+1 coarse cells on each PML face.
    """
    if (len(shape)!=3 or any(type(n) not in (int,np.int32,np.int64) or n<1 for n in shape)
            or math.prod(map(int,shape)) > MAX_GRID_CELLS
            or type(pml) is not int or pml<0 or not math.isfinite(spacing_nm) or spacing_nm<=0
            or not isinstance(mesh_regions,(list,tuple)) or len(mesh_regions)>64):
        raise ValueError("网格尺寸或区域数无效 / Invalid shape, spacing or region count")
    base = float(spacing_nm)
    groups = [[],[],[]]
    for r in mesh_regions:
        required = {"axis","start_nm","end_nm","spacing_nm"}
        if (not isinstance(r,dict) or not required.issubset(r) or set(r)-required-{"growth"}
                or r["axis"] not in ("x","y","z")
                or any(type(v) not in (int,float) or not math.isfinite(v)
                       for k,v in r.items() if k!="axis")):
            raise ValueError("加密区域参数无效 / Invalid refinement region")
        axis = "xyz".index(r["axis"])
        start,stop,step,growth = r["start_nm"],r["end_nm"],r["spacing_nm"],r.get("growth",1.25)
        if not (shape[axis]>1 and 0<=start<stop<=shape[axis]*base*(1+1e-13)
                and .01<=step<=base and 1<growth<=2):
            raise ValueError("加密区域须在有效轴内，步长 0.01 nm 至原步长，增长率 (1,2] / "
                             "Use an active axis, 0.01 nm to base step, and growth in (1,2]")
        if step < base:
            lo = math.floor(start/base+1e-12)
            hi = math.ceil(stop/base-1e-12)
            groups[axis].append((lo,max(lo+1,hi),step,growth))
    plans = []
    counts = list(map(int,shape))
    for axis,regions in enumerate(groups):
        n = int(shape[axis])
        if not regions:
            plans.append([(n,base)])
            continue
        ratio = min(r[3] for r in regions)
        merged = []
        for lo,hi,step,_ in sorted(regions):
            if merged and lo<=merged[-1][1]:
                a,b,h = merged.pop()
                lo,hi,step = a,max(b,hi),min(step,h)
            merged.append((lo,hi,step))
        reserve = pml+1 if pml else 0
        budget = MAX_GRID_CELLS // math.prod(counts[:axis]+counts[axis+1:])
        # Other axes can only grow. Reserve both unrefined PML faces.
        chunks = [(reserve,base)]
        remaining = budget-2*reserve
        prev,edge = reserve,base
        for lo,hi,step in merged + [(n-reserve,n-reserve,base)]:
            length = (hi-lo)*base
            if length > budget*step*(1+1e-13):
                raise ValueError("局部网格超过总格数上限 / Refined mesh exceeds 32M total cells")
            count = max(1,math.ceil(length/step-1.e-12))
            local = length/count if length else base
            if length:
                remaining -= count
            if remaining < 0 or lo-prev > remaining:
                raise ValueError("局部网格超过总格数上限 / Refined mesh exceeds 32M total cells")
            span = lo-prev
            if not pml and (prev==0 or hi==lo) and span==0:
                gap = []
            else:
                gap = _gap(span,edge,local,base,ratio,remaining)
            if gap is None:
                raise ValueError("过渡带不足，请缩小加密区或远离 PML / Leave room for grading and PML")
            remaining -= sum(part[0] for part in gap)
            chunks.extend(gap)
            if length:
                chunks.append((count,local))
            prev,edge = hi,local
        chunks.append((reserve,base))
        counts[axis] = sum(part[0] for part in chunks)
        plans.append(chunks)
    if max_axis_entries is not None and sum(counts)>max_axis_entries:
        raise ValueError("内存不足以展开网格坐标 / Insufficient available RAM for coordinate arrays")
    return tuple(_build_axis(plan) for plan in plans)


def initialize(grid, supplied):
    """Construct double-precision primal and dual coordinates before allocation."""
    if supplied is None:
        return
    if len(supplied)!=3:
        raise ValueError("cell_widths must contain three axis entries")
    primal,dual,edges = [],[],[]
    variable = False
    for name,n,values in zip("xyz",grid.shape,supplied):
        attr = "grid_spacing_" + name
        if values is None:
            h = np.full(n,getattr(grid,attr),dtype=float)
        else:
            raw = np.asarray(values)
            if raw.shape!=(n,) or raw.dtype.kind not in "fiu":
                raise ValueError("cell_widths must match the integer grid shape")
            h = np.array(raw,dtype=float,copy=True)
        lines = np.r_[0.,h.cumsum()]
        if not np.isfinite(lines).all() or np.any(np.diff(lines)<=0):
            raise ValueError("Expected finite, positive resolvable Yee cells")
        variable |= bool(np.any(h!=h[0]))
        setattr(grid,attr,float(h.min()))
        d = h.copy()
        d[1:] = .5*(h[1:]+h[:-1])
        h.flags.writeable = d.flags.writeable = lines.flags.writeable = False
        primal.append(h)
        dual.append(d)
        edges.append(lines)
    grid.cell_widths,grid.dual_widths,grid.cell_edges = tuple(primal),tuple(dual),tuple(edges)
    grid.nonuniform = variable


def metrics(grid):
    """Materialize the O(nx+ny+nz) metric vectors in the working precision."""
    if not grid.nonuniform:
        return
    dtype = np.float32 if "float32" in str(grid.E.dtype) else np.float64
    values = np.stack([np.concatenate(seq) for seq in (grid.cell_widths,grid.dual_widths)]).astype(dtype)
    if not np.isfinite(values).all() or values.min()<=0 or not np.isfinite(1./values).all():
        raise ValueError("Mesh is outside backend precision")
    if not isinstance(grid.E,np.ndarray):
        import torch
        values = torch.as_tensor(values,device=grid.E.device)
    grid._widths = values
    if getattr(grid.E,"is_cuda",False):
        grid._inv_widths = values.reciprocal()


def steps(grid,electric):
    data = grid._widths[int(electric)]
    return (data[:grid.Nx],data[grid.Nx:grid.Nx+grid.Ny],data[grid.Nx+grid.Ny:])


def curl(grid,field,electric):
    """Fallback for non-contiguous arrays and unaccelerated PyTorch devices."""
    from .backend import backend as bd
    result = bd.zeros(field.shape,dtype=field.dtype)
    for axis,delta in enumerate(steps(grid,electric)):
        if grid.shape[axis] == 1:
            continue
        u,v = (axis+1)%3,(axis+2)%3
        src = field.swapaxes(0,axis)
        dest = result.swapaxes(0,axis)
        region = slice(1,None) if electric else slice(None,-1)
        d = delta[region,None,None]
        dest[region,...,v] += (src[1:,...,u]-src[:-1,...,u])/d
        dest[region,...,u] -= (src[1:,...,v]-src[:-1,...,v])/d
    return result
