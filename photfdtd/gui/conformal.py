"""Subcell material integration on electric Yee dual volumes.

The diagonal formulation stores diag(<ε>⁻¹ I + (<1/ε> - <ε>⁻¹) nnᵀ).
Optional XY coupling uses the same moments at magnetic cell centres.
For a locally flat interface the flux of the indicator through opposite
faces gives its normal. This is not an implementation of proprietary CMT.
"""
import math

import numpy as np

from . import devices

_BOX = {"waveguide", "box"}
_ROUND = {"circle", "ellipsoid", "fiber"}
_BANDS = {"sbend", "ysplitter", "taper", "arc", "ring", "mmi", "mzi",
          "directional_coupler", "awg_input", "awg_output"}


def _axes(c):
    """u indexes quadrature strips, v exact scan intervals, d the extrusion."""
    extrusion, scans = set(), set()
    for obj in c["objects"]:
        kind = obj["type"]
        if kind in _BOX:
            continue
        axis = "xyz".index(obj.get("axis", "x"))
        p = devices.parameters(obj)
        if kind == "gds":
            extrusion.add(2)
        elif kind in _ROUND and p["centered"]:
            extrusion.add(axis)
        elif kind in _BANDS and p["port_cells"]:
            scans.add(axis)
            extrusion.add(3-axis-int(axis == 0))
        else:
            raise ValueError(f"{kind}: 需要可积分的连续几何，旧模板请改用阶梯网格 / "
                             "Use a cell-defined planar contour or centered cylinder")
    if len(extrusion) > 1 or len(scans) > 1:
        raise ValueError("曲面需要共同挤出轴与扫描方向 / Align extrusion and planar contour axes")
    d = next(iter(extrusion), 2)
    u = next(iter(scans), int(d == 0))
    return u, 3-u-d, d


def check(c):
    if c.get("background_k") or any(o.get("k") for o in c["objects"]) or c.get("symmetry"):
        raise ValueError("共形网格仅支持无损正介质且不可镜像 / Use lossless dielectrics without symmetry")
    _axes(c)
    if c.get("conformal_tensor"):
        if c["shape"][2] != 1 or min(c["shape"][:2]) <= 1:
            raise ValueError("非对角项只支持 XY 平面 / Tensor coupling requires an XY grid")
        for src in c.get("sources",[]):
            if src.get("profile") == "mode" and src.get("type") == "line":
                axis = int(src["size"][1] == 1)
                j = 1-axis
                check_port(c,axis,src["position"][axis],src["position"][j],
                           src["position"][j]+src["size"][j])


def _layer(obj, axes):
    u, v, d = axes
    start, size = obj["start"], obj["size"]
    x, y, z = (start[i] for i in axes)
    w, h, t = (size[i] for i in axes)
    eps = obj["n"]**2
    kind = obj["type"]
    p = devices.parameters(obj)
    cuts = [x, x+w]
    slopes = []
    if kind == "gds":
        from ._gds_mesh import outlines
        g = obj["gds"]
        if g["dimension"] == 3:
            z = (g["z_nm"]-g["origin_nm"][2])/g["spacing_nm"]
            t = g["thickness_nm"]/g["spacing_nm"]
        rings = iter(outlines(obj))
        polys = []
        for poly in g["polygons"]:
            points = [next(rings) for _ in poly]
            a,b = np.concatenate(points).T[[u,v]]
            a1,b1 = np.concatenate([np.roll(q,-1,axis=0) for q in points]).T[[u,v]]
            cuts.extend((x+a).tolist())
            tilted = (a != a1) & (b != b1)
            slopes.append(np.column_stack((x+a[tilted],y+b[tilted],x+a1[tilted],y+b1[tilted])))
            polys.append((a,b,a1,b1))

    def intervals(points):
        """One list of disjoint or overlapping painted intervals per u sample."""
        rows = [[] for _ in points]
        local = points-x
        valid = np.flatnonzero((local >= 0) & (local < w))
        if not valid.size:
            return rows
        if kind == "gds":
            for a,b,a1,b1 in polys:
                for i in valid:
                    q = local[i]
                    cross = (a>q) != (a1>q)
                    hits = np.sort(b[cross]+(q-a[cross])*(b1[cross]-b[cross])/(a1[cross]-a[cross]))
                    if len(hits)%2:
                        raise ValueError("GDS 轮廓未闭合 / Open GDS contour")
                    rows[i].extend((y+l,y+r,eps) for l,r in zip(hits[::2],hits[1::2]) if r>l)
        elif kind in _BOX:
            for i in valid:
                rows[i].append((y,y+h,eps))
        elif kind in _ROUND:
            ratio = p["ratio"] if kind == "ellipsoid" else 1.
            rx, ry = (1.,ratio) if u < v else (ratio,1.)
            outer = min(w,h)/2
            radii = ([(outer, obj["n2"]**2), (p["core"]*outer, eps)]
                     if kind == "fiber" else [(outer,eps)])
            for radius, value in radii:
                widths = ry*np.sqrt(np.maximum(radius**2-((local[valid]-w/2)/rx)**2,0))
                for i,r in zip(valid,widths):
                    if r>0:
                        rows[i].append((y+h/2-r,y+h/2+r,value))
        else:
            for lower, upper in devices._bands(obj,p,local[valid]):
                for i,l,r in zip(valid,np.clip(lower,0,h),np.clip(upper,0,h)):
                    if r>l:
                        rows[i].append((y+l,y+r,eps))
        return rows
    return z, z+t, intervals, cuts, kind not in _BOX and kind != "gds", slopes


def _line(bounds, lo, hi, bg, intervals):
    """Integrate ε and 1/ε exactly between all v boundaries, last paint wins."""
    n = len(bounds)-1
    if not intervals:
        w = np.diff(bounds)
        return w*bg, w/bg, np.zeros(n)
    edges = np.unique(np.r_[bounds, np.asarray(intervals)[:,:2].ravel().clip(bounds[0],bounds[-1])])
    points = ((edges[1:]+edges[:-1])*.5).clip(lo,hi)
    values = np.full(len(points),bg,dtype=float)
    for left,right,value in intervals:
        values[np.searchsorted(points,left):np.searchsorted(points,right)] = value
    loc = np.searchsorted(edges,bounds)
    w = np.diff(edges)
    a = np.add.reduceat(w*values,loc[:-1])
    b = np.add.reduceat(w/values,loc[:-1])
    return a, b, values[loc[1:]-1]-values[loc[:-1]]


def _nodes(bounds, width, cuts, curved):
    # Split vertical edges exactly. Midpoint quadrature is needed only
    # for the remaining smooth or inclined boundaries.
    q = np.unique(np.r_[bounds,np.clip(cuts,bounds[0],bounds[-1])])
    sub = 12 if curved and width > 1 else 1
    w = np.diff(q)/sub
    mids = (q[:-1,None]+w[:,None]*(np.arange(sub)+.5)).ravel()
    owners = np.searchsorted(bounds,mids,side="right")-1
    # Sample just inside each face to ignore jumps in a neighbouring cube.
    pts = np.r_[mids,bounds[:-1]+1e-9,bounds[1:]-1e-9]
    return pts.clip(1e-10,width-1e-10), owners, np.repeat(w,sub)


def _plane(bounds, sizes, bg, layers):
    """Two area averages and the u/v surface fluxes for one stack interval."""
    x,y = bounds
    nx,ny = len(x)-1,len(y)-1
    if not layers:
        blank = np.zeros((4,nx,ny))
        area = np.diff(x)[:,None]*np.diff(y)[None,:]
        blank[0],blank[1] = bg*area,area/bg
        return blank
    cuts = [q for layer in layers for q in layer[3] if x[0] < q < x[-1]]
    # Between vertices and crossings with v faces, a straight boundary
    # varies linearly. One midpoint integrates each such segment exactly.
    # For extremely dense linework cap additional splits and use the
    # curved-interface quadrature instead of expanding the sample grid.
    curved = any(layer[4] for layer in layers)
    extra = []
    for layer in layers:
        for poly in layer[5]:
            for x0,y0,x1,y1 in poly:
                if max(x0,x1) <= x[0] or min(x0,x1) >= x[-1]:
                    continue
                face = y[(y>min(y0,y1)) & (y<max(y0,y1))]
                hit = x0+(face-y0)*(x1-x0)/(y1-y0)
                extra.extend(hit[(hit>x[0]) & (hit<x[-1])].tolist())
                if len(extra)>4096:
                    break
            if len(extra)>4096:
                break
        if len(extra)>4096:
            break
    if len(extra) > 4096:
        curved = True
    else:
        cuts.extend(extra)
    pts, owners, weights = _nodes(x, sizes[0], cuts, curved)
    out = np.zeros((4,nx,ny))
    # A dense GDS can intersect a scanline many thousands of times. Bound
    # temporary interval lists independent of the length of the scan.
    batch = min(512, max(1, 65536 // sum(len(layer[3])+8 for layer in layers)))
    for start in range(0,len(pts),batch):
        points = pts[start:start+batch]
        rows = [[] for _ in points]
        for layer in layers:
            for row,paint in zip(rows,layer[2](points)):
                row.extend(paint)
        for i, row in enumerate(rows,start):
            a,b,flux = _line(y,1e-10,sizes[1]-1e-10,bg,row)
            if i < len(weights):
                j,w = owners[i],weights[i]
                out[0,j] += w*a
                out[1,j] += w*b
                out[3,j] += w*flux
            else:
                side,j = divmod(i-len(weights),nx)
                out[2,j] += a if side else -a
    return out


def _effective(mean, inverse, gradient, component):
    """Project the inverse interface tensor, then return the diagonal ε."""
    norm2 = sum(g*g for g in gradient)
    weight = np.divide(gradient[component]**2,norm2,out=np.zeros_like(mean),where=norm2>1e-22)
    return 1./((1.-weight)/mean + weight*inverse)


def _volume(bounds, sizes, bg, layers, component):
    x,y,z = bounds
    amount = np.zeros((5, len(x)-1,len(y)-1,len(z)-1))
    cuts = [b for layer in layers for b in layer[:2]]
    split = np.unique(np.r_[z,np.clip(cuts,z[0],z[-1])])
    groups = {}
    for l,r in zip(split[:-1],split[1:]):
        point = min(max(.5*(l+r),1.e-10),sizes[2]-1.e-10)
        subset = tuple(i for i,layer in enumerate(layers) if layer[0] <= point < layer[1])
        j = int(np.searchsorted(z,l,side="right"))-1
        groups.setdefault(subset,[]).append((j,r-l,int(r==z[j+1])-int(l==z[j])))
    for subset, entries in groups.items():
        area = _plane((x,y),sizes,bg,[layers[i] for i in subset])
        for j,w,face in entries:
            amount[:4,:,:,j] += w*area
            if face:
                amount[4,:,:,j] += face*area[0]
    if component is None:
        return amount
    # Area fluxes divided by volume give the mean physical gradient.
    # Apply the same normalization to both material volume integrals.
    for width,axis in zip(map(np.diff,bounds),range(3)):
        extent = [1]*3
        extent[axis] = len(width)
        amount /= width.reshape(extent)
    return _effective(amount[0],amount[1],amount[2:],component)


def cell_tensors(c, roi=None):
    """Inverse tensor at XY magnetic cell centres, in xx, yy, xy, zz order.

    This is the constitutive tensor before gathering and scattering to the
    staggered electric edges. It contains no time-stepping or clipping rules.
    """
    if c["shape"][2] != 1:
        raise ValueError("Tensor coupling requires XY")
    axes = _axes(c)
    sizes = tuple(c["shape"][i] for i in axes)
    layers = [_layer(o,axes) for o in c["objects"]]
    if roi is None:
        roi = tuple(slice(0,n) for n in c["shape"])
    out = np.empty((roi[0].stop-roi[0].start, roi[1].stop-roi[1].start, 4))
    u = axes[0]
    step = max(1,65536//(out.size//(4*out.shape[u])))
    for a in range(roi[u].start,roi[u].stop,step):
        region = list(roi)
        b = min(a+step,roi[u].stop)
        region[u] = slice(a,b)
        bounds = [np.arange(region[i].start,region[i].stop+1,dtype=float) for i in axes]
        data = _volume(bounds,sizes,c["background_n"]**2,layers,None)
        mean, inv, *gradient = [f.transpose(np.argsort(axes))[:,:,0] for f in data]
        gx,gy = (gradient[axes.index(j)] for j in (0,1))
        norm2 = gx*gx+gy*gy
        tangent = 1./mean
        k = np.divide(np.maximum(inv-tangent,0.),norm2,out=np.zeros_like(mean),where=norm2>1.e-22)
        part = out.swapaxes(u,0)[a-roi[u].start:b-roi[u].start].swapaxes(u,0)
        part[...,0] = tangent+k*gx*gx
        part[...,1] = tangent+k*gy*gy
        part[...,2] = k*gx*gy
        part[...,3] = tangent
    return out


def check_port(c, axis, pos, low, high):
    """Reject tilted interfaces in a separable normal-mode aperture."""
    if not c.get("conformal_tensor"):
        return
    roi = [slice(0,1),slice(0,1),slice(0,1)]
    roi[axis] = slice(max(pos-2,0),min(pos+2,c["shape"][axis]))
    roi[1-axis] = slice(max(low-1,0),min(high+1,c["shape"][1-axis]))
    if np.max(np.abs(cell_tensors(c,roi)[...,2])) > 1.e-10:
        raise ValueError("矢量耦合界面穿过导模截面，请将端口移至直段 / "
                         "Move the modal plane into a straight lead without off-diagonal coupling")


def blocks(c, roi=None):
    """Yield disjoint (global x/y/z slices, float64 ε[...,3]) covering the ROI."""
    check(c)
    axes = _axes(c)
    sizes = tuple(c.get("_mesh_design_shape",c["shape"])[a] for a in axes)
    faces = ([np.asarray(e)/c["spacing_nm"] for e in c["_mesh_edges_nm"]]
             if "_mesh_edges_nm" in c else [np.arange(n+1,dtype=float) for n in c["shape"]])
    dual = [np.r_[e[0]-.5*(e[1]-e[0]),.5*(e[:-1]+e[1:])] for e in faces]
    layers = [_layer(obj,axes) for obj in c["objects"]]
    if roi is None:
        roi = [slice(0,n) for n in c["shape"]]
    order = np.argsort(axes)
    lengths = [roi[a].stop-roi[a].start for a in axes]
    chunk = max(1,65536//math.prod(lengths[1:]))
    for start in range(roi[axes[0]].start,roi[axes[0]].stop,chunk):
        region = list(roi)
        region[axes[0]] = slice(start,min(roi[axes[0]].stop,start+chunk))
        shape = tuple(s.stop-s.start for s in region)
        result = np.empty((*shape,3))
        for k,component in enumerate(axes):
            bounds = [(faces if component == a or c["shape"][a] == 1 else dual)[a][
                      region[a].start:region[a].stop+1] for a in axes]
            eps = _volume(bounds,sizes,c["background_n"]**2,layers,k)
            result[...,component] = eps.transpose(order)
        yield tuple(region),result


def section(c, roi):
    """Build only the narrow section needed by a standalone mode solve."""
    eps = np.empty(tuple(s.stop-s.start for s in roi)+(3,))
    for region, block in blocks(c,roi):
        local = tuple(slice(s.start-r.start,s.stop-r.start) for s,r in zip(region,roi))
        eps[local] = block
    return eps


def guide_profile(c, x, low, high):
    """Use the propagation coefficients for cutoff checks at an XY port."""
    check_port(c,0,x,low,high)
    roi = (slice(x-1,x+2),slice(low,high),slice(0,1))
    stack = section(c,roi)[:,:,0,:2]
    if not np.allclose(stack,stack[1],rtol=1.e-10,atol=0):
        raise ValueError("共形端口需位于直段 / Conformal port requires a uniform lead")
    return stack[1,:,::-1]
