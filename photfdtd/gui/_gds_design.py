"""Native top-view design curves, independent of FDTD voxelization."""
import math

import numpy as np

from . import devices


# Also consumed by the workbench before export. A model without a defined
# continuous top view must be identified as a grid projection.
CATALOG = dict(
    always=["box", "waveguide"],
    planar=["mmi", "taper", "sbend", "ysplitter", "directional_coupler", "mzi"],
    port=["arc", "ring", "awg_input", "awg_output", "phc_waveguide"],
    centered=["circle", "ellipsoid", "fiber", "cone"],
    focal=["fwg"],
    layered=["tff", "grating"],
)


def layout_source(obj):
    """Source of a layout-mode polygon: imported mask, design, or sampled grid."""
    kind = obj["type"]
    if kind == "gds":
        return "mask"
    p = obj.get("params", {})
    planar = obj.get("axis", "x") in ("x", "y")
    if (kind in CATALOG["always"]
            or planar and kind in CATALOG["planar"]
            or planar and kind in CATALOG["port"] and p.get("port_cells",7 if kind=="phc_waveguide" else 0)
            or kind in CATALOG["centered"] and p.get("centered")
            or planar and kind in CATALOG["focal"] and p.get("focal_cells")
            or kind in CATALOG["layered"] and p.get("exact_layers")):
        return "design"
    return "grid"


def _strip(x, lo, hi):
    return np.column_stack((np.r_[x, x[::-1]], np.r_[lo, hi[::-1]]))


def _box(x1, y1, x2, y2):
    return np.array([[x1,y1],[x1,y2],[x2,y2],[x2,y1]], float)


def _angles(radius, tol, span=2*math.pi):
    # A circular chord deviates by r*(1-cos(dtheta/2)). Include all
    # quadrants exactly, so extrema and coupling interfaces never drift.
    quarters = round(span/(math.pi/2))
    count = max(4, math.ceil(math.pi/2 * math.sqrt(radius/(8*tol)))) * quarters
    if count > 16000:
        raise ValueError("圆弧采样点过多 / Excessive arc complexity for the chosen precision")
    return np.linspace(0.,span,count+1)


def _ellipse(center, rx, ry, tol):
    t = _angles(max(rx,ry),tol)[:-1]
    return center + np.column_stack((rx*np.cos(t), ry*np.sin(t)))


def _racetrack(length, width, straight, r, tol):
    t = _angles(r,tol,math.pi)-math.pi/2
    right = np.column_stack((straight/2+r*np.cos(t), r*np.sin(t)))
    return np.vstack((right,-right)) + [length/2,width/2]


def _adapt(knots, curves, tol):
    """Subdivide a smooth design function using chord errors in cell units.

    Each transition and discontinuity is a knot. Quarter-interval seeds
    keep an inflected S curve from degenerating into its end-to-end chord.
    """
    knots = np.unique(knots)
    x = np.unique(np.linspace(knots[:-1],knots[1:],5).ravel())
    for _ in range(20):
        if len(x)>16000:
            break
        values = np.asarray(curves(x))
        mid = (x[1:]+x[:-1])/2
        error = np.abs(np.asarray(curves(mid)) - (values[...,1:]+values[...,:-1])/2)
        refine = (error > tol).reshape(-1,len(mid)).any(axis=0)
        if not refine.any():
            return x, values
        x = np.sort(np.r_[x,mid[refine]])
    raise ValueError("曲线采样点过多 / Excessive curve complexity for the chosen precision")


def _bands(obj, p, length, width, tol):
    kind = obj["type"]
    knots = [0,length]
    if kind == "ysplitter":
        knots += [p["transition_cells"] or length/4]
    elif kind in ("mmi","awg_input","awg_output"):
        taper = ((p["transition_cells"] or length/6) if kind == "mmi"
                 else (p["horn_cells"] or .19*length))
        knots += [taper,length-taper]
    elif kind in ("directional_coupler","mzi"):
        t = p["transition_cells"] or length/(6 if kind=="mzi" else 3)
        end = .46*length if kind=="mzi" else length
        knots += [t,end-t,end,length-end,length-end+t,length-t]
    x, bands = _adapt(knots,lambda x: list(devices._bands(obj,p,x)),tol)
    for low,high in bands:
        select = np.isfinite(low) & np.isfinite(high)
        if select.sum()<2:
            raise ValueError("器件缺少端口区间 / Missing device interval")
        yield _strip(x[select],low[select],high[select])


def _primitives(obj, p, length, width, tol):
    """Legacy composite models use the constructor's dimensions directly.

    Template X maps to the transverse coordinate, Z to propagation. Align
    odd-width taper ends with their straight leads at integer cell edges.
    """
    parts = [part for part in devices._constructor(obj["type"],p)._internal_objects
             if hasattr(part, "xlength")]
    x0, y0 = min(q.z for q in parts), min(q.x for q in parts)
    sx = length/(max(q.z+q.zlength for q in parts)-x0)
    sy = width/(max(q.x+q.xlength for q in parts)-y0)
    for part in parts:
        x, y, n, w = part.z-x0, part.x-y0, part.zlength, part.xlength
        kind = type(part).__name__
        if kind=="Waveguide":
            points = _box(x,y,x+n,y+w)
        elif kind=="Taper":
            narrow = w//2-part.width//2
            lo = np.array([narrow,0]) if part.direction else np.array([0,narrow])
            hi = np.array([narrow+part.width,w]) if part.direction else np.array([w,narrow+part.width])
            points = _strip(np.array([x,x+n]),lo+y,hi+y)
        elif kind=="Sbend":
            u,offset = _adapt([0.,1.],lambda u: (w-part.width)*devices._smooth(u),tol/sy)
            base = y + (offset if part.direction>0 else w-part.width-offset)
            points = _strip(x+n*u,base,base+part.width)
        else:
            raise ValueError(f"未识别的设计图元 / Unsupported design primitive: {kind}")
        yield points * [sx,sy]


def _design(obj, tag, tol):
    """Yield (add, local XY polygon). Boolean operations precede layer union."""
    p = devices.parameters(obj)
    kind = obj["type"]
    axis = "xyz".index(obj.get("axis","x"))
    nx,ny,nz = obj["size"]
    length,width = obj["size"][axis],obj["size"][int(axis==0)]
    if kind in CATALOG["always"]:
        yield True,_box(0,0,nx,ny)
        return
    if kind in CATALOG["centered"]:
        yield from _solid(obj,p,tag,tol)
        return
    if kind in CATALOG["layered"]:
        n = p["periods"]
        if axis==2:
            yield True,_box(0,0,nx,ny)
            return
        for i in range(n):
            lo,hi = round(i*length/n),round((i+1)*length/n)
            mid = round((i+p["duty"])*length/n)
            if not lo<mid<hi:
                raise ValueError("网格无法分辨膜层 / Unresolved individual layers")
            yield True, _box(lo if tag==1 else mid,0,mid if tag==1 else hi,width)
        return
    if kind=="phc_waveguide":
        yield from _phc(p,length,width,tol)
    elif kind=="fwg":
        yield from _fresnel(p,length,width,tol)
    elif not p["port_cells"]:
        for poly in _primitives(obj,p,length,width,tol):
            yield True,poly
    elif kind in ("ring","arc"):
        # Validate against the same dimension and gap rules as the solver.
        list(devices._bands(obj,p,np.array([0.])))
        port = p["port_cells"]
        if kind=="arc":
            t = _angles(width,tol,math.pi/2)
            unit = np.column_stack((np.cos(t),np.sin(t)))
            yield True,np.vstack((width*unit,(width-port)*unit[::-1]))
        else:
            gap = p["gap_cells"] or round(p["gap"]*width)
            outer = width/2-port-gap
            yield True,_racetrack(length,width,p["straight_cells"],outer,tol)
            yield False,_racetrack(length,width,p["straight_cells"],outer-port,tol)
            yield True,_box(0,0,length,port)
            yield True,_box(0,width-port,length,width)
    else:
        for poly in _bands(obj,p,length,width,tol):
            yield True,poly


def _solid(obj,p,tag,tol):
    axis = "xyz".index(obj.get("axis","x"))
    kind = obj["type"]
    nx,ny,nz = obj["size"]
    length,width = obj["size"][axis],obj["size"][int(axis==0)]
    radius = min(n for i,n in enumerate(obj["size"]) if i!=axis)/2
    if kind=="cone" and p["lead_cells"]+p["tail_cells"]>=length:
        raise ValueError("直段过长 / Uniform leads must be shorter than the cone")
    if axis==2:
        r = radius*p["core"] if kind=="fiber" and tag==1 else radius
        ry = r*p["ratio"] if kind=="ellipsoid" else r
        yield True,_ellipse([nx/2,ny/2],r,ry,tol)
        if kind=="fiber" and tag==2:
            yield False,_ellipse([nx/2,ny/2],r*p["core"],r*p["core"],tol)
    else:
        if kind=="cone":
            x = np.array([0,p["lead_cells"],length-p["tail_cells"],length])
            r = radius*np.array([1,1,p["ratio"],p["ratio"]])
            yield True,_strip(x,width/2-r,width/2+r)
        else:
            # The cladding and core overlap when projected through Z.
            r = radius*p["core"] if kind=="fiber" and tag==1 else radius
            yield True,_box(0,width/2-r,length,width/2+r)


def _phc(p,length,width,tol):
    pitch,r,rows = p["pitch_cells"],p["radius_cells"],p["rows"]
    t,port = p["transition_cells"],p["port_cells"]
    dy = pitch*math.sqrt(3)/2
    span = length-2*t
    mouth = p["aperture_cells"] or port
    if 2*r>=pitch or rows*dy+r>width/2 or max(port,mouth)>width or span<2*pitch:
        raise ValueError("光子晶体参数无效 / Check PhC diameter, rows and port dimensions")
    yield True,_box(t,0,length-t,width)
    if t:
        x,w = _adapt([0,t],lambda x: (port+(mouth-port)*devices._smooth(x/t))/2,tol)
        for xx in (x,length-x):
            yield True,_strip(xx,width/2-w,width/2+w)
    for j in range(-rows,rows+1):
        if j==0 and p["defect"]:
            continue
        for i in range(-math.ceil(span/pitch),math.ceil(span/pitch)+1):
            cx = (i+(j%2)/2)*pitch
            if abs(cx)<=span/2-r:
                yield False,_ellipse([length/2+cx,width/2+j*dy],r,r,tol)


def _fresnel(p,length,width,tol):
    # Compute every phase reset analytically. A chord must never traverse
    # the discontinuity between two adjacent 2π zones.
    f,wl = p["focal_cells"],p["wavelength_cells"]
    count = math.ceil((math.hypot(f,width/2)-f)/wl)
    for i in range(count):
        low = math.sqrt(i*wl*(2*f+i*wl))
        high = min(width/2,math.sqrt((i+1)*wl*(2*f+(i+1)*wl)))
        if high<=low:
            continue
        y,x = _adapt([low,high],lambda y: length*((np.hypot(f,y)-f)/wl-i),tol)
        for sign in (1,-1):
            yield True,_strip(width/2+sign*y,x,np.full_like(x,length))[:,::-1]


def region(db,obj,tag,origin,dx,precision):
    """Quantize only after the continuous contours are in global coordinates."""
    if precision>dx:
        raise ValueError("导出精度不能粗于网格 / Use precision at least as fine as the mesh")
    start = np.asarray(obj["start"][:2])
    base = np.asarray(origin)+start*dx
    extent = np.asarray(obj["size"][:2])
    bounds = np.rint(np.r_[base,base+extent*dx]/precision)
    if np.any(bounds < -2**31) or np.any(bounds > 2**31-1):
        raise ValueError("坐标超出 GDS 范围 / Coordinates exceed GDS database limits")
    out = db.Region()
    holes = db.Region()
    swap = obj.get("axis","x")=="y" and obj["type"] not in CATALOG["always"]
    vertices = 0
    for add,points in _design(obj,tag,.25*precision/dx):
        if swap:
            points = points[:,::-1]
        vertices += len(points)
        if vertices>250000:
            raise ValueError("设计顶点数超过 25 万 / Design exceeds 250,000 vertices")
        coords = np.rint((points*dx+base)/precision)
        if not np.isfinite(coords).all() or np.any(coords < -2**31) or np.any(coords > 2**31-1):
            raise ValueError("无效设计边界 / Invalid design boundary")
        polygon = db.Polygon([db.Point(x,y) for x,y in coords.astype(np.int64).tolist()])
        if polygon.area()<=0:
            raise ValueError("设计图元未分辨，请提高精度 / Refine precision to resolve design polygons")
        (out if add else holes).insert(polygon)
    # Usable shape is restricted to the object's finite simulation box.
    result = (out-holes) & db.Region(db.Box(*map(int,bounds)))
    if result.is_empty():
        raise ValueError("连续轮廓为空 / Empty design outline")
    return result.merged()
