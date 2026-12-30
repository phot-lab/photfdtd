"""GDS project geometry. Reading saved projects does not require KLayout."""
import math

import numpy as np


def number(v, lo, hi, label, *, integer=False):
    if type(v) not in ((int,) if integer else (int,float)) or not lo <= v <= hi:
        raise ValueError(f"{label} 无效 / Invalid {label} ({lo}…{hi})")
    return v


def layer_key(row):
    return tuple(number(row.get(k), 0, 65535, k, integer=True) for k in ("layer","datatype"))


def _cells(g):
    """Cover the XY polygon bounds. Quantize each Z interface only once."""
    dx, unit = g["spacing_nm"], g["dbu_nm"]
    start, size = [], []
    for a in range(2):
        values = [p[a] for poly in g["polygons"] for p in poly[0]]
        low = math.floor((min(values)*unit-g["origin_nm"][a])/dx + 1.e-10)
        high = math.ceil((max(values)*unit-g["origin_nm"][a])/dx - 1.e-10)
        start.append(low)
        size.append(high-low)
    if g["dimension"] == 3:
        z = (g["z_nm"]-g["origin_nm"][2])/dx
        lo = math.floor(z+.5+1.e-10)
        hi = math.floor(z+g["thickness_nm"]/dx+.5+1.e-10)
        if hi <= lo:
            raise ValueError("膜厚无法用当前网格表示 / Refine the grid to resolve layer thickness")
        start.append(lo)
        size.append(hi-lo)
    else:
        start.append(0)
        size.append(1)
    return start, size


def remesh(obj, dx):
    obj["gds"]["spacing_nm"] = dx
    obj["start"], obj["size"] = _cells(obj["gds"])


def validate(obj, dx=None, shape=None):
    g = obj.get("gds")
    if (obj.get("axis") != "z" or "params" in obj or "n2" in obj or not isinstance(g,dict)
            or set(g) != {"layer","datatype","cell","dbu_nm","polarity","origin_nm","spacing_nm",
                          "z_nm","thickness_nm","dimension","clip","polygons","wavelength_nm"}):
        raise ValueError("GDS 参数无效 / Invalid GDS layer metadata")
    layer_key(g)
    number(g["dbu_nm"],.000001,1.e6,"DBU")
    number(g["spacing_nm"],.01,1.e6,"spacing_nm")
    number(g["dimension"],2,3,"dimension",integer=True)
    number(g["z_nm"],-1.e12,1.e12,"z_nm")
    number(g["thickness_nm"],1.e-9 if g["dimension"]==3 else 0,1.e12,"thickness_nm")
    number(g["wavelength_nm"],.01,1.e9,"wavelength_nm")
    if (g["polarity"] not in ("positive","negative") or not isinstance(g["cell"],str)
            or not 1 <= len(g["cell"]) <= 255 or not g["cell"].isprintable()
            or not isinstance(g["origin_nm"],list) or len(g["origin_nm"])!=3
            or not isinstance(g["clip"],list) or len(g["clip"])!=4
            or not isinstance(g["polygons"],list) or not g["polygons"]):
        raise ValueError("GDS 坐标或轮廓无效 / Invalid GDS coordinates or contours")
    for v in g["origin_nm"]:
        number(v,-1.e15,1.e15,"origin_nm")
    for v in g["clip"]:
        number(v,-2**31,2**31-1,"clip",integer=True)
    count = 0
    for poly in g["polygons"]:
        if not isinstance(poly,list) or not poly:
            raise ValueError("GDS 多边形为空 / Empty GDS polygon")
        for ring in poly:
            if not isinstance(ring,list) or len(ring)<3:
                raise ValueError("GDS 轮廓至少三个顶点 / Expected ≥3 vertices")
            count += len(ring)
            if count > 20000:
                raise ValueError("GDS 顶点数过多 / Too many GDS vertices")
            for point in ring:
                if (not isinstance(point,list) or len(point)!=2
                        or any(type(v) is not int or not g["clip"][a]<=v<=g["clip"][a+2]
                               for a,v in enumerate(point))):
                    raise ValueError("GDS 顶点越界 / Invalid GDS vertex")
    if (dx is not None and dx != g["spacing_nm"] or shape and
            (shape[0]<=1 or shape[1]<=1 or (shape[2]==1)!=(g["dimension"]==2))
            or _cells(g) != (obj["start"],obj["size"])):
        raise ValueError("GDS 坐标、维度或间距不符，请重新划分网格 / "
                         "Use remeshing to change GDS spacing. Preserve XY coordinates and dimension")


def outlines(obj):
    g = obj["gds"]
    for poly in g["polygons"]:
        for ring in poly:
            yield ((np.asarray(ring,float)*g["dbu_nm"]-g["origin_nm"][:2])/g["spacing_nm"]
                   - obj["start"][:2])


def raster(obj):
    """Scan through cell centres. Half-open crossings count shared vertices once."""
    nx,ny,_ = obj["size"]
    result = np.zeros((nx,ny),np.uint8)
    # Scan across the shorter dimension. An elongated vertical strip then
    # needs O(min(nx,ny)) scanlines even for a multimillion-cell long axis.
    scan = result if ny <= nx else result.T
    width,height = scan.shape
    rings = iter(outlines(obj))
    for poly in obj["gds"]["polygons"]:
        edges = []
        for _ in poly:
            vertices = next(rings)
            xs,ys = vertices.T if ny<=nx else vertices.T[::-1]
            if np.ptp(xs)<1.-1.e-8 or np.ptp(ys)<1.-1.e-8:
                raise ValueError("GDS 孤岛或孔小于一格，请加密 / Refine the grid to resolve islands and holes")
            low = max(0,math.ceil(ys.min()-.5-1.e-10))
            high = min(height,math.ceil(ys.max()-.5-1.e-10))
            edges.append((low,high,xs,ys,np.roll(xs,-1),np.roll(ys,-1)))
        sampled = [False]*len(edges)
        filled = False
        for y in range(min(e[0] for e in edges),max(e[1] for e in edges)):
            points = []
            v = y+.5+1.e-10
            for i,(low,high,xs,ys,x2,y2) in enumerate(edges):
                if not low<=y<high:
                    continue
                crossing = (ys>v)!=(y2>v)
                cross = xs[crossing]+(v-ys[crossing])*(x2[crossing]-xs[crossing])/(y2[crossing]-ys[crossing])
                cut = np.sort(np.ceil(cross-.5-1.e-10).clip(0,width).astype(int))
                if len(cut)%2:
                    raise ValueError("GDS 轮廓未闭合 / Open GDS contour")
                sampled[i] |= bool(np.any(cut[1::2]>cut[::2]))
                points.extend(cut.tolist())
            points.sort()
            for a,b in zip(points[::2],points[1::2]):
                if b>a:
                    scan[a:b,y] = 1
                    filled = True
        if not all(sampled):
            raise ValueError("孔或多边形未被采样 / Grid misses a polygon or hole")
        if not filled:
            raise ValueError("GDS 图形未覆盖单元中心 / Grid misses an entire polygon")
    return result[...,None]
