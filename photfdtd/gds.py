"""Bounded GDSII ↔ photfdtd projects. All external lengths are in nm.

The imported project contains flattened, clipped mask contours in integer
database units. A project can therefore be solved without KLayout or the
original file. GDS does not specify a material stack or mask polarity.
"""
import json
import math
import re
from pathlib import Path

from .gui import _gds_mesh as mesh
from .gui._gds_design import layout_source, region as _design_region


MAX_BYTES = 8 * 1024**2
MAX_LAYERS = 128


def _db():
    try:
        import klayout.db as db
    except ImportError as exc:
        raise ValueError("请安装 photfdtd[gds] / Install photfdtd[gds]") from exc
    return db


def _bounds(box, unit=1):
    return [v*unit for v in (box.left, box.bottom, box.right, box.top)]


def _contours(poly):
    def points(it):
        return [[p.x, p.y] for p in it]
    return [points(poly.each_point_hull())] + [
        points(poly.each_point_hole(i)) for i in range(poly.holes())]


def _limit_instances(cell, cache, depth=0):
    if depth > 64:
        raise ValueError("层级深度超限 / GDS hierarchy exceeds 64 levels")
    if cell.name not in cache:
        count = 1
        for inst in cell.each_inst():
            count += max(1, inst.size()) * _limit_instances(inst.cell, cache, depth+1)
            if count > 50000:
                raise ValueError("阵列展开超限 / More than 50,000 expanded instances")
        cache[cell.name] = count
    return cache[cell.name]


def _read(path, cell):
    db = _db()
    if isinstance(path, bytes):
        raw = path
    else:
        with Path(path).open("rb") as stream:
            raw = stream.read(MAX_BYTES+1)
    if len(raw) > MAX_BYTES or raw[:4] != bytes([0, 6, 0, 2]):
        raise ValueError("仅支持 8 MiB 内的 GDSII / Expected a GDSII file up to 8 MiB")
    layout = db.Layout()
    layout.read_bytes(raw)
    unit = mesh.number(layout.dbu*1000, .000001, 1.e6, "DBU")
    tops = {c.name:c for c in layout.top_cells()}
    if not 1 <= len(tops) <= 1024 or layout.layers() > MAX_LAYERS:
        raise ValueError("顶层或图层数超限 / Expected 1–1024 top cells and ≤128 layers")
    if cell is None or cell == "":
        cell = next(iter(tops)) if len(tops) == 1 else None
    info = dict(cells=sorted(tops), cell=cell, dbu_nm=unit, bbox_nm=None, layers=[])
    if cell is None:
        return info, {}
    if not isinstance(cell,str) or cell not in tops:
        raise ValueError("所选顶层不存在 / Select an existing top cell")
    top = tops[cell]
    _limit_instances(top,{})
    regions = {}
    points = shapes = 0
    budget = 6000
    for idx in layout.layer_indexes():
        key = layout.get_info(idx)
        iterator = top.begin_shapes_rec(idx)
        region = db.Region()
        count = texts = 0
        preview = []
        complete = True
        while not iterator.at_end():
            shape = iterator.shape()
            shapes += 1
            if shapes > 50000:
                raise ValueError("展开图形超过 5 万 / More than 50,000 expanded shapes")
            if shape.is_text():
                texts += 1
            elif shape.is_box() or shape.is_polygon() or shape.is_path():
                poly = shape.polygon.transformed(iterator.trans())
                points += poly.num_points()
                if points > 250000:
                    raise ValueError("展开顶点超过 25 万 / More than 250,000 expanded vertices")
                if poly.area() <= 0:
                    raise ValueError(f"{key.layer}/{key.datatype} 零面积路径 / Zero-area GDS shape")
                if poly.num_points() <= budget:
                    preview.extend([[[x*unit,y*unit] for x,y in ring] for ring in _contours(poly)])
                    budget -= poly.num_points()
                else:
                    complete = False
                region.insert(poly)
                count += 1
            else:
                raise ValueError("不支持该图元 / Unsupported GDS element")
            iterator.next()
        if count or texts:
            regions[(key.layer, key.datatype)] = region
            info["layers"].append(dict(layer=key.layer,datatype=key.datatype,
                bbox_nm=_bounds(region.bbox(),unit) if count else None,
                count=count, texts=texts, preview=preview,preview_complete=complete))
    info["layers"].sort(key=lambda r:(r["layer"],r["datatype"]))
    info["bbox_nm"] = _bounds(top.bbox(),unit) if info["layers"] else None
    return info, regions


def inspect_gds(path, cell=None):
    """List top cells, DBU and flattened mask inventory from a path or bytes."""
    return _read(path,cell)[0]


def _selected(mapping, regions):
    if not isinstance(mapping,list) or not all(isinstance(r,dict) for r in mapping):
        raise ValueError("请提供工艺映射 / Provide a layer mapping")
    seen = set()
    selected = []
    for row in mapping:
        key = mesh.layer_key(row)
        if key not in regions or key in seen or type(row.get("skip",False)) is not bool:
            raise ValueError(f"{key} 图层未知或重复 / Unknown or duplicate layer or invalid skip")
        seen.add(key)
        if not row.get("skip"):
            if regions[key].is_empty():
                raise ValueError(f"{key} 仅含文本，请跳过 / Text-only layer must be skipped")
            if row.get("polarity","positive") not in ("negative","positive"):
                raise ValueError("掩模极性无效 / Invalid mask polarity")
            selected.append((key,row))
    if not selected or seen != set(regions):
        raise ValueError("每层均须映射或明确跳过，至少保留一层 / Map or skip every layer and keep at least one")
    return selected


def _quantize(nm, unit):
    return mesh.number(round(nm/unit), -2**31, 2**31-1, "GDS coordinate", integer=True)


def import_gds(path, *, mapping, cell=None, dimension=3, spacing_nm=20, padding_nm=200,
               background_n=1., wavelength_nm=1550, clip_nm=None):
    """Map a selected GDS top cell to an editable, source-free XY project.

    Each mapping row needs layer/datatype and either skip=True or n/material.
    3D rows also require z_nm and thickness_nm. Negative masks are complemented
    within the layout crop, excluding simulation padding. Later rows take
    precedence in overlap regions. Returns {config, report}.
    """
    from .gui import project, materials
    db = _db()
    dx = mesh.number(spacing_nm,.01,1.e6,"spacing_nm")
    pad = mesh.number(padding_nm,0,1.e9,"padding_nm")
    mesh.number(dimension,2,3,"dimension",integer=True)
    mesh.number(wavelength_nm,.01,1.e9,"wavelength_nm")
    info, regions = _read(path,cell)
    if info["cell"] is None:
        raise ValueError("请选择顶层 / Select a top cell")
    unit = info["dbu_nm"]
    rows = _selected(mapping, regions)
    bounds = db.Box()
    for key,row in rows:
        bounds += regions[key].bbox()
    if clip_nm is not None:
        if not isinstance(clip_nm,(list,tuple)) or len(clip_nm)!=4:
            raise ValueError("裁切范围应为四个边界 / Expected four clipping bounds")
        q = [_quantize(mesh.number(v,-1.e15,1.e15,"clip_nm"), unit) for v in clip_nm]
        if (q[0]>=q[2] or q[1]>=q[3] or
                any(abs(v-i*unit)>unit*1.e-5 for v,i in zip(clip_nm,q))):
            raise ValueError("裁切框需对齐 GDS 数据库单位 / Align crop boundaries to GDS DBU")
        bounds = db.Box(*q)
    clip = db.Region(bounds)
    z = {}
    for key,row in rows:
        z[key] = ((mesh.number(row.get("z_nm"),-1.e12,1.e12,"z_nm"),
                   mesh.number(row.get("thickness_nm"),1.e-9,1.e12,"thickness_nm"))
                  if dimension==3 else (0,0))
    z0 = min(a for a,b in z.values())
    origin = [bounds.left*unit-pad,bounds.bottom*unit-pad,z0-pad if dimension==3 else 0]
    lengths = [bounds.width()*unit,bounds.height()*unit,max(a+b for a,b in z.values())-z0]
    shape = [max(2,math.ceil((n+2*pad)/dx-1.e-10)) for n in lengths]
    if dimension==2:
        shape[2] = 1
    if math.prod(shape)>32000000:
        raise ValueError(f"{shape} 超过总格数 3200 万，请裁切 / Crop to ≤32M total cells")
    pml = min(6,math.floor(pad/dx))
    config = dict(name="GDS · "+info["cell"][:60],schema_version=2,shape=shape,
        spacing_nm=dx,pml=pml if pml>=2 else 0,steps=900,backend="numpy",
        objects=[],sources=[],detectors=[],background_n=background_n)
    report = dict(origin_nm=origin,shape_nm=[dx*n if n>1 else 0 for n in shape],
                  warnings=[],layers=[])
    def warn(zh,en):
        report["warnings"].append(dict(zh=zh,en=en))
    if any(r["texts"] for r in info["layers"]):
        warn("文本标签不参与材料建模","Text labels do not create material")
    applied = []
    for (layer,datatype),row in rows:
        key = layer,datatype
        pol = row.get("polarity","positive")
        region = ((clip-regions[key]) if pol=="negative" else (clip & regions[key])).merged()
        if region.is_empty():
            raise ValueError(f"{key} 空材料区，请调整裁切或跳过 / Empty layer after clipping or inversion")
        z_nm, h = z[key]
        polygons = []
        vertices = 0
        for poly in region.each():
            vertices += poly.num_points()
            if vertices > 20000:
                raise ValueError("单层顶点超过 2 万，请裁切 / Crop layers to ≤20,000 vertices")
            polygons.append(_contours(poly))
        g = dict(layer=layer,datatype=datatype,polarity=pol,cell=info["cell"],dbu_nm=unit,
                 origin_nm=origin,spacing_nm=dx,z_nm=z_nm,thickness_nm=h,dimension=dimension,
                 clip=_bounds(bounds),polygons=polygons,wavelength_nm=wavelength_nm)
        mat = row.get("material","")
        if not isinstance(mat,str):
            raise ValueError("材料名称无效 / Invalid material name")
        n,k = row.get("n"), row.get("k",0.)
        if mat:
            values = materials.lookup(mat,wavelength_nm)
            n,k = values["n"],values["k"]
        obj = dict(name=row.get("name") or f"GDS {layer}/{datatype}",axis="z",type="gds",
                   gds=g,n=n,k=k,material=mat)
        mesh.remesh(obj,dx)
        project.validate_object(obj,shape,dx)
        lo = obj["start"][2]
        hi = lo+obj["size"][2]
        if any(lo<b and hi>a and not (region & old).is_empty() for a,b,old in applied):
            warn(f"{key} 与前层重叠，后层优先",f"{key} overlaps an earlier material and takes precedence")
        applied.append((lo,hi,region))
        cells = int(mesh.raster(obj).sum())
        if cells>250000:
            raise ValueError("单层占用超过 25 万列，请裁切 / Crop to ≤250,000 occupied XY cells per layer")
        area = region.area()*unit**2
        if abs(cells*dx**2-area)>.01*area:
            warn(f"{key} 栅格面积偏差超过 1%，请检查窄缝",f"{key} grid area differs by >1%. Check narrow gaps")
        actual_z = origin[2]+lo*dx
        actual_h = (hi-lo)*dx if dimension==3 else 0
        report["layers"].append(dict(layer=layer,datatype=datatype,cells=cells*(hi-lo),
            z_nm=z_nm,thickness_nm=h,actual_z_nm=actual_z,actual_thickness_nm=actual_h,
            area_nm2=area,grid_area_nm2=cells*dx**2))
        config["objects"].append(obj)
    if len(json.dumps(config,ensure_ascii=False,separators=(",",":")).encode())>216*1024:
        raise ValueError("轮廓工程超过 216 KiB，请裁切 / Crop polygons to a 216 KiB project")
    return dict(config=project.validate(config,_allow_layout=True)["config"],report=report)


def _mask_region(db, obj, precision):
    g = obj["gds"]
    region = db.Region()
    for poly in g["polygons"]:
        hull = db.Polygon([db.Point(x,y) for x,y in poly[0]])
        for hole in poly[1:]:
            hull.insert_hole([db.Point(x,y) for x,y in hole])
        region.insert(hull)
    if g["polarity"]=="negative":
        region = db.Region(db.Box(*g["clip"])) - region
    out = db.Region()
    for poly in region.each():
        converted = []
        for ring in _contours(poly):
            coords = [tuple(_quantize(v*g["dbu_nm"],precision) for v in p) for p in ring]
            if len(set(coords))<len(set(tuple(x) for x in ring)):
                raise ValueError("导出精度会合并顶点 / Finer export precision needed to preserve vertices")
            converted.append([db.Point(x,y) for x,y in coords])
        polygon = db.Polygon(converted[0])
        for hole in converted[1:]:
            polygon.insert_hole(hole)
        if polygon.area()<=0 or polygon.holes()!=poly.holes():
            raise ValueError("多边形精度不足 / Finer precision required to preserve polygons")
        out.insert(polygon)
    if out.is_empty():
        raise ValueError("反向掩模为空 / Cannot encode an empty inverse mask")
    return out


def _grid_region(db, obj, mask, tag, origin, dx, precision, z):
    import numpy as np
    x0,y0,z0 = obj["start"]
    nx,ny,nz = obj["size"]
    def x(i):
        return _quantize(origin[0]+(i+x0)*dx, precision)
    def y(j):
        return _quantize(origin[1]+(j+y0)*dx, precision)
    region = db.Region()
    if z is not None and not z0 <= z < z0+nz:
        return region
    if precision>dx:
        raise ValueError("导出精度不能粗于网格 / Use precision at least as fine as the mesh")
    if mask is None:
        return db.Region(db.Box(x(0),y(0),x(nx),y(ny)))
    pixels = (mask==tag).any(axis=2) if z is None else mask[:,:,z-z0]==tag
    for i,column in enumerate(pixels):
        edges = np.flatnonzero(np.diff(column,prepend=False,append=False))
        for a,b in zip(edges[::2], edges[1::2]):
            region.insert(db.Box(x(i),y(int(a)),x(i+1),y(int(b))))
        if region.size()>100000:
            raise ValueError("网格图元超过 10 万 / More than 100,000 grid runs")
    return region.merged()


def _write_layer(db, shapes, region, design):
    for poly in region.merged().each():
        if design and poly.holes()==1 and poly.num_points()<3900:
            # GDS holes need a zero-width bridge. Default resolution cuts
            # an arbitrary outer edge and rounds the intersection to DBU,
            # moving a racetrack by several nm² after a simple transpose.
            # Prefer a bridge between existing vertices, and verify it
            # geometrically before using it for a possibly nonconvex ring.
            rings = []
            for points in (list(poly.each_point_hull()),list(poly.each_point_hole(0))):
                i = min(range(len(points)),key=lambda k: (points[k].x, points[k].y))
                rings.extend(points[i:]+points[:i+1])
            loop = db.SimplePolygon(rings,True)
            if (db.Region(db.Polygon(loop)) ^ db.Region(poly)).is_empty():
                shapes.insert(loop)
                continue
        shapes.insert(poly)


def export_gds(config, path=None, *, mapping, cell="TOP", precision_nm=1,
               mode="layout", z_index=0):
    """Return flattened GDSII bytes. Optionally create a new file at path.

    A row maps one object index and material tag (1 or 2) to a layer/datatype,
    or explicitly skips that tag. Layout preserves imported masks, uses the
    native design curves if available and projects voxel-only objects along Z.
    Check layout_source(obj) for provenance. Slice always uses meshed material.
    """
    from .gui import devices, project
    db = _db()
    if not isinstance(cell,str) or not re.fullmatch(r"[A-Za-z0-9_$?]{1,32}",cell):
        raise ValueError("GDS 单元名称无效 / Expected 1–32 ASCII letters, digits, _, $ or ?")
    mesh.number(precision_nm,.001,1000,"precision_nm")
    if mode not in ("layout","slice") or not isinstance(mapping,list):
        raise ValueError("请提供导出模式和映射 / Expected layout or slice and a mapping array")
    if not isinstance(config,dict) or not isinstance(config.get("objects"),list):
        raise ValueError("请提供工程 / Provide a layout project")
    shape = project.vector(config.get("shape"),"shape",1)
    dx = mesh.number(config.get("spacing_nm"),.01,1.e6,"spacing_nm")
    if (min(shape[:2])<2 or math.prod(shape)>32000000
            or not 1<=len(config["objects"])<=256):
        raise ValueError("仅支持 XY 或三维网格及 1–256 个器件 / Expected XY or 3D grid and 1–256 objects")
    z = None if mode=="layout" else mesh.number(z_index,0,shape[2]-1,"z_index",integer=True)
    tags = {}
    origins = set()
    for i,obj in enumerate(config["objects"]):
        project.validate_object(obj,shape,dx)
        if obj["type"]=="gds":
            origins.add(tuple(obj["gds"]["origin_nm"][:2]))
        tags[i] = (1,2) if devices.BY_TYPE.get(obj["type"],{}).get("secondary") else (1,)
    if len(origins)>1:
        raise ValueError("工程内版图坐标系不一致 / Inconsistent layout origins")
    origin = next(iter(origins),(0.,0.))
    target = {}
    for row in mapping:
        if not isinstance(row, dict) or type(row.get("skip",False)) is not bool:
            raise ValueError("图层映射无效 / Invalid layer mapping")
        i = mesh.number(row.get("index"),0,len(tags)-1,"index",integer=True)
        tag = mesh.number(row.get("tag",1),1,2,"tag",integer=True)
        if tag not in tags[i] or (i,tag) in target:
            raise ValueError("重复或无效材料编号 / Duplicate or invalid material tag")
        if row.get("skip"):
            target[i,tag] = None
            continue
        original = config["objects"][i].get("gds",{}).get("polarity","positive")
        if "polarity" in row and row["polarity"] != (original if mode=="layout" else "positive"):
            raise ValueError("导出极性不符 / Layout keeps the original mask. A slice is always positive")
        target[i,tag] = mesh.layer_key(row)
    if len(target)!=sum(map(len,tags.values())):
        raise ValueError("每个材料都需映射或明确跳过 / Map or skip every object material")
    regions = {}
    designed = set()
    covered = db.Region()
    for i in reversed(tags):
        obj = config["objects"][i]
        source = layout_source(obj) if z is None else "grid"
        if z is None and all(target[i,t] is None for t in tags[i]):
            continue
        mask = devices.mask_for(obj) if source=="grid" else None
        for tag in tags[i]:
            key = target[i,tag]
            if source=="mask":
                region = _mask_region(db,obj,precision_nm)
            elif source=="design":
                region = _design_region(db,obj,tag,origin,dx,precision_nm)
            else:
                region = _grid_region(db,obj,mask,tag,origin,dx,precision_nm,z)
            if z is not None:
                visible = region - covered
                covered += region
                region = visible
            if key is not None and not region.is_empty():
                if source=="design":
                    designed.add(key)
                regions.setdefault(key, db.Region())
                regions[key] += region
    if not 1<=len(regions)<=MAX_LAYERS:
        raise ValueError("截面为空或超出图层数限制 / Empty selection or more than 128 output layers")
    layout = db.Layout()
    layout.dbu = precision_nm/1000
    top = layout.create_cell(cell)
    for key,region in regions.items():
        _write_layer(db,top.shapes(layout.layer(*key)),region,key in designed)
    options = db.SaveLayoutOptions()
    options.format = "GDS2"
    # Stay within the signed 16-bit GDS XY record limit, even for PhC holes.
    options.gds2_max_vertex_count = 4000
    options.gds2_multi_xy_records = False
    payload = layout.write_bytes(options)
    if len(payload)>MAX_BYTES:
        raise ValueError("导出文件超过 8 MiB / GDS output exceeds 8 MiB")
    if path is not None:
        with Path(path).open("xb") as target_file:
            target_file.write(payload)
    return payload
