"""Index-guided x-normal apertures for the 3D scattering solver."""
import math

import numpy as np
from scipy.ndimage import find_objects, label

from photfdtd.interconnect import label as port_label
from . import devices
from ._modes import MODE3D


class Sections:
    """Read rasterized YZ planes with the worker's cell mapping and paint order."""

    def __init__(self, config):
        self.config = config
        self.templates = {}

    def at(self, x):
        c = self.config
        plane = np.full(c["shape"][1:], float(c["background_n"]))
        for i, obj in enumerate(c["objects"]):
            start, size = obj["start"], obj["size"]
            if not start[0] <= x < start[0]+size[0]:
                continue
            view = plane[start[1]:start[1]+size[1], start[2]:start[2]+size[2]]
            if i not in self.templates:
                native = devices.prepare(obj)
                if native is not None:
                    native = np.moveaxis(native, 2, "xyz".index(obj.get("axis","x")))
                self.templates[i] = native
            native = self.templates[i]
            if native is None:
                view.fill(obj["n"])
                continue
            ix = ((2*(x-start[0])+1)*native.shape[0])//(2*size[0])
            iy, iz = [((2*np.arange(n)+1)*m)//(2*n) for n,m in zip(size[1:],native.shape[1:])]
            tags = native[ix][np.ix_(iy,iz)]
            view[tags==1] = obj["n"]
            view[tags==2] = obj.get("n2",1.46)
        return plane


def _cores(plane):
    # Compare against the material at the same height/width on both edges.
    # A silicon slab can touch the lateral edges below an SOI rib.
    lateral = np.maximum(plane[0,:],plane[-1,:])
    vertical = np.maximum(plane[:,0],plane[:,-1])[:,None]
    components, count = label((plane>lateral) & (plane>vertical))
    if count>8:
        raise ValueError("单侧截面超出导芯数限制 / Too many separate cores in the section")
    return find_objects(components)


def suggest(c, placements):
    """Split separable lead apertures at the midpoint of the intervening cladding."""
    p = c["pml"]
    sections, ports = Sections(c), []
    for side,x in placements:
        if not p+3 <= x < c["shape"][0]-p-3:
            continue
        plane = sections.at(x)[p:-p,p:-p]
        boxes = _cores(plane)
        for i,box in enumerate(boxes):
            lo, hi = [0,0], list(plane.shape)
            for j,other in enumerate(boxes):
                if i==j:
                    continue
                gaps = [max(b.start-a.stop,a.start-b.stop) for a,b in zip(box,other)]
                axis = int(np.argmax(gaps))
                a,b = box[axis],other[axis]
                if b.start >= a.stop:
                    hi[axis] = min(hi[axis],(b.start+a.stop)//2)
                elif b.stop <= a.start:
                    lo[axis] = max(lo[axis],(b.stop+a.start)//2)
            # Bound the sparse eigenproblem of a fine mesh. Centre the cropped
            # aperture on the physical core and keep the split between guides.
            if math.prod(b-a for a,b in zip(lo,hi)) > MODE3D["max_cells"]:
                width = math.isqrt(MODE3D["max_cells"])
                for axis,s in enumerate(box):
                    size = min(width,hi[axis]-lo[axis])
                    lo[axis] = max(lo[axis],min(hi[axis]-size,(s.start+s.stop-size)//2))
                    hi[axis] = lo[axis]+size
            ports.append(dict(name=f"port {len(ports)+1}", side=side, x=x,
                              y0=p+lo[0], y1=p+hi[0], z0=p+lo[1], z1=p+hi[1]))
    return ports


def validate(c, spec, report, dt, history, cw):
    p, dx = c["pml"], c["spacing_nm"]*1e-9
    nx,ny,nz = c["shape"]
    ports = spec["ports"]
    names, sides, areas = set(), {"left": [], "right": []}, []
    sections = Sections(c)
    nmax = max([c["background_n"]]+[max(o["n"],o.get("n2",0)) for o in c["objects"]])
    if spec["min_nm"]*1e-9 < 4*dx*nmax:
        raise ValueError("介质波长至少需要四格 / Resolve the material wavelength by at least four cells")
    for port in ports:
        if (not isinstance(port,dict) or set(port)!={"name","side","x","y0","y1","z0","z1"}
                or port["side"] not in sides or any(type(port[k]) is not int for k in ("x","y0","y1","z0","z1"))):
            raise ValueError("三维端口需要 YZ 窗口 / Supply a 3D YZ aperture")
        name = port_label(port["name"]).casefold()
        x,a,b,h,k,side = (port[n] for n in ("x","y0","y1","z0","z1","side"))
        if (name in names or not p+3 <= x < nx-p-3
                or not p <= a < b <= ny-p or not p <= h < k <= nz-p or min(b-a,k-h)<5
                or any(a<t["y1"] and b>t["y0"] and h<t["z1"] and k>t["z0"] for t in sides[side])):
            raise ValueError("端口名称重复、窗口交叠或超界 / Duplicate, overlapping or invalid 3D port")
        names.add(name)
        sides[side].append(port)
        area = (b-a)*(k-h)
        if area > MODE3D["max_cells"]:
            raise ValueError(f"缩小端口截面 / Limit each mode aperture to {MODE3D['max_cells']} cells")
        areas.append(area)
        plane = sections.at(x)[a:b,h:k]
        cores = _cores(plane)
        if len(cores)!=1 or any(s.start<2 or s.stop>n-2 for s,n in zip(cores[0],plane.shape)):
            raise ValueError("截面需要单芯和四侧包层 / Span one index-guided core with cladding on four sides")
        lead = range(0,x+2) if side=="left" else range(x-1,nx)
        if any(not np.array_equal(plane,sections.at(t)[a:b,h:k]) for t in lead):
            raise ValueError("端口直段必须延伸至边界 / Extend the uniform 3D lead to the boundary")
    if not all(sides.values()) or max(a["x"] for a in sides["left"])+1 >= min(a["x"] for a in sides["right"]):
        raise ValueError("左右端口必须分离 / Separate the left and right reference planes")
    flight = (max(t["x"] for t in ports)-min(t["x"] for t in ports)+4)*dx/(299792458.*dt)
    center = c["sources"][0]["wavelength_nm"]
    required = math.ceil(flight+(history if cw else 8*center*1e-9/(299792458.*dt)))
    if c["steps"]<required:
        raise ValueError(f"时窗不足 / Allow at least {required} time steps")
    nf = spec["samples"]
    output = 1+math.ceil(nf*len(ports)**2*200/2**20)
    storage = max(areas)*16384+sum(areas)*nf*64
    return dict(config=c,spec=spec,output_mib=output,temporary_mib=0,
                estimated_mib=report["estimated_mib"]+32+output+math.ceil(storage/2**20))
