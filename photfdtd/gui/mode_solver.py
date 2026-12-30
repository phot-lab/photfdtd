"""Finite-window dielectric modes of a rasterized workbench section.

Continuous propagation and frequency, discrete transverse Yee derivatives.
Only the selected physical cells and their two neighboring slices are read.
"""
import math
import numpy as np

from . import devices, materials, project

_AXES = ("x", "y", "z")
_FIELDS = ("axis", "position", "start", "size", "wavelength_nm", "count", "polarization", "boundary")


def _geometry(raw, nm):
    if not isinstance(raw, dict) or not {"shape","spacing_nm","background_n","objects"} <= raw.keys():
        raise ValueError("缺少材料或几何 / Missing project geometry or materials")
    name = raw.get("name", "Mode section")
    project.check_keys(dict(name=name), {"name": ""}, "项目")
    shape = project.vector(raw["shape"], "shape", 1)
    if math.prod(shape) > 32_000_000 or sum(n > 1 for n in shape) < 2:
        raise ValueError("仅支持二维或三维网格，总网格不得超过3200万 / Use a 2D or 3D grid up to 32M cells")
    dx = project.number(raw["spacing_nm"], "spacing_nm", .01, 1.e6)
    if (not isinstance(raw["objects"], list) or len(raw["objects"]) > 256
            or type(raw.get("yee_average", False)) is not bool):
        raise ValueError("几何格式无效 / Invalid geometry settings")
    c = dict(name=name, shape=shape, spacing_nm=dx, objects=[], pml=0, backend="numpy",
             steps=900, sources=[], detectors=[], yee_average=raw.get("yee_average", False))
    if raw.get("mesh_regions"):
        raise ValueError("独立求模需要均匀设计网格 / Disable local refinement for standalone FDE")
    if type(raw.get("conformal",False)) is not bool:
        raise ValueError("Invalid conformal setting")
    if raw.get("conformal"):
        c["conformal"] = True
    if raw.get("conformal_tensor"):
        if raw.get("conformal_tensor") is not True or not raw.get("conformal"):
            raise ValueError("Invalid tensor setting")
        c["conformal_tensor"] = True
    for i, obj in enumerate([raw, *raw["objects"]]):
        if i:
            project.validate_object(obj, shape, dx)
            item = dict(obj)
            if item["type"] != "gds" and devices.BY_TYPE[item["type"]]["secondary"]:
                item.setdefault("n2", 1.46)
            c["objects"].append(item)
        else:
            item = c
        prefix = "" if i else "background_"
        key = prefix + "material"
        name = obj.get(key, "")
        if not isinstance(name, str):
            raise ValueError("材料名无效 / Invalid material name")
        if name:
            info = materials.lookup(name, nm)
            item[key] = name
            item[prefix+"n"], item[prefix+"k"] = info["n"], info["k"]
        else:
            item[prefix+"n"] = project.number(obj[prefix+"n"], "n", 1, 100)
            if prefix+"k" in obj:
                item[prefix+"k"] = project.number(obj[prefix+"k"], "k", 0, 100)
    return c


def validate(payload):
    if (not isinstance(payload, dict) or set(payload) != {"params","config"}
            or not isinstance(payload["params"], dict) or set(payload["params"]) != set(_FIELDS)):
        raise ValueError("模式参数不完整 / Check mode parameters")
    p = payload["params"]
    nm = project.number(p["wavelength_nm"], "wavelength_nm", 100, 100000)
    config = _geometry(payload["config"], nm)
    shape, dx = config["shape"], config["spacing_nm"]
    if p["axis"] not in _AXES or p["boundary"] not in ("pec", "periodic"):
        raise ValueError("法向或边界无效 / Invalid normal or boundary")
    a = _AXES.index(p["axis"])
    if shape[a] == 1:
        raise ValueError("退化轴不能作为传播方向 / Cannot propagate along a collapsed axis")
    pos = project.number(p["position"], "position", 0, shape[a]-1, True)
    n_modes = project.number(p["count"], "count", 1, 6, True)
    uv = [i for i in range(3) if i != a]
    if p["polarization"] not in ["any", *[_AXES[i] for i in uv]]:
        raise ValueError("主偏振必须在截面内 / Select a transverse electric polarization")
    if any(not isinstance(p[key],list) or len(p[key]) != 2 for key in ("start","size")):
        raise ValueError("请提供两个横向范围 / Give both transverse spans")
    extents = []
    for i, left, n in zip(uv, p["start"], p["size"]):
        project.number(left, "start", 0, shape[i]-1, True)
        project.number(n, "size", 1 if shape[i] == 1 else 5, shape[i]-left, True)
        extents.append([left*dx/1000, (left+n)*dx/1000])
    area = math.prod(p["size"])
    if area > 16384:
        raise ValueError("模式面超过 16384 格，请缩小横向范围 / Reduce the aperture to 16384 cells or fewer")
    order = [1,0] if shape[uv[0]] == 1 else [0,1]
    dims = [p["size"][i] for i in order]
    estimate = 205 + math.ceil(area*((.022 if p["boundary"] == "periodic" else .017)+.0008*n_modes))
    if config.get("conformal"):
        from .conformal import check
        check(config)
        if p["boundary"] != "pec":
            raise ValueError("共形截面请使用 PEC 窗 / Use a PEC mode window with conformal media")
        estimate += 48
    return dict(config=config, params=p, shape=dims, axes=[_AXES[uv[i]] for i in order],
                position_um=(pos+.5)*dx/1000, spacing_nm=dx, dimension=1 if dims[1]==1 else 2,
                extent_um=extents[order[0]]+extents[order[1]], estimated_mib=estimate)


def _section(info, *, solving=False):
    c, p = info["config"], info["params"]
    a = _AXES.index(p["axis"])
    start, span = p["start"].copy(), p["size"].copy()
    x = p["position"]
    low, high = max(0,x-1), min(c["shape"][a], x+2)
    start.insert(a, low)
    span.insert(a, high-low)
    if c.get("conformal"):
        from .conformal import section
        uv = [_AXES.index(axis) for axis in info["axes"]]
        roi = tuple(slice(i,i+w) for i,w in zip(start,span))
        if c.get("conformal_tensor"):
            from .conformal import check_port
            check_port(c,a,x,roi[1-a].start,roi[1-a].stop)
        stack = section(c,roi).transpose(*uv,a,3)
        plane = stack[:,:,x-low,:]
        info["uniform"] = bool(high-low == 3 and np.allclose(
            stack, plane[:,:,None,:], rtol=1.e-10, atol=0))
        index = np.sqrt(plane[...,a])
        info["index"] = index.T.tolist()
        info["index_component"] = "E"+p["axis"]
        info["cells_per_wavelength"] = p["wavelength_nm"]/(math.sqrt(plane.max())*c["spacing_nm"])
        if solving:
            info["_coefficients"] = tuple(plane[...,i] for i in (*uv,a))
        return index
    n = np.full(span, float(c["background_n"]))
    k = np.full(span, float(c.get("background_k", 0.)))
    for obj in c["objects"]:
        src, dst = [], []
        for j, w, base, length in zip(obj["start"], obj["size"], start, span):
            lo, hi = max(j, base), min(j+w, base+length)
            if lo >= hi:
                break
            src.append((lo-j, hi-j))
            dst.append(slice(lo-base, hi-base))
        if len(src) != 3:
            continue
        if obj["type"] == "hc_arf":
            raise ValueError("空芯反谐振模需要开放边界 / Hollow-core leaky modes require open boundaries")
        native = devices.prepare(obj)
        view = tuple(dst)
        if native is None:
            n[view], k[view] = obj["n"], obj.get("k",0.)
            continue
        # Same center mapping as devices.mask_for, restricted to a narrow slab.
        tags = np.moveaxis(native, 2, _AXES.index(obj.get("axis","x")))
        idx = [(2*np.arange(lo,hi)+1)*m//(2*w)
               for (lo,hi), m, w in zip(src, tags.shape, obj["size"])]
        mask = tags[np.ix_(*idx)]
        n[view][mask==1], k[view][mask==1] = obj["n"], obj.get("k",0.)
        n[view][mask==2], k[view][mask==2] = obj.get("n2",1.46), 0.
        del native, tags, mask
    uv = [_AXES.index(axis) for axis in info["axes"]]
    n, k = n.transpose(*uv,a), k.transpose(*uv,a)
    index = n[..., x-low]
    if np.any(k[..., x-low] != 0.):
        raise ValueError("截面存在损耗，当前仅支持实折射率 / Selected section is lossy; real indices required")
    info["uniform"] = bool(high-low == 3 and np.all(index[...,None]==n) and not np.any(k))
    info["index"] = index.T.tolist()
    info["cells_per_wavelength"] = p["wavelength_nm"]/(float(index.max())*c["spacing_nm"])
    return index


def preview(payload):
    info = validate(payload)
    _section(info)
    return info

def _avg(array, axis, side, periodic):
    """Move to material edges (−1) or average edges to cell centers (+1)."""
    if array.shape[axis] == 1:
        return array
    shifted = np.roll(array, -side, axis)
    if not periodic:
        if side == 1:
            shifted.swapaxes(0, axis)[-1] = 0.  # outside PEC tangential E
        else:
            shifted.swapaxes(0, axis)[0] = array.swapaxes(0, axis)[0]
    return (array+shifted)*.5


def _diff(n, periodic):
    from scipy import sparse
    from ._vector_port import _forward
    if n == 1:
        return sparse.csr_matrix((1,1))
    op = _forward(n, not periodic)
    if periodic:
        op = op+sparse.csr_matrix(([1.], ([n-1],[0])),shape=(n,n))
    return op


def _roots(op, active, dim, eu, kmax, count):
    """Remove PEC constraints before factorization, keeping the full field basis."""
    from scipy import linalg
    from scipy.sparse import eye
    from scipy.sparse.linalg import LinearOperator, eigs, splu
    if dim == 1:
        # The two uncoupled TE/TM blocks are real symmetric under ε weighting.
        length = len(eu)
        for block in range(2):
            ids = np.flatnonzero(active[block*length:(block+1)*length])
            scale = np.sqrt(eu[ids]) if block == 0 else np.ones(len(ids))
            ids += block*length
            matrix = op[ids,:][:,ids].toarray()
            matrix *= scale[:,None]/scale[None,:]
            vals, vecs = linalg.eigh(matrix, subset_by_index=(max(0,len(ids)-count),len(ids)-1))
            for value, vec in zip(vals[::-1], vecs.T[::-1]):
                full = np.zeros(len(active))
                full[ids] = vec/scale
                yield value, full
        return

    ids = np.flatnonzero(active)
    matrix = op[ids,:][:,ids].tocsc()
    n = len(ids)
    shift = (1.0001*kmax)**2
    lu = splu(matrix-shift*eye(n,format="csc"), permc_spec="MMD_AT_PLUS_A")
    inverse = LinearOperator((n,n), matvec=lu.solve, dtype=float)
    seed = np.random.default_rng(217).standard_normal(n)
    vals, vecs = eigs(matrix, k=min(n-2, max(8, 2*count+4)),
                      sigma=shift, OPinv=inverse, v0=seed)
    del lu, inverse
    # Resolve exact polarization degeneracy before a dominant-axis filter.
    for i in np.argsort(-vals.real):
        val = vals[i]
        if abs(val.imag) > abs(val.real)*1e-9:
            continue
        group = np.flatnonzero(abs(vals-val) <= abs(val)*1e-10)
        if i != group[0]:
            continue
        basis = np.zeros((len(active),len(group)))
        if len(group) > 1:
            fields = vecs[:,group]
            q = linalg.orth(np.column_stack((fields.real, fields.imag)), rcond=1e-9)
            u = q[ids < len(eu)]
            rotation = np.linalg.eigh(u.T@u)[1]
            basis = np.zeros((len(active),q.shape[1]))
            basis[ids] = q @ rotation
        else:
            v = vecs[:,i]
            basis[ids,0] = (v/v[np.argmax(abs(v))]).real
        for v in basis.T:
            yield val.real, v


def _modes(index, info):
    from scipy import sparse
    from ._vector_port import _light_line, transverse_operator
    p = info["params"]
    a, (u, v) = p["axis"], info["axes"]
    handedness = 1 if _AXES[(_AXES.index(u)+1)%3] == v else -1
    periodic = p["boundary"] == "periodic"
    k = 2*np.pi*info["spacing_nm"]/p["wavelength_nm"]
    m,n = index.shape
    def center(x, axis):
        return _avg(x, axis, 1, periodic)

    # Same finite-window Yee dielectric sampling for all directions.
    eps = index**2
    coefficients = info.pop("_coefficients",None)
    if coefficients is None:
        eu = _avg(eps,1,-1,periodic)
        ev = _avg(eps,0,-1,periodic)
        ea = _avg(eu,0,-1,periodic)
    else:
        eu,ev,ea = coefficients
    eu,ev,ea = eu.ravel(),ev.ravel(),ea.ravel()
    au = sparse.kron(_diff(m,periodic),sparse.eye(n),format="csr")
    av = sparse.kron(sparse.eye(m),_diff(n,periodic),format="csr")
    op,du,dv = transverse_operator(au,av,eu,ev,ea,k)
    edges = np.zeros((m,n),bool)
    edges[[0,-1],:] = True
    if n > 1:
        edges[:,[0,-1]] = True
    edge = index[edges].max()
    limit = index.max()
    if coefficients is not None:
        edge = math.sqrt(max(q[edges].max() for q in coefficients))
        limit = math.sqrt(max(q.max() for q in coefficients))
    cutoff = edge
    if not periodic and n > 1 and edge >= limit:
        cutoff = math.sqrt(_light_line(eu.reshape(m,n), ev.reshape(m,n), ea.reshape(m,n), k))/k
    info.update(edge_index=float(edge), cutoff_index=float(cutoff), peak_index=float(limit))
    if cutoff >= limit:
        return
    active = np.ones((2,m,n),bool)
    if not periodic:
        if n > 1:
            active[0,:,0] = False
        active[1,0,:] = False
    active = active.ravel()
    for val, field in _roots(op,active,info["dimension"],eu,k*limit,p["count"]):
        if not (k*cutoff)**2 < val < (k*limit)**2:
            continue
        b = math.sqrt(val)
        x,y = np.split(field,2)
        # exp(iωt−iβa). The longitudinal E and H are in quadrature.
        longitudinal = (du @ x + dv @ y)/b
        h1 = (av @ longitudinal - b*y)/k
        h2 = (b*x - au @ longitudinal)/k
        hz = (au @ y - av @ x)/k
        residual = np.concatenate((-av.T @ hz+b*h2-k*eu*x, -b*h1+au.T @ hz-k*ev*y,
                                   -au.T @ h2+av.T @ h1-k*ea*longitudinal))
        residual[:len(active)][~active] = 0.
        error = np.linalg.norm(residual)/(k*np.linalg.norm(field))
        if not error < 1.e-7:
            continue
        x,y,z,h1,h2,hz = [f.reshape(m,n) for f in (x,y,-longitudinal,h1,h2,hz)]
        ex,ey,ez = center(x,1), center(y,0), center(center(z,0),1)
        hu,hv,ha = center(h1,0)*handedness, center(h2,1)*handedness, hz*handedness
        energy = ex**2 + ey**2 + ez**2
        transverse = np.array([np.sum(ex**2),np.sum(ey**2)])
        if not transverse.sum() > 0 or not handedness*np.sum(ex*hv-ey*hu) > 0:
            continue
        primary = int(np.argmax(transverse))
        pol = (u,v)[primary]
        if p["polarization"] not in ("any",pol):
            continue
        co = (ex,ey)[primary]
        scale = math.copysign(math.sqrt(energy.max()),co.flat[np.argmax(abs(co))])
        data = {name: (f.T/scale).tolist() for name,f in zip(
            ("E"+u,"E"+v,"E"+a,"H"+u,"H"+v,"H"+a),(ex,ey,ez,hu,hv,ha))}
        yield dict(data,neff=float(b/k), residual=float(error),polarization=pol,
                   polarization_fraction=float(transverse[primary]/transverse.sum()),
                   edge_fraction=float(energy[edges].sum()/energy.sum()),
                   magnitude=(np.sqrt(energy).T/abs(scale)).tolist())


def solve(payload):
    """Return physically guided candidates, ranked by decreasing phase index."""
    info = validate(payload)
    index = _section(info, solving=True)
    if info["cells_per_wavelength"] < 4:
        raise ValueError("网格过粗，介质波长需至少 4 格 / Resolve the material wavelength by at least 4 cells")
    p = info["params"]
    modes = sorted(_modes(index,info), key=lambda item: -item["neff"])[:p["count"]]
    if not modes:
        raise ValueError("未检出指定偏振的束缚模，请覆盖芯层及各侧包层 / "
                         "No guided mode matched. Include the core and cladding on all sides")
    axis = p["axis"]
    return dict(info, modes=modes, propagation="+"+axis, phasor="exp(iωt−iβ"+axis+")",
                units=dict(extent_um="µm", spacing_nm="nm", index="1", neff="1",
                           fields="E, Z0 H normalized by peak |E|", fractions="1"),
                components={t+j: "imag" if j==axis else "real" for t in "EH" for j in _AXES})


