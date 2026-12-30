"""Isolated simulation, with no global backend changes in the HTTP process."""
import sys
from pathlib import Path
from time import monotonic

import numpy as np

from .project import FIELD_COMPONENTS, channels, dumps, load, save, validate
from . import _spool, devices, materials, symmetry
from ._modes import mode_axes, slab_mode


def _region(item):
    return tuple(slice(p, p+s) for p, s in zip(item["position"], item.get("size", [1, 1, 1])))


def _average_interfaces(grid):
    """Average the permittivity of cells sharing an electric Yee edge.

    For an in-plane 2D electric field two cells touch an edge. In 3D,
    successive pairwise averages give the four-cell mean. Constant
    extension at the low outer faces avoids wrapping to the opposite face.
    The 2D out-of-plane (scalar) electric formulation is unchanged.
    """
    active = [i for i, size in enumerate(grid.shape) if size > 1]
    inverse = grid.inverse_permittivity
    for component in active:
        for across in active:
            if across != component:
                values = inverse[..., component].swapaxes(0, across)
                # Process from high to low to preserve the previous neighbour.
                # Bound each temporary to ~1M cells even on a large 3D grid.
                block = max(1, (1 << 20) // (values.shape[1] * values.shape[2]))
                for stop in range(values.shape[0], 1, -block):
                    start = max(1, stop - block)
                    lower = values[start - 1:stop - 1]
                    upper = values[start:stop]
                    upper[...] = 2. / (1. / lower + 1. / upper)


def setup(c, *, full_reference=False):
    """Public setup validates custom mirror configurations before allocation."""
    if "symmetry" in c or c.get("conformal") or c.get("mesh_regions") or c.get("phase_fit"):
        c = validate(c)["config"]
    return _setup(c, full_reference=full_reference)


def _setup(c, *, full_reference=False, install_sources=True):
    from photfdtd import fdtd
    c,_ = materials.phase_materials(c)
    if c.get("mesh_regions") and "_mesh_edges_nm" not in c:
        from .mesh import map_config
        c,_ = map_config(c)

    # Legacy component constructors rasterize through the current backend.
    # Precompute bounded, reusable CPU templates before selecting a device.
    fdtd.set_backend("numpy")
    conformal = c.get("conformal", False)
    raster_objects = () if conformal else c["objects"]
    templates = [devices.prepare(obj) for obj in raster_objects]
    fdtd.set_backend(c["backend"])
    shape = tuple(c["shape"])
    mirror = symmetry.domain(c, full_reference) if c.get("symmetry") else None
    grid = materials.create_grid(fdtd, dict(c,shape=mirror.shape) if mirror else c)
    if "_mesh_edges_nm" in c:
        grid._gui_mesh_config = c
    if mirror:
        grid._gui_mirror = mirror
        grid._gui_shape = shape
        grid._gui_signs = c["symmetry"]
    pml = c["pml"]
    for axis, length in enumerate(shape):
        if axis in (1, 2) and length > 1 and (c.get("optical") in ("tff", "grating")
                          or c.get("analysis", c.get("capture", {})).get("kind") == "rt"):
            periodic = [slice(None)] * 3
            periodic[axis] = 0
            grid[tuple(periodic)] = fdtd.PeriodicBoundary()
            continue
        if not pml or length == 1:
            continue
        for side in (slice(None, pml), slice(-pml, None)):
            if mirror and axis in mirror.signs and side.start is not None:
                continue
            region = [slice(None)] * 3
            region[axis] = side
            grid[tuple(region)] = fdtd.PML()
    for rank, obj in enumerate(raster_objects, 1):
        mask = devices.mask_for(obj, native=templates[rank-1])
        if mirror:
            obj, mask = symmetry.clip(obj, mask, grid.shape)
            if obj is None:
                continue
        materials.register_object(fdtd, grid, c, obj, rank, mask)
    if mirror and full_reference:
        for axis in mirror.pec:
            media = grid.inverse_permittivity.swapaxes(0,axis)
            media[-1] = media[-2]
    grid._gui_conformal = conformal
    grid._gui_average = conformal or c.get("yee_average", False)
    if c.get("conformal_tensor"):
        from .conformal import cell_tensors, section
        from ..fdtd._interface import load_coupled
        top = max([c["background_n"]] + [max(o["n"],o.get("n2",1)) for o in c["objects"]])
        eps = section(c, tuple(slice(0,n) for n in shape))
        grid._gui_tensor_info = load_coupled(grid, eps, cell_tensors(c), pml=pml, minimum=1./top**2)
    elif conformal:
        from .conformal import blocks
        from ..fdtd._materials import load_diagonal
        load_diagonal(grid, blocks(c))
    elif grid._gui_average:
        _average_interfaces(grid)
    if not install_sources:
        return grid
    for src in c["sources"]:
        kind = src["type"]
        point = tuple(src["position"])
        if kind == "soft":
            from photfdtd.fdtd.sources import SoftArbitraryPointSource
            voltage = np.asarray(src["samples"], dtype=float) * src["amplitude"]
            grid[point] = SoftArbitraryPointSource(waveform_array=voltage)
            continue
        period = src["wavelength_nm"] * 1e-9 / fdtd.c
        width = min(2 * period, c["steps"] * grid.time_step / 5)
        options = dict(
            period=period, amplitude=src["amplitude"], polarization=src["polarization"],
            pulse_type="gaussian" if src["waveform"] == "gaussian" else "none",
            phase_shift=np.deg2rad(src.get("phase_deg", 0)),
            # GUI widths historically specify the amplitude envelope. The
            # low-level source accepts the corresponding power FWHM in s.
            pulse_length=width / np.sqrt(2.), offset=2 * width, real_EH_unit=False,
        )
        if kind == "point":
            emitter = fdtd.PointSource(**options)
            grid[point] = emitter
            if "_physical" in c or "_mesh_edges_nm" in c:
                emitter.period = period/grid.time_step
        elif kind == "plane" and src.get("profile") == "mode":
            from ._modes import vector_axes
            from ._vector_port import add_port
            _, _, axis = vector_axes(shape, src, pml)
            add_port(grid, _region(src), axis, "xyz".index(src["polarization"]),
                     src["wavelength_nm"] * 1e-9, options)
        else:
            source = fdtd.LineSource if kind == "line" else fdtd.PlaneSource
            profile = src.get("profile", "plane")
            if profile == "mode" and src.get("direction"):
                from ._modal_line import ModalLine
                source = ModalLine
            emitter = source(**options, waveform="plane" if profile == "mode" else profile)
            if kind == "line":
                # An axis-aligned GUI line has exact integer endpoints.
                # Floating arange on a GPU can append a spurious last cell,
                # including a cell in the absorbing boundary.
                full_count = max(src["size"])
                spans = [s.stop-s.start for s in symmetry.cropped(grid,_region(src))]
                count = max(spans)
                coordinates = tuple(list(range(a, a+n)) if n > 1 else [a]*count
                                    for a, n in zip(point, spans))
                grid[coordinates] = emitter
                if mirror and count != full_count and profile == "gaussian":
                    # Normalize with the original full-line width and center.
                    center = full_count//2
                    u = np.arange(count)-center
                    emitter.profile[:] = fdtd.backend.array(
                        emitter.sim_amplitude*np.exp(-2*(u/center)**4),dtype=emitter.profile.dtype)
            else:
                grid[_region(src)] = emitter
            if "_physical" in c or "_mesh_edges_nm" in c or "optical" in c or "analysis" in c or "capture" in c:
                emitter.period = period/grid.time_step
            if profile == "mode":
                axis, transverse, _ = mode_axes(shape, src)
                pol = "xyz".index(src["polarization"])
                segment = list(_region(src))
                if src.get("direction"):
                    x = src["position"][axis]
                    segment[axis] = slice(x-1, x+2)
                region = tuple(segment)
                decay = grid._gui_decay
                if decay is not None and (isinstance(decay, float) or np.any(host(decay[region]) != 1.)):
                    raise ValueError("导模入射截面需无损 / The modal source cross section must be lossless")
                inverse = symmetry.inverse_region(grid,region)
                section = np.moveaxis(host(inverse[..., pol]), axis, 0)
                eps = 1 / section[0].ravel()
                if c.get("conformal") and pol == transverse:
                    longitudinal = np.moveaxis(host(inverse[...,axis]), axis, 0)
                    if not np.allclose(longitudinal, longitudinal[0], rtol=1.e-10, atol=0):
                        raise ValueError("共形导模需要均匀直段 / Nonuniform longitudinal port coefficient")
                    eps = np.column_stack((eps,1./longitudinal[0].ravel()))
                if src.get("direction"):
                    if not np.allclose(section, section[0], rtol=1.e-10 if c.get("conformal") else 0., atol=0):
                        raise ValueError("在波导直段放置模式线 / Place the mode line on a uniform straight section")
                    if count != full_count:
                        emitter.profile = fdtd.backend.ones((full_count,))*emitter.sim_amplitude
                    emitter.match(src, axis, transverse, eps)
                    if count != full_count:
                        emitter.profile = emitter.profile[:count]
                        for key in ("_e_correction","_h_correction"):
                            setattr(emitter,key,getattr(emitter,key)[:count])
                        for key in ("_slice_e","_slice_h"):
                            section = list(getattr(emitter,key))
                            section[transverse] = slice(point[transverse],point[transverse]+count)
                            setattr(emitter,key,tuple(section))
                    continue
                widths = (grid.cell_widths[transverse][region[transverse]]/grid.grid_spacing
                          if "_mesh_edges_nm" in c else None)
                mode, _ = slab_mode(eps, c["spacing_nm"] * 1e-9, grid.time_step,
                                    src["wavelength_nm"] * 1e-9, in_plane=pol == transverse,
                                    average=grid._gui_average,widths=widths)
                if not isinstance(emitter.profile, np.ndarray):
                    mode = emitter.profile.new_tensor(mode)
                emitter.profile *= mode[:count]
    if mirror:
        grid._symmetry = mirror
    return grid


def host(values):
    return values if isinstance(values, np.ndarray) else values.detach().cpu().numpy()


class _Probe:
    """Save E/H vectors first and reduce after stepping, without PCIe stalls."""

    def __init__(self, grid, det, steps, owner=None):
        self.det = det
        self.spatial = det.get("type") in ("line", "block")
        self.position = tuple(det["position"])
        self.weights = None
        if self.spatial and hasattr(grid,"_gui_mesh_config"):
            h = [w[s] for w,s in zip(grid.cell_widths,_region(det))]
            weight = np.multiply.outer(np.multiply.outer(*h[:2]),h[2]).ravel()
            self.weights = weight/weight.sum()
        index = _region(det) if self.spatial else self.position
        self.plans = None
        mirror = getattr(grid,"_gui_mirror",None)
        if mirror and mirror.signs:
            coords = tuple(np.arange(s.start,s.stop) for s in _region(det))
            self.plans = [mirror.sampling_plan(coords,e,block=self.spatial) for e in (True,False)]
            self.mirror = mirror
            self.fields = grid.E,grid.H
            self.launch = None
            if getattr(grid.E,"is_cuda",False):
                from photfdtd.fdtd import _cuda
                from photfdtd.fdtd.backend import backend as bd
                self.launch = _cuda.probe
                self.indices = tuple(bd.array(v,dtype=bd.int) for v in coords)
                self.extent = tuple(map(len,coords))+(3,) if self.spatial else (1,3)
        else:
            self.fields = grid.E[index], grid.H[index]

        def allocate(shape):
            if isinstance(grid.E, np.ndarray):
                return np.empty(shape, grid.E.dtype)
            return grid.E.new_empty(shape)

        field_shape = (*det.get("size",[1,1,1]),3) if self.spatial else (3,)
        self.samples = [(_spool.Buffer(owner, field, steps, field_shape)
                         if owner and self.spatial else allocate((steps, *field_shape)))
                        for field in self.fields]
        self.sensor = None
        if det.get("type") == "current":
            from photfdtd.fdtd import CurrentDetector
            self.sensor = CurrentDetector()
            self.sensor.grid = grid
            self.current = allocate((steps,))

    def sample(self, q):
        for i,(samples, field) in enumerate(zip(self.samples, self.fields)):
            if self.plans:
                sample = self.launch(self.mirror,field,i==0,self.indices,self.extent) if self.launch else None
                field = self.mirror.gather(field,self.plans[i]) if sample is None else sample
                if not self.spatial:
                    field = field[0]
            if isinstance(samples, _spool.Buffer):
                samples.push(q, field)
            else:
                samples[q] = field
        if self.sensor is not None:
            self.current[q] = self.sensor.single_point_current(*self.position)

    def finish(self, i, records, arrays):
        def mean(values):
            return (values.mean(axis=1) if self.weights is None else
                    np.einsum("tj...,j->t...",values,self.weights))
        initial = self.det["component"]
        raw_keys = {}
        for group, samples in enumerate(self.samples):
            if isinstance(samples, _spool.Buffer):
                start = group*3
                for a, block in samples.blocks():
                    region = slice(a, a+len(block))
                    vectors = block.reshape(len(block), -1, 3)
                    records[start:start+3, region] = mean(vectors).T
                    x, y, z = np.moveaxis(vectors, 2, 0)
                    records[6+group, region] = mean(np.hypot(np.hypot(x, y), z))
                labels = FIELD_COMPONENTS[start:start+3] + (FIELD_COMPONENTS[6+group],)
                for axis, label in enumerate(labels):
                    if axis == 3 and label != initial:
                        continue
                    key = f"probe_{i}" if label == initial else f"probe_{i}_{label}"
                    arrays[key] = _spool.Member(samples, axis)
                    raw_keys[label] = key
                continue
            values = host(samples)
            steps = len(values)
            vectors = values.reshape(steps, -1, 3)
            start = group * 3
            records[start:start+3] = mean(vectors).T
            # For spatial probes take mean(|F|), which may be nonzero
            # even for an antisymmetric mode with zero signed mean.
            magnitude = FIELD_COMPONENTS[6+group]
            keep = self.spatial and magnitude == initial
            if keep:
                norms = np.empty(values.shape[:-1], dtype=values.dtype)
            chunk = max(1, 262144 // vectors.shape[1])
            for a in range(0, steps, chunk):
                b = min(a+chunk, steps)
                x, y, z = np.moveaxis(vectors[a:b], 2, 0)
                length = np.hypot(np.hypot(x, y), z)
                records[6+group, a:b] = mean(length)
                if keep:
                    norms[a:b] = length.reshape(norms[a:b].shape)
            if self.spatial:
                for axis, label in enumerate(FIELD_COMPONENTS[start:start+3]):
                    key = f"probe_{i}" if label == initial else f"probe_{i}_{label}"
                    arrays[key] = np.moveaxis(values[..., axis], 0, -1)
                    raw_keys[label] = key
                if keep:
                    raw_keys[magnitude] = f"probe_{i}"
                    arrays[f"probe_{i}"] = np.moveaxis(norms, 0, -1)
        if self.sensor is not None:
            arrays[f"probe_current_{i}"] = host(self.current)
        return raw_keys


def solve(folder):
    from contextlib import ExitStack
    with ExitStack() as stack:
        _solve(folder, stack)


def _solve(folder, stack):
    from .plots import build_result

    info = validate(load(folder / "config.json"))
    from .mesh import map_config
    c, mesh_info = map_config(info["config"])
    plan = info.get("recording", {})
    owner = (stack, folder, plan["chunk_steps"]) if plan.get("streamed") else None
    from . import recordings
    meta = recordings.describe(c)
    arrays = {}
    paired = meta is not None and meta["kind"] in ("rt", "focus")
    if paired:
        arrays.update(recordings.reference(c, meta, lambda n: save(folder / "progress.json", n//2)))
    grid = _setup(c)
    steps = c["steps"]
    monitor = recordings.Recorder(c, grid, meta, owner) if meta else None
    probes = [_Probe(grid, det, steps, owner) for det in c["detectors"]]
    cuda = getattr(grid.E, "is_cuda", False)
    if cuda:
        import torch
    last = 0.0
    for q in range(steps):
        materials.apply_loss(grid)
        grid.step()
        if monitor is not None:
            monitor.sample(q)
        for probe in probes:
            probe.sample(q)
        if q == steps - 1 or (q % 16 == 0 if cuda else monotonic() - last > .15):
            if cuda:
                torch.cuda.synchronize(grid.E.device)
            if monotonic() - last > .15 or q == steps - 1:
                done = (steps+q+1)//2 if paired else q+1
                save(folder / "progress.json", done)
                last = monotonic()

    mirror = info.get("symmetry_info")
    if mirror:
        E,H = symmetry.Field(grid,"E"),symmetry.Field(grid,"H")
    else:
        E, H = host(grid.E), host(grid.H)
    traces = np.empty((len(probes), steps), dtype=E.dtype)
    records = np.empty((len(probes), len(FIELD_COMPONENTS), steps), dtype=E.dtype)
    arrays.update(probe_traces=records, probe_components=np.array(FIELD_COMPONENTS))
    keys = []
    for i, probe in enumerate(probes):
        keys.append(probe.finish(i, records[i], arrays))
        component = probe.det["component"]
        traces[i] = (arrays[f"probe_current_{i}"] if component == "I"
                     else records[i, FIELD_COMPONENTS.index(component)])
    if not np.isfinite(records).all():
        raise ValueError("探测场出现非有限值 / Invalid detector samples")
    dt_s = grid.time_step
    tensor_info = getattr(grid, "_gui_tensor_info", None)
    if monitor is not None:
        arrays.update(monitor.finish("sample"))
        arrays["capture"] = dumps(meta)
    del monitor
    del grid, probes
    if not mirror and not (np.isfinite(E).all() and np.isfinite(H).all()):
        raise ValueError("场中出现非有限值，请检查网格、材料和激励设置")
    manifest = build_result(c, E, H, traces, dt_s)
    if mesh_info:
        manifest.update(design_config=info["config"],mesh=mesh_info)
        arrays["design_config"] = dumps(info["config"])
    if tensor_info is not None:
        manifest["tensor_info"] = tensor_info
    if mirror:
        manifest["symmetry_info"] = mirror
    if meta:
        manifest["capture"] = meta
    if "optical" in c or "analysis" in c:
        # Legacy runs retain their original default graph and flux export.
        optical_result = recordings.reduce_fields(c, meta, arrays, dt_s)
        if paired and meta["kind"] == "rt":
            arrays["sample_Ey_Hz"], arrays["reference_Ey_Hz"] = recordings._rt(c, meta, arrays, dt_s)
        manifest["optics"] = optical_result
        arrays["optics"] = dumps(optical_result)
    for det, raw in zip(manifest["detectors"], keys):
        det.update(components=channels(det), raw_keys=raw)
    write = _spool.save if owner or mirror else np.savez
    write(folder / "result.npz", E=E, H=H, traces=traces, dt_s=dt_s, config=dumps(c), **arrays)
    save(folder / "result.json", manifest)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    try:
        solve(folder)
    except Exception as exc:
        save(folder / "error.json", f"{type(exc).__name__}: {exc}"[:500])
        raise
