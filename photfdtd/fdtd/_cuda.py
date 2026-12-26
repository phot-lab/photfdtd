"""Fused Yee and PML steps for CUDA tensors, with no build-time dependency.

Compile once per CUDA device and precision using the NVRTC library bundled
with CUDA PyTorch. The driver launches directly on the current PyTorch stream.
PHOTFDTD_CUDA=0 selects the reference tensor implementation.
"""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import warnings
from weakref import WeakKeyDictionary


_SOURCE = r"""
__device__ __forceinline__ int at(int cell, int component, int cells) {
    return SOA ? component * cells + cell : 3 * cell + component;
}

// Axis codes: 0 unrestricted, 3 PEC only, +/-1 odd or +/-2 even full
// extent. The sign specifies the parity of tangential electric components.
__device__ __forceinline__ int layers(int mode) {
    return mode == 0 ? 0 : 2 + (abs(mode) == 2);
}

__device__ __forceinline__ bool on_face(int p, int n, int mode) {
    return mode != 0 && (p == 0 || p >= n + 1 - layers(mode));
}

// Resolve all intersecting planes before touching memory. A reflected cell
// reads only independent interior nodes, never another thread's ghost cell.
__device__ __forceinline__ int map_boundary(
    int p, int n, int mode, bool half, int &factor)
{
    if (mode == 0) return p;
    if ((!half && p == 0) || (mode == 3 && p == n-1)) factor = 0;
    if (mode == 3) return p;
    int end = 2*n - 1 - abs(mode) - int(half);
    int parity = (mode < 0) == half ? 1 : -1;
    if (2*p == end && parity < 0) factor = 0;
    if (2*p <= end) return p;
    factor *= parity;
    return end - p;
}

extern "C" __global__ void mirror(
    Real *field, int nx, int ny, int nz, int mx, int my, int mz, int electric)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int sx = layers(mx)*ny*nz, sy = layers(my)*nx*nz;
    int x, y, z;
    // Only visit boundary planes. X owns overlapping edges, then Y, then Z.
    if (p < sx) {
        int layer = p / (ny*nz);
        x = layer == 0 ? 0 : nx - layer;
        y = (p / nz) % ny;
        z = p % nz;
    } else if (p < sx + sy) {
        p -= sx;
        int layer = p / (nx*nz);
        x = (p / nz) % nx;
        y = layer == 0 ? 0 : ny - layer;
        z = p % nz;
        if (on_face(x, nx, mx)) return;
    } else {
        p -= sx + sy;
        if (p >= layers(mz)*nx*ny) return;
        int layer = p / (nx*ny);
        x = (p / ny) % nx;
        y = p % ny;
        z = layer == 0 ? 0 : nz - layer;
        if (on_face(x, nx, mx) || on_face(y, ny, my)) return;
    }
    int cell = (x * ny + y) * nz + z, cells = nx*ny*nz;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int factor = 1;
        int u = map_boundary(x, nx, mx, (c == 0) == electric, factor);
        int v = map_boundary(y, ny, my, (c == 1) == electric, factor);
        int w = map_boundary(z, nz, mz, (c == 2) == electric, factor);
        int src = (u * ny + v) * nz + w;
        if (!factor) field[at(cell,c,cells)] = 0;
        else if (src != cell) field[at(cell,c,cells)] = factor * field[at(src,c,cells)];
    }
}

// Fold a full-domain detector coordinate into the retained half. A trailing
// half-step beyond the physical wall has zero field by definition.
__device__ __forceinline__ int fold(
    int p, int n, int mode, bool half, int &factor)
{
    if (mode == 0 || mode == 3) return p;
    int end = 2*n - 1 - abs(mode) - int(half);
    if (p > end) {
        factor = 0;
        return 0;
    }
    if (2*p <= end) return p;
    if ((mode < 0) != half) factor = -factor;
    return end - p;
}

extern "C" __global__ void probe(
    Real *samples, const Real *field, const long long *xs, const long long *ys,
    const long long *zs, int count, int by, int bz, int nx, int ny, int nz,
    int mx, int my, int mz, int electric)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count) return;
    int x = xs[by ? p / (by*bz) : p];
    int y = ys[by ? (p / bz) % by : p];
    int z = zs[by ? p % bz : p];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int factor = 1;
        int u = fold(x, nx, mx, (c == 0) == electric, factor);
        int v = fold(y, ny, my, (c == 1) == electric, factor);
        int w = fold(z, nz, mz, (c == 2) == electric, factor);
        int src = (u * ny + v) * nz + w;
        samples[3*p+c] = factor * field[at(src,c,nx*ny*nz)];
    }
}

// Pass up to six compact PML descriptors as kernel arguments. Closed-over
// constants need no per-step parameter copies or persistent device storage.
struct Face {
    Real *phi;
    const Real *b, *c;
    int start, width;
};
struct Walls { Face side[6]; };

__device__ __forceinline__ void correct(
    Face face, int coordinate, int cell, int group, int extent, int stride,
    int electric, Real du, Real dv, Real reciprocal, Real scale,
    const Real *eps, int u, int v, Real &tu, Real &tv)
{
    int layer = coordinate - face.start;
    if ((unsigned)layer >= (unsigned)face.width) return;
    int p = cell - (group * (extent - face.width) + face.start) * stride;
    Real pu = face.phi[2*p] * face.b[layer];
    Real pv = face.phi[2*p+1] * face.b[layer];
    if (electric ? layer > 0 : layer + 1 < face.width) {
        pu -= (electric ? dv : -dv) * face.c[layer] * reciprocal;
        pv += (electric ? du : -du) * face.c[layer] * reciprocal;
    }
    face.phi[2*p] = pu;
    face.phi[2*p+1] = pv;
    tu += scale * eps[u] * pu;
    tv += scale * eps[v] * pv;
}

// Each thread owns all three components of one target cell. For E the
// stencil is backward. For H, center minus the forward neighbor also
// incorporates the minus sign from Faraday's law.
__device__ __forceinline__ void yee_step(
    Real *target, const Real *field, const Real *inverse, const unsigned short *ids,
    int nx, int ny, int nz, int electric, int uniform,
    Real rx, Real ry, Real rz, Real scale, const Real *inv_eps, const Walls *walls)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= nx * ny * nz) return;
    int x = cell / (ny * nz), y = (cell / nz) % ny, z = cell % nz;
    int cells = nx * ny * nz;
    int step = electric ? -1 : 1;
    int ix = (electric ? x > 0 : x + 1 < nx) ? cell + step * ny * nz : cell;
    int iy = (electric ? y > 0 : y + 1 < ny) ? cell + step * nz : cell;
    int iz = (electric ? z > 0 : z + 1 < nz) ? cell + step : cell;
    int a = at(cell, 0, cells), b = at(cell, 1, cells), c = at(cell, 2, cells);
    Real fx = field[a], fy = field[b], fz = field[c];
    Real dxy = fy - field[at(ix,1,cells)], dxz = fz - field[at(ix,2,cells)];
    Real dyz = fz - field[at(iy,2,cells)], dyx = fx - field[at(iy,0,cells)];
    Real dzx = fx - field[at(iz,0,cells)], dzy = fy - field[at(iz,1,cells)];
    int i = 3 * (ids && electric ? ids[cell] : cell);
    Real tx = target[a] + scale * inverse[uniform ? 0 : i] * (dyz * ry - dzy * rz);
    Real ty = target[b] + scale * inverse[uniform ? 0 : i+1] * (dzx * rz - dxz * rx);
    Real tz = target[c] + scale * inverse[uniform ? 0 : i+2] * (dxy * rx - dyx * ry);
    if (walls) {
        const Real *eps = inv_eps + 3 * (ids ? ids[cell] : cell);
        Real s = electric ? scale : -scale;
        // Preserve the original order at corners. All corrections use the
        // same unscaled differences already fetched for the bulk curl.
        #pragma unroll
        for (int side = 0; side < 2; ++side)
            correct(walls->side[side], x, cell, 0, nx, ny*nz, electric,
                    dxy, dxz, rx, s, eps, 1, 2, ty, tz);
        #pragma unroll
        for (int side = 2; side < 4; ++side)
            correct(walls->side[side], y, cell, x, ny, nz, electric,
                    dyz, dyx, ry, s, eps, 2, 0, tz, tx);
        #pragma unroll
        for (int side = 4; side < 6; ++side)
            correct(walls->side[side], z, cell, x*ny+y, nz, 1, electric,
                    dzx, dzy, rz, s, eps, 0, 1, tx, ty);
    }
    target[a] = tx;
    target[b] = ty;
    target[c] = tz;
}

extern "C" __global__ void yee(
    Real *target, const Real *field, const Real *inverse, const unsigned short *ids,
    int nx, int ny, int nz, int electric, int uniform, Real rx, Real ry, Real rz, Real scale)
{
    yee_step(target, field, inverse, ids, nx, ny, nz, electric, uniform,
             rx, ry, rz, scale, 0, 0);
}

extern "C" __global__ void yee_pml(
    Real *target, const Real *field, const Real *inverse, const unsigned short *ids,
    int nx, int ny, int nz, int electric, int uniform, Real rx, Real ry, Real rz, Real scale,
    const Real *inv_eps, Walls walls)
{
    yee_step(target, field, inverse, ids, nx, ny, nz, electric, uniform,
             rx, ry, rz, scale, inv_eps, &walls);
}

// PML history reads only the other field. Updating it after the bulk kernel
// permits fusing the recurrence and correction. Launch faces in registration
// order so edges and corners receive every correction deterministically.
extern "C" __global__ void pml(
    Real *target, const Real *field, const Real *inv_eps, const unsigned short *ids, Real *phi,
    const Real *b, const Real *c, int count, int cells, int axis, int stride,
    int extent, int thickness, int high, int electric, Real reciprocal, Real scale)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count) return;
    int layer = (p / stride) % thickness;
    int group = p / (stride * thickness);
    int offset = high ? extent - thickness : 0;
    int i = p + (group * (extent - thickness) + offset) * stride;
    int u = (axis + 1) % 3, v = (axis + 2) % 3;
    Real pu = phi[2*p] * b[layer], pv = phi[2*p+1] * b[layer];
    if (electric ? layer > 0 : layer + 1 < thickness) {
        int lo = electric ? i - stride : i;
        int hi = lo + stride;
        pu -= (field[at(hi,v,cells)] - field[at(lo,v,cells)]) * c[layer] * reciprocal;
        pv += (field[at(hi,u,cells)] - field[at(lo,u,cells)]) * c[layer] * reciprocal;
    }
    phi[2*p] = pu;
    phi[2*p+1] = pv;
    // The reference PML uses inverse permittivity for both corrections.
    int material = ids ? ids[i] : i;
    target[at(i,u,cells)] += scale * inv_eps[3*material+u] * pu;
    target[at(i,v,cells)] += scale * inv_eps[3*material+v] * pv;
}
"""


def _check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with CUDA status {status}")


def _compile(nvrtc, architecture, precision, soa):
    program = ct.c_void_p()
    source = f"typedef {precision} Real;\n#define SOA {int(soa)}\n{_SOURCE}".encode()
    _check(nvrtc.nvrtcCreateProgram(ct.byref(program), source, b"fdtd.cu", 0, None, None),
           "nvrtcCreateProgram")
    try:
        options = (ct.c_char_p * 2)(f"--gpu-architecture=compute_{architecture}".encode(),
                                    b"--fmad=false")
        status = nvrtc.nvrtcCompileProgram(program, len(options), options)
        size = ct.c_size_t()
        if status:
            nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"NVRTC compilation failed ({status}): {log.value.decode(errors='replace')}")
        _check(nvrtc.nvrtcGetPTXSize(program, ct.byref(size)), "nvrtcGetPTXSize")
        ptx = ct.create_string_buffer(size.value)
        _check(nvrtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
        return ptx
    finally:
        nvrtc.nvrtcDestroyProgram(ct.byref(program))


@lru_cache(maxsize=None)
def _kernels(device, precision, soa):
    import torch

    try:
        root = Path(torch.__file__).parent
        if os.name == "nt":
            driver = ct.WinDLL("nvcuda.dll")
            library = next((root / "lib").glob("nvrtc64_*.dll"), "nvrtc64.dll")
        else:
            driver = ct.CDLL("libcuda.so.1")
            directory = root.parent / "nvidia" / "cuda_nvrtc" / "lib"
            library = next(directory.glob("libnvrtc.so*"), "libnvrtc.so")
        nvrtc = ct.CDLL(str(library))
        major, minor = torch.cuda.get_device_capability(device)
        ptx = _compile(nvrtc, 10 * major + minor, precision, soa)
        module = ct.c_void_p()
        _check(driver.cuModuleLoadData(ct.byref(module), ptx), "cuModuleLoadData")
        functions = {}
        for name in ("yee", "pml", "mirror", "probe", "yee_pml"):
            function = ct.c_void_p()
            _check(driver.cuModuleGetFunction(ct.byref(function), module, name.encode()),
                   "cuModuleGetFunction")
            functions[name] = function
        return driver.cuLaunchKernel, functions
    except (OSError, AttributeError, RuntimeError) as error:
        warnings.warn(f"Fused FDTD unavailable, using PyTorch operations: {error}", RuntimeWarning)
        return None


def _launch(launch, kernel, stream, cells, *args):
    # Keep the typed storage alive until the driver has copied each argument.
    pointers = (ct.c_void_p * len(args))(*(ct.addressof(value) for value in args))
    _check(launch(kernel, (cells + 255) // 256, 1, 1, 256, 1, 1, 0,
                  ct.c_void_p(stream), pointers, None), "cuLaunchKernel")


def _mirror_context(domain, field):
    if (not getattr(field, "is_cuda", False) or os.environ.get("PHOTFDTD_CUDA") == "0"
            or os.environ.get("PHOTFDTD_CUDA_MIRROR") == "0"):
        return None
    import torch

    if (field.dtype not in (torch.float32, torch.float64) or field.requires_grad
            or field.device.index != torch.cuda.current_device()
            or field.shape != domain.shape + (3,) or field.numel() > 2**31 - 1):
        return None
    soa = not field.is_contiguous()
    if soa and not field.movedim(-1, 0).is_contiguous():
        return None
    kernels = _kernels(field.device, "float" if field.dtype == torch.float32 else "double", soa)
    if kernels is None:
        return None
    launch, functions = kernels
    return launch, functions, torch.cuda.current_stream().cuda_stream


def mirror(domain, field, electric):
    """Apply all PEC and mirror planes in one pass after source injection."""
    context = _mirror_context(domain, field)
    if context is None:
        return False
    launch, functions, stream = context
    modes = domain.axis_modes
    count = sum((2 + (abs(mode) == 2)) * (field.numel() // (3 * domain.shape[axis]))
                for axis, mode in enumerate(modes) if mode)
    if count:
        _launch(launch, functions["mirror"], stream, count, ct.c_void_p(field.data_ptr()),
                *map(ct.c_int, domain.shape + modes + (electric,)))
    return True


def probe(domain, field, electric, coordinates, shape):
    """Gather a line or Cartesian block using three compact coordinate vectors."""
    context = _mirror_context(domain, field)
    if context is None:
        return None
    import torch

    lengths = shape[:3] if len(shape) == 4 else (shape[0],) * 3
    if not all(isinstance(vector, torch.Tensor) and vector.dtype == torch.int64
               and vector.device == field.device and vector.is_contiguous() and vector.numel() == size
               for vector, size in zip(coordinates, lengths)):
        return None
    launch, functions, stream = context
    count = lengths[0] * lengths[1] * lengths[2] if len(shape) == 4 else shape[0]
    if not count or 3 * count > 2**31 - 1:
        return None
    result = field.new_empty(shape)
    by, bz = shape[1:3] if len(shape) == 4 else (0, 0)
    _launch(launch, functions["probe"], stream, count, ct.c_void_p(result.data_ptr()),
            ct.c_void_p(field.data_ptr()), *(ct.c_void_p(v.data_ptr()) for v in coordinates),
            ct.c_int(count), ct.c_int(by), ct.c_int(bz),
            *map(ct.c_int, domain.shape + domain.axis_modes + (electric,)))
    return result


# Keep CUDA handles outside checkpoints. At most two graphs per live grid.
_graphs = WeakKeyDictionary()


class _Face(ct.Structure):
    _fields_ = [("phi", ct.c_void_p), ("b", ct.c_void_p), ("c", ct.c_void_p),
                ("start", ct.c_int), ("width", ct.c_int)]


def _replay(grid, electric, signature, dispatch):
    import torch

    cache = _graphs.setdefault(grid, {})
    previous, graph = cache.get(electric, (None, None))
    if previous != signature:
        try:
            stream = torch.cuda.Stream()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    dispatch(stream.cuda_stream)
                finally:
                    graph.capture_end()
        except (AttributeError, RuntimeError, TypeError) as error:
            warnings.warn(f"CUDA graph capture unavailable, using direct launches: {error}", RuntimeWarning)
            graph = None
        cache[electric] = signature, graph
    if graph is None:
        return False
    graph.replay()
    return True


def update(grid, electric, scale):
    """Return False only before dispatch, so retries never double-update fields."""
    if not getattr(grid.E, "is_cuda", False) or os.environ.get("PHOTFDTD_CUDA") == "0":
        return False
    import torch
    from .boundaries import PML, PeriodicBoundary

    dtype, device = grid.E.dtype, grid.E.device
    if dtype not in (torch.float32, torch.float64) or device.index != torch.cuda.current_device():
        return False
    nx, ny, nz = grid.shape
    cells = nx * ny * nz
    if cells <= 0 or 3 * cells > 2**31 - 1:
        return False

    def compatible(tensor, size):
        return (isinstance(tensor, torch.Tensor) and tensor.device == device
                and tensor.dtype == dtype and tensor.is_contiguous()
                and tensor.numel() == size and not tensor.requires_grad)

    target, field = (grid.E, grid.H) if electric else (grid.H, grid.E)
    soa = not target.is_contiguous()
    if target.shape != grid.shape + (3,) or field.shape != target.shape:
        return False
    target_storage = target.movedim(-1, 0) if soa else target
    field_storage = field.movedim(-1, 0) if soa else field
    ids = grid._material_ids
    if ids is not None and (ids.device != device or ids.dtype != torch.int16
                            or ids.shape != grid.shape or not ids.is_contiguous()):
        return False
    eps = grid._material_table if ids is not None else grid.inverse_permittivity
    entries = len(eps) if ids is not None else cells
    inverse = eps if electric else grid._inverse_permeability
    uniform = not electric and getattr(inverse, "shape", None) == (1,)
    if not (compatible(target_storage, 3 * cells) and compatible(field_storage, 3 * cells)
            and compatible(eps, 3 * entries)):
        return False
    if not electric and not compatible(inverse, 1 if uniform else 3 * cells):
        return False
    if target.data_ptr() == field.data_ptr():
        return False
    spacings = (grid.grid_spacing_x, grid.grid_spacing_y, grid.grid_spacing_z)
    if not all(isinstance(value, (float, int)) and value > 0 for value in spacings):
        return False

    faces = []
    fused = bool(grid.boundaries) and os.environ.get("PHOTFDTD_CUDA_PML") == "fused"
    slots = []
    for face in grid.boundaries:
        if isinstance(face, PeriodicBoundary):
            # Periodic copies must stay interleaved with PML corrections.
            fused = False
            faces.append(face)
            continue
        if not isinstance(face, PML) or not hasattr(face, "_phi_E"):
            return False
        axis = face.axis
        if fused:
            # The fused kernel applies x/y/z low/high corrections in this
            # exact order. Other registration orders retain separate launches.
            slot = 2 * axis + int(face.high)
            if slots and slot <= slots[-1]:
                fused = False
            slots.append(slot)
        extent, stride = grid.shape[axis], (ny * nz, nz, 1)[axis]
        thickness = face.thickness
        count = cells // extent * thickness
        phi, b, c = ((face._phi_E, face._bE, face._cE) if electric
                     else (face._phi_H, face._bH, face._cH))
        if not (0 < thickness <= extent and compatible(phi, 2 * count)
                and compatible(b, thickness) and compatible(c, thickness)):
            return False
        faces.append((phi, b, c, count, axis, stride, extent, thickness, face.high))

    single = dtype == torch.float32
    kernels = _kernels(device, "float" if single else "double", soa)
    if kernels is None:
        return False
    launch, functions = kernels
    yee, pml = functions["yee"], functions["pml"]
    real = ct.c_float if single else ct.c_double
    stream = torch.cuda.current_stream(device).cuda_stream
    target_ptr, field_ptr = ct.c_void_p(target.data_ptr()), ct.c_void_p(field.data_ptr())
    ids_ptr = ct.c_void_p(ids.data_ptr() if ids is not None else None)
    reciprocal = [real(1.0 / real(value).value) for value in spacings]

    def dispatch(active_stream):
        args = (target_ptr, field_ptr, ct.c_void_p(inverse.data_ptr()), ids_ptr,
                ct.c_int(nx), ct.c_int(ny), ct.c_int(nz), ct.c_int(electric), ct.c_int(uniform),
                *reciprocal, real(scale))
        if fused:
            walls = (_Face * 6)()
            for slot, face in zip(slots, faces):
                phi, b, c, _, _, _, extent, thickness, high = face
                walls[slot] = _Face(phi.data_ptr(), b.data_ptr(), c.data_ptr(),
                                    extent - thickness if high else 0, thickness)
            _launch(launch, functions["yee_pml"], active_stream, cells, *args,
                    ct.c_void_p(eps.data_ptr()), walls)
            return
        _launch(launch, yee, active_stream, cells, *args)
        for face in faces:
            if isinstance(face, PeriodicBoundary):
                if electric:
                    face.update_E()
                else:
                    face.update_H()
                continue
            phi, b, c, count, axis, stride, extent, thickness, high = face
            _launch(launch, pml, active_stream, count, target_ptr, field_ptr, ct.c_void_p(eps.data_ptr()), ids_ptr,
                    ct.c_void_p(phi.data_ptr()), ct.c_void_p(b.data_ptr()), ct.c_void_p(c.data_ptr()),
                    ct.c_int(count), ct.c_int(cells), ct.c_int(axis), ct.c_int(stride), ct.c_int(extent),
                    ct.c_int(thickness), ct.c_int(high), ct.c_int(electric), reciprocal[axis],
                    real(scale if electric else -scale))

    if (faces and os.environ.get("PHOTFDTD_CUDA_GRAPH") != "0"
            and all(isinstance(face, tuple) for face in faces)
            and hasattr(torch.cuda, "is_current_stream_capturing")
            and not torch.cuda.is_current_stream_capturing()):
        # Revalidate every captured pointer and scalar. In-place field changes,
        # sources and detectors remain visible between successive half-steps.
        face_key = tuple((phi.data_ptr(), b.data_ptr(), c.data_ptr(), *params)
                         for phi, b, c, *params in faces)
        signature = (device, dtype, soa, grid.shape, spacings, scale, uniform, stream,
                     target_ptr.value, field_ptr.value, eps.data_ptr(), inverse.data_ptr(), ids_ptr.value,
                     face_key, fused)
        if _replay(grid, electric, signature, dispatch):
            return True
    dispatch(stream)
    return True
