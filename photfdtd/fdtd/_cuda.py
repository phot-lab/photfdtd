"""Fused Yee and PML steps for CUDA tensors, with no build-time dependency.

Compile once per CUDA device and precision using the NVRTC library bundled
with CUDA PyTorch. The driver launches directly on the current PyTorch stream.
PHOTFDTD_CUDA=0 selects the reference tensor implementation.
"""

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
import warnings
from weakref import WeakKeyDictionary


_SOURCE = r"""
__device__ __forceinline__ int at(int cell, int component, int cells) {
    return SOA ? component * cells + cell : 3 * cell + component;
}

// Each destination is unique. Its four opposite-component edge curls
// require no atomics or intermediate D buffer. Supports both field layouts.
extern "C" __global__ void couple_xy(
    Real *E, const Real *H, int cells, int rows, Real scale,
    const long long *center, const long long *low, const long long *partner,
    const long long *component, const Real *weight)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    Real sum = 0;
    #pragma unroll
    for (int k=0; k<4; ++k) {
        int p = 4*i+k;
        int j = partner[p];
        Real diff = H[at(center[j],2,cells)] - H[at(low[j],2,cells)];
        sum += weight[p] * diff;
    }
    E[at(center[i],component[i],cells)] += scale * sum;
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
// Zero strides select an invariant material axis. For a full map plane=0
// and the field's existing linear cell index can be used directly.
struct IdLayout {
    int sx, sy, sz, plane, row, edges;
    const Real *metrics;
    int byte_ids;
    unsigned div_y, div_z;
};

// floor(2^32 / d) gives the quotient or one less via a high multiply.
// A single remainder check is exact for every supported linear cell index.
__device__ __forceinline__ unsigned quotient(unsigned n, unsigned d, unsigned reciprocal) {
    if (d == 1) return n;
    unsigned q = __umulhi(n, reciprocal);
    return q + (n - q * d >= d);
}

__device__ __forceinline__ int material_id(const void *ids, int index, IdLayout layout) {
    return layout.byte_ids ? ((const unsigned char *)ids)[index]
                           : ((const unsigned short *)ids)[index];
}

__device__ __forceinline__ void correct(
    Face face, int coordinate, int cell, int group, int extent, int stride,
    int electric, Real du, Real dv, Real reciprocal, Real scale,
    const Real *eps, bool scalar, int u, int v, Real &tu, Real &tv)
{
    int layer = coordinate - face.start;
    if ((unsigned)layer >= (unsigned)face.width) return;
    int p = cell - (group * (extent - face.width) + face.start) * stride;
    Real pu = face.phi[2*p] * face.b[layer];
    Real pv = face.phi[2*p+1] * face.b[layer];
    if (electric ? coordinate > 0 : layer + 1 < face.width) {
        pu -= (electric ? dv : -dv) * face.c[layer] * reciprocal;
        pv += (electric ? du : -du) * face.c[layer] * reciprocal;
    }
    face.phi[2*p] = pu;
    face.phi[2*p+1] = pv;
    tu += scale * eps[scalar ? 0 : u] * pu;
    tv += scale * eps[scalar ? 0 : v] * pv;
}

// Each thread owns all three components of one target cell. For E the
// stencil is backward. For H, center minus the forward neighbor also
// incorporates the minus sign from Faraday's law.
__device__ __forceinline__ void yee_step(
    Real *target, const Real *field, const Real *inverse, const void *ids,
    int nx, int ny, int nz, int electric, int uniform,
    Real rx, Real ry, Real rz, Real scale, const Walls *walls,
    IdLayout layout, int begin, int end)
{
    int cells = nx * ny * nz;
    int cell = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= end) return;
    int row = quotient(cell, nz, layout.div_z);
    int x = quotient(row, ny, layout.div_y);
    int y = row - x * ny, z = cell - row * nz;
    if (layout.metrics) {
        const Real *m = layout.metrics + (electric ? nx+ny+nz : 0);
        rx = m[x];
        ry = m[nx+y];
        rz = m[nx+ny+z];
    }
    int step = electric ? -1 : 1;
    int ix = (electric ? x > 0 : x + 1 < nx) ? cell + step * ny * nz : cell;
    int iy = (electric ? y > 0 : y + 1 < ny) ? cell + step * nz : cell;
    int iz = (electric ? z > 0 : z + 1 < nz) ? cell + step : cell;
    int a = at(cell, 0, cells), b = at(cell, 1, cells), c = at(cell, 2, cells);
    Real fx = field[a], fy = field[b], fz = field[c];
    Real dxy = fy - field[at(ix,1,cells)], dxz = fz - field[at(ix,2,cells)];
    Real dyz = fz - field[at(iy,2,cells)], dyx = fx - field[at(iy,0,cells)];
    Real dzx = fx - field[at(iz,0,cells)], dzy = fy - field[at(iz,1,cells)];
    int edges = electric ? layout.edges : layout.edges >> 3;
    if (edges & 7) {
        if ((edges & 1) && ix == cell) { dxy = fy; dxz = fz; }
        if ((edges & 2) && iy == cell) { dyz = fz; dyx = fx; }
        if ((edges & 4) && iz == cell) { dzx = fx; dzy = fy; }
    }
    int index = layout.plane ? x*layout.sx + y*layout.sy + z*layout.sz : cell;
    int i = 3 * (ids ? material_id(ids, index, layout) : cell);
    Real tx = target[a] + scale * inverse[uniform ? 0 : i] * (dyz * ry - dzy * rz);
    Real ty = target[b] + scale * inverse[uniform ? 0 : i+1] * (dzx * rz - dxz * rx);
    Real tz = target[c] + scale * inverse[uniform ? 0 : i+2] * (dxy * rx - dyx * ry);
    if (walls) {
        bool scalar = uniform;
        const Real *eps = inverse + (uniform ? 0 : i);
        Real s = electric ? scale : -scale;
        // Preserve the original order at corners. All corrections use the
        // same unscaled differences already fetched for the bulk curl.
        #pragma unroll
        for (int side = 0; side < 2; ++side)
            correct(walls->side[side], x, cell, 0, nx, ny*nz, electric,
                    dxy, dxz, rx, s, eps, scalar, 1, 2, ty, tz);
        #pragma unroll
        for (int side = 2; side < 4; ++side)
            correct(walls->side[side], y, cell, x, ny, nz, electric,
                    dyz, dyx, ry, s, eps, scalar, 2, 0, tz, tx);
        #pragma unroll
        for (int side = 4; side < 6; ++side)
            correct(walls->side[side], z, cell, x*ny+y, nz, 1, electric,
                    dzx, dzy, rz, s, eps, scalar, 0, 1, tx, ty);
    }
    target[a] = tx;
    target[b] = ty;
    target[c] = tz;
}

extern "C" __global__ void yee(
    Real *target, const Real *field, const Real *inverse, const void *ids,
    int nx, int ny, int nz, int electric, int uniform, Real rx, Real ry, Real rz, Real scale,
    IdLayout layout)
{
    yee_step(target, field, inverse, ids, nx, ny, nz, electric, uniform,
             rx, ry, rz, scale, 0, layout, 0, nx*ny*nz);
}

extern "C" __global__ void yee_pml(
    Real *target, const Real *field, const Real *inverse, const void *ids,
    int nx, int ny, int nz, int electric, int uniform, Real rx, Real ry, Real rz, Real scale,
    IdLayout layout, Walls walls, int begin, int end)
{
    yee_step(target, field, inverse, ids, nx, ny, nz, electric, uniform,
             rx, ry, rz, scale, &walls, layout, begin, end);
}

// PML history reads only the other field. Updating it after the bulk kernel
// permits fusing the recurrence and correction. Launch faces in registration
// order so edges and corners receive every correction deterministically.
extern "C" __global__ void pml(
    Real *target, const Real *field, const Real *inv_eps, const void *ids, Real *phi,
    const Real *b, const Real *c, int count, int cells, int axis, int stride,
    int extent, int thickness, int high, int electric, Real reciprocal, Real scale,
    IdLayout layout, int scalar)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count) return;
    int layer = (p / stride) % thickness;
    int group = p / (stride * thickness);
    int offset = high ? extent - thickness : 0;
    int i = p + (group * (extent - thickness) + offset) * stride;
    int u = (axis + 1) % 3, v = (axis + 2) % 3;
    Real pu = phi[2*p] * b[layer], pv = phi[2*p+1] * b[layer];
    if (electric ? layer + offset > 0 : layer + 1 < thickness) {
        int lo = electric ? i - stride : i;
        int hi = lo + stride;
        pu -= (field[at(hi,v,cells)] - field[at(lo,v,cells)]) * c[layer] * reciprocal;
        pv += (field[at(hi,u,cells)] - field[at(lo,u,cells)]) * c[layer] * reciprocal;
    }
    phi[2*p] = pu;
    phi[2*p+1] = pv;
    int index = i;
    if (layout.plane)
        index = (i/layout.plane)*layout.sx + ((i%layout.plane)/layout.row)*layout.sy
                + (i%layout.row)*layout.sz;
    int material = ids ? material_id(ids, index, layout) : i;
    target[at(i,u,cells)] += scale * inv_eps[scalar ? 0 : 3*material+u] * pu;
    target[at(i,v,cells)] += scale * inv_eps[scalar ? 0 : 3*material+v] * pv;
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


def _ptx_cache_path(library, architecture, precision, soa):
    """Identify the exact source, compiler binary, target and compile options."""
    try:
        compiler = Path(library).resolve(strict=True)
        info = compiler.stat()
        root = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME")
        cache = Path(root) if root else Path.home() / ".cache"
    except (OSError, RuntimeError):
        return None
    key = (str(compiler), info.st_size, info.st_mtime_ns, architecture, precision, soa,
           "--fmad=false", _SOURCE)
    digest = hashlib.sha256(repr(key).encode()).hexdigest()
    return cache / "photfdtd" / "nvrtc" / (digest + ".ptx")


def _load_module(driver, library, architecture, precision, soa):
    module = ct.c_void_p()
    cache = _ptx_cache_path(library, architecture, precision, soa)
    if cache is not None:
        try:
            image = cache.read_bytes()
            if image and driver.cuModuleLoadData(ct.byref(module), image) == 0:
                return module
        except OSError:
            pass

    image = _compile(ct.CDLL(str(library)), architecture, precision, soa)
    _check(driver.cuModuleLoadData(ct.byref(module), image), "cuModuleLoadData")
    if cache is not None:
        tmp = None
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cache.parent, delete=False) as out:
                tmp = Path(out.name)
                out.write(image.raw)
            os.replace(tmp, cache)
        except OSError:
            pass
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
    return module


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
        major, minor = torch.cuda.get_device_capability(device)
        module = _load_module(driver, library, 10 * major + minor, precision, soa)
        functions = {}
        for name in ("yee", "pml", "mirror", "probe", "yee_pml", "couple_xy"):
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


# Keep CUDA handles outside checkpoints. At most two half-steps and one
# slab graph per live grid, even if the caller switches execution modes.
_graphs = WeakKeyDictionary()
_capture_lock = Lock()


class _Face(ct.Structure):
    _fields_ = [("phi", ct.c_void_p), ("b", ct.c_void_p), ("c", ct.c_void_p),
                ("start", ct.c_int), ("width", ct.c_int)]


class _IdLayout(ct.Structure):
    _fields_ = [
        ("sx", ct.c_int), ("sy", ct.c_int), ("sz", ct.c_int),
        ("plane", ct.c_int), ("row", ct.c_int), ("edges", ct.c_int),
        ("metrics", ct.c_void_p), ("byte_ids", ct.c_int),
        ("div_y", ct.c_uint), ("div_z", ct.c_uint),
    ]


def _replay(grid, electric, signature, dispatch):
    import torch

    cache = _graphs.setdefault(grid, {})
    previous, graph = cache.get(electric, (None, None))
    if previous != signature:
        try:
            stream = torch.cuda.Stream()
            graph = torch.cuda.CUDAGraph()
            # Grid -> source/wall -> Grid cycles may be collected mid-launch.
            # A WeakKeyDictionary eviction would then destroy a prior CUDA
            # graph inside capture, invalidating this stream. Pin the live
            # owners until capture ends, without disabling process-wide GC.
            with _capture_lock, torch.cuda.stream(stream):
                owners = tuple(_graphs)
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    dispatch(stream.cuda_stream)
                finally:
                    graph.capture_end()
                del owners
        except (AttributeError, RuntimeError, TypeError) as error:
            warnings.warn(f"CUDA graph capture unavailable, using direct launches: {error}", RuntimeWarning)
            graph = None
        cache[electric] = signature, graph
    if graph is None:
        return False
    graph.replay()
    return True


@lru_cache(maxsize=None)
def _l2_bytes(device):
    """Query the CUDA driver, including for PyTorch releases without L2 info."""
    try:
        driver = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        handle, size = ct.c_int(), ct.c_int()
        if (driver.cuDeviceGet(ct.byref(handle), device.index) == 0
                and driver.cuDeviceGetAttribute(ct.byref(size), 38, handle) == 0):  # L2_CACHE_SIZE
            return size.value
    except (OSError, AttributeError):
        pass
    return 0


def _large(shape):
    nx, ny, nz = shape
    return min(shape) >= 64 and nx * ny * nz >= 8_000_000


def slab_step(grid, scale):
    """Run a complete leapfrog step with a one-plane lead for E."""
    override = os.environ.get("PHOTFDTD_CUDA_SLAB")
    nx, ny, nz = grid.shape
    if override is None:
        if (not _large(grid.shape) or grid.E.element_size() != 4
                or os.environ.get("PHOTFDTD_CUDA_PML") is not None
                or os.environ.get("PHOTFDTD_CUDA_GRAPH") == "0"):
            return False
        # Target a third of L2 for each E/H slab, leaving space for the
        # forward plane, material coefficients and intersecting PML history.
        budget = _l2_bytes(grid.E.device)
        cost = 3 * 6 * ny * nz * grid.E.element_size()
        if budget < 2 * cost:
            return False
        width = min(8, (budget + cost - 1) // cost)
    else:
        try:
            width = int(override)
        except ValueError:
            return False
    if width < 1 or nx > 1024 * width or hasattr(grid, "_symmetry") or grid._losses:
        return False
    from .detectors import BlockDetector, LineDetector
    from .grid import Grid
    from .sources import LineSource, PointSource

    if (type(grid) is not Grid or "update_E" in vars(grid) or "update_H" in vars(grid)
            or any(type(det) not in (LineDetector, BlockDetector)
                   or "detect_E" in vars(det) or "detect_H" in vars(det)
                   for det in grid.detectors)):
        return False
    source_x = []
    for src in grid.sources:
        if "update_E" in vars(src) or "update_H" in vars(src):
            return False
        if type(src) is PointSource:
            source_x.append(src.x % nx)
        elif type(src) is LineSource:
            source_x.extend(x % nx for x in src.x)
        else:
            return False
    left, right = (min(source_x), max(source_x) + 1) if source_x else (0, 0)
    if override is None and right - left > nx // 4:
        return False
    if not update(grid, None, scale, slab_plan=(left, right, width)):
        return False
    # These built-in probes read only their named field. H never writes E,
    # so sampling the updated E here is identical to sampling before H.
    for det in grid.detectors:
        det.detect_E()
    for src in grid.sources:
        src.update_H()
    for det in grid.detectors:
        det.detect_H()
    return True


def update(grid, electric, scale, slab_plan=None):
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
    layout = _IdLayout()
    if ids is not None:
        if (ids.device != device or ids.dtype not in (torch.uint8, torch.int16)
                or ids.ndim != 3 or not ids.is_contiguous()):
            return False
        if ids.shape != grid.shape:
            if any(a not in (1, b) for a, b in zip(ids.shape, grid.shape)):
                return False
            layout = _IdLayout(*ids.expand(grid.shape).stride(), ny*nz, nz)
        layout.byte_ids = ids.dtype == torch.uint8
    layout.div_y = (1 << 32) // ny if ny > 1 else 0
    layout.div_z = (1 << 32) // nz if nz > 1 else 0
    layout.edges = grid._edge_mask()
    if grid.nonuniform:
        if not compatible(grid._inv_widths,2*(nx+ny+nz)):
            return False
        layout.metrics = grid._inv_widths.data_ptr()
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
    mode = os.environ.get("PHOTFDTD_CUDA_PML")
    whole = slab_plan is not None
    coupling = getattr(grid, "_coupling", None) if electric else None
    coupling_key = ()
    if coupling is not None:
        if whole or nz != 1:
            return False
        if os.environ.get("PHOTFDTD_CUDA_COUPLING") != "0":
            rows = coupling.center.numel()
            indices = (coupling.center, coupling.low, coupling.partner, coupling.where[-1])
            if (not compatible(coupling.weights,4*rows) or any(
                    t.device != device or t.dtype != torch.int64 or not t.is_contiguous()
                    or t.numel() != n for t,n in zip(indices,(rows,rows,4*rows,rows)))):
                return False
            coupling_key = (rows, *(t.data_ptr() for t in (*indices,coupling.weights)))
    if whole:
        left, right, width = slab_plan
        e_faces = []
    fused = whole or (bool(grid.boundaries) and
                      (mode == "fused" or (mode is None and _large(grid.shape))))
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
        if whole:
            if not (compatible(face._phi_E, 2 * count) and compatible(face._bE, thickness)
                    and compatible(face._cE, thickness)):
                return False
            e_faces.append((face._phi_E, face._bE, face._cE, count, axis, stride, extent,
                            thickness, face.high))
    if whole and not fused:
        return False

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
    # The ID table only encodes electric coefficients, never permeability.
    curl_ids = ids_ptr if electric else ct.c_void_p()
    reciprocal = [real(1.0 / real(value).value) for value in spacings]

    def make_walls(patches):
        walls = (_Face * 6)()
        for slot, face in zip(slots, patches):
            phi, b, c, _, _, _, extent, thickness, high = face
            walls[slot] = _Face(phi.data_ptr(), b.data_ptr(), c.data_ptr(),
                                extent - thickness if high else 0, thickness)
        return walls

    if whole:
        # Finish E at every source plane and inject before H can read it.
        # E elsewhere uses H only and is independent of the injected values.
        common = (ct.c_int(nx), ct.c_int(ny), ct.c_int(nz))
        tail = (*reciprocal, real(scale), layout)
        e_args = (field_ptr, target_ptr, ct.c_void_p(eps.data_ptr()), ids_ptr, *common,
                  ct.c_int(1), ct.c_int(0), *tail, make_walls(e_faces))
        h_args = (target_ptr, field_ptr, ct.c_void_p(inverse.data_ptr()), ct.c_void_p(), *common,
                  ct.c_int(0), ct.c_int(uniform), *tail, make_walls(faces))

        def slab(active_stream, args, lo, hi):
            if lo < hi:
                _launch(launch, functions["yee_pml"], active_stream, (hi-lo)*ny*nz,
                        *args, ct.c_int(lo*ny*nz), ct.c_int(hi*ny*nz))

        slab(stream, e_args, left, right)
        for src in grid.sources:
            src.update_E()

    def step_fields(active_stream):
        if whole:
            # One extra E plane is needed by H's forward stencil. Once it
            # has consumed H[stop-1], the entire H slab can be overwritten.
            done = 0
            for start in range(0, nx, width):
                stop = min(start + width, nx)
                end = min(stop + 1, nx)
                slab(active_stream, e_args, done, min(left, end))
                slab(active_stream, e_args, max(done, right), end)
                slab(active_stream, h_args, start, stop)
                done = end
            return
        args = (target_ptr, field_ptr, ct.c_void_p(inverse.data_ptr()), curl_ids,
                ct.c_int(nx), ct.c_int(ny), ct.c_int(nz), ct.c_int(electric), ct.c_int(uniform),
                *reciprocal, real(scale), layout)
        if fused:
            _launch(launch, functions["yee_pml"], active_stream, cells, *args,
                    make_walls(faces), ct.c_int(0), ct.c_int(cells))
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
            metric = reciprocal[axis]
            if grid.nonuniform:
                edge = float(grid.cell_widths[axis][-1 if high else 0])
                metric = real(1.0/real(edge).value)
            _launch(launch, pml, active_stream, count, target_ptr, field_ptr,
                    ct.c_void_p(inverse.data_ptr()), curl_ids,
                    ct.c_void_p(phi.data_ptr()), ct.c_void_p(b.data_ptr()), ct.c_void_p(c.data_ptr()),
                    ct.c_int(count), ct.c_int(cells), ct.c_int(axis), ct.c_int(stride), ct.c_int(extent),
                    ct.c_int(thickness), ct.c_int(high), ct.c_int(electric), metric,
                    real(scale if electric else -scale), layout, ct.c_int(uniform))

    def dispatch(active_stream):
        step_fields(active_stream)
        if coupling_key:
            rows, *pointers = coupling_key
            _launch(launch,functions["couple_xy"],active_stream,rows,target_ptr,field_ptr,
                    ct.c_int(cells),ct.c_int(rows),real(scale),*(ct.c_void_p(p) for p in pointers))

    replayed = False
    if ((faces or whole or coupling_key) and os.environ.get("PHOTFDTD_CUDA_GRAPH") != "0"
            and all(isinstance(face, tuple) for face in faces)
            and hasattr(torch.cuda, "is_current_stream_capturing")
            and not torch.cuda.is_current_stream_capturing()):
        # Revalidate every captured pointer and scalar. In-place field changes,
        # sources and detectors remain visible between successive half-steps.
        face_key = tuple((phi.data_ptr(), b.data_ptr(), c.data_ptr(), *params)
                         for phi, b, c, *params in (faces + e_faces if whole else faces))
        signature = (device, dtype, soa, grid.shape, spacings, scale, uniform, stream,
                     target_ptr.value, field_ptr.value, eps.data_ptr(), inverse.data_ptr(), ids_ptr.value,
                     face_key, bytes(layout), slab_plan, coupling_key, fused)
        replayed = _replay(grid, electric, signature, dispatch)
    if not replayed:
        dispatch(stream)
    if coupling is not None and not coupling_key:
        coupling.update(grid, scale)
    return True
