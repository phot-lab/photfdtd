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

// Each thread owns all three components of one target cell. For E the
// stencil is backward. For H, center minus the forward neighbor also
// incorporates the minus sign from Faraday's law.
extern "C" __global__ void yee(
    Real *target, const Real *field, const Real *inverse, const unsigned short *ids,
    int nx, int ny, int nz, int electric, int uniform,
    Real rx, Real ry, Real rz, Real scale)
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
    Real cx = (fz - field[at(iy,2,cells)]) * ry - (fy - field[at(iz,1,cells)]) * rz;
    Real cy = (fx - field[at(iz,0,cells)]) * rz - (fz - field[at(ix,2,cells)]) * rx;
    Real cz = (fy - field[at(ix,1,cells)]) * rx - (fx - field[at(iy,0,cells)]) * ry;
    int i = 3 * (ids && electric ? ids[cell] : cell);
    target[a] += scale * inverse[uniform ? 0 : i]   * cx;
    target[b] += scale * inverse[uniform ? 0 : i+1] * cy;
    target[c] += scale * inverse[uniform ? 0 : i+2] * cz;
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
        yee, pml = ct.c_void_p(), ct.c_void_p()
        for name, function in ((b"yee", yee), (b"pml", pml)):
            _check(driver.cuModuleGetFunction(ct.byref(function), module, name),
                   "cuModuleGetFunction")
        return driver.cuLaunchKernel, yee, pml
    except (OSError, AttributeError, RuntimeError) as error:
        warnings.warn(f"Fused FDTD unavailable, using PyTorch operations: {error}", RuntimeWarning)
        return None


def _launch(launch, kernel, stream, cells, *args):
    # Keep the typed storage alive until the driver has copied each argument.
    pointers = (ct.c_void_p * len(args))(*(ct.addressof(value) for value in args))
    _check(launch(kernel, (cells + 255) // 256, 1, 1, 256, 1, 1, 0,
                  ct.c_void_p(stream), pointers, None), "cuLaunchKernel")


# Keep CUDA handles outside checkpoints. At most two graphs per live grid.
_graphs = WeakKeyDictionary()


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
    for face in grid.boundaries:
        if isinstance(face, PeriodicBoundary):
            # Periodic copies must stay interleaved with PML corrections.
            faces.append(face)
            continue
        if not isinstance(face, PML) or not hasattr(face, "_phi_E"):
            return False
        axis = face.axis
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
    launch, yee, pml = kernels
    real = ct.c_float if single else ct.c_double
    stream = torch.cuda.current_stream(device).cuda_stream
    target_ptr, field_ptr = ct.c_void_p(target.data_ptr()), ct.c_void_p(field.data_ptr())
    ids_ptr = ct.c_void_p(ids.data_ptr() if ids is not None else None)
    reciprocal = [real(1.0 / real(value).value) for value in spacings]

    def dispatch(active_stream):
        _launch(launch, yee, active_stream, cells, target_ptr, field_ptr, ct.c_void_p(inverse.data_ptr()), ids_ptr,
                ct.c_int(nx), ct.c_int(ny), ct.c_int(nz), ct.c_int(electric), ct.c_int(uniform),
                *reciprocal, real(scale))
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
                     target_ptr.value, field_ptr.value, eps.data_ptr(), inverse.data_ptr(), ids_ptr.value, face_key)
        if _replay(grid, electric, signature, dispatch):
            return True
    dispatch(stream)
    return True
