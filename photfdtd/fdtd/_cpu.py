"""Bounded-memory CPU stepping for NumPy and shared PyTorch CPU arrays.

PHOTFDTD_CPU=0 selects the original array expressions. PHOTFDTD_CPU=numba
enables optional compiled stencils. The default needs only NumPy.
"""

from functools import lru_cache
from itertools import product
import os
import warnings

import numpy as np


def _blocked(target, field, inverse, spacing, scale, electric):
    """Compute directional differences in cache-sized tiles, including halos."""
    shape = field.shape[:3]
    # Two three-component FP64 buffers use at most 768 KiB, independent of
    # simulation size. Prefer long runs along the contiguous dimension.
    capacity = 16384
    nz = min(shape[2], capacity)
    ny = min(shape[1], capacity // nz)
    nx = min(shape[0], capacity // (ny * nz))
    tile = nx, ny, nz
    buffers = np.empty((2, nx * ny * nz, 3), dtype=field.dtype)
    starts = (range(0, size, step) for size, step in zip(shape, tile))
    for start in product(*starts):
        end = tuple(min(i + step, size) for i, step, size in zip(start, tile, shape))
        region = tuple(slice(i, j) for i, j in zip(start, end))
        block = target[region]
        positive, negative = buffers[:, :block.size // 3].reshape((2,) + block.shape)
        positive.fill(0)
        negative.fill(0)
        for axis, delta in enumerate(spacing):
            if shape[axis] == 1:
                continue
            # Along axis a, dF[u]/da enters curl[v] positively and
            # dF[v]/da enters curl[u] negatively, in cyclic component order.
            u, v = (axis + 1) % 3, (axis + 2) % 3
            first = max(start[axis] - int(electric), 0)
            stop = min(end[axis] - int(electric), shape[axis] - 1)
            if first >= stop:
                continue
            lower, upper = list(region), list(region)
            lower[axis] = slice(first, stop)
            upper[axis] = slice(first + 1, stop + 1)
            local = [slice(None)] * 3
            offset = first + int(electric) - start[axis]
            local[axis] = slice(offset, offset + stop - first)
            low, high = field[tuple(lower)], field[tuple(upper)]
            du = positive[tuple(local) + (v,)]
            dv = negative[tuple(local) + (u,)]
            np.subtract(high[..., u], low[..., u], out=du)
            np.subtract(high[..., v], low[..., v], out=dv)
            if isinstance(delta,np.ndarray):
                dshape = [1,1,1]
                dshape[axis] = -1
                delta = delta[first+int(electric):stop+int(electric)].reshape(dshape)
            du /= delta
            dv /= delta
        positive -= negative
        if inverse.size == 1:
            positive *= scale * inverse
        else:
            np.multiply(scale, inverse[region], out=negative)
            positive *= negative
        if electric:
            block += positive
        else:
            block -= positive


@lru_cache(maxsize=1)
def _compiled():
    try:
        from . import _cpu_jit
    except (ImportError, OSError, RuntimeError, AttributeError) as error:
        warnings.warn(f"Numba unavailable, using NumPy tiles: {error}", RuntimeWarning)
        return None
    return _cpu_jit


def _view(array):
    """Expose CPU tensors without copying storage or breaking autograd."""
    if type(array) is np.ndarray:
        return array
    if (getattr(getattr(array, "device", None), "type", None) == "cpu"
            and not array.requires_grad and array.is_contiguous()
            and str(array.dtype) in ("torch.float32", "torch.float64")):
        return array.numpy()
    return None


def update(grid, electric, scale):
    """Return False for tensor layouts that require the reference stepper."""
    if getattr(grid.E, "is_cuda", False):
        return False
    mode = os.environ.get("PHOTFDTD_CPU", "numpy")
    if mode == "0":
        return False
    dest, source = (grid.E, grid.H) if electric else (grid.H, grid.E)
    target, field = _view(dest), _view(source)
    eps = _view(grid.inverse_permittivity)
    inverse = eps if electric else _view(grid._inverse_permeability)
    shape = grid.shape + (3,)
    if any(value is None or not value.flags.c_contiguous for value in (target, field, eps, inverse)):
        return False
    if (target.dtype not in (np.float32, np.float64) or not target.flags.writeable
            or any(value.shape != shape or value.dtype != target.dtype for value in (field, eps, target))
            or inverse.dtype != target.dtype or inverse.shape not in (shape, (1,))
            or not target.size or np.may_share_memory(target, field)):
        return False
    spacing = grid.grid_spacing_x, grid.grid_spacing_y, grid.grid_spacing_z
    if not all(isinstance(delta, (float, int)) and delta > 0 for delta in spacing):
        return False
    if grid.nonuniform:
        from .mesh import steps
        spacing = tuple(_view(d) for d in steps(grid,electric))

    compiled = _compiled() if mode == "numba" else None
    if compiled is None or not compiled.update(grid, target, field, eps, inverse, spacing, scale, electric):
        dx, dy, dz = spacing
        for boundary in grid.boundaries:
            update_phi = boundary.update_phi_E if electric else boundary.update_phi_H
            update_phi(dx=dx, dy=dy, dz=dz)
        _blocked(target, field, inverse, spacing, scale, electric)
        for boundary in grid.boundaries:
            update_field = boundary.update_E if electric else boundary.update_H
            update_field()
    if not isinstance(dest, np.ndarray):
        import torch
        graph = getattr(torch.autograd, "graph", None)
        if hasattr(graph, "increment_version"):
            graph.increment_version(dest)
    return True
