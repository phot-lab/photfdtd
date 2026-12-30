"""Optional CPU kernels. Imported only for PHOTFDTD_CPU=numba."""

import numpy as np
from numba import njit, prange

from ._cpu import _view
from .boundaries import PML, PeriodicBoundary


@njit(cache=True, parallel=True, error_model="numpy")
def _yee(target, field, inverse, nx, ny, nz, dx, dy, dz, scale, electric, widths):
    """One writer per cell. Retain each division and the reference rounding."""
    plane = ny * nz
    step = -1 if electric else 1
    uniform = inverse.size == 1
    for item in prange(nx * ny * nz):
        cell = np.int64(item)
        x, y, z = cell // plane, (cell // nz) % ny, cell % nz
        ix = cell + step * plane if 0 <= x + step < nx else cell
        iy = cell + step * nz if 0 <= y + step < ny else cell
        iz = cell + step if 0 <= z + step < nz else cell
        fx, fy, fz = field[cell, 0], field[cell, 1], field[cell, 2]
        # Center minus the forward neighbor incorporates the negative sign
        # in the H-field update. Outside the domain the derivative is zero.
        hx = dx if widths is None else widths[x]
        hy = dy if widths is None else widths[nx+y]
        hz = dz if widths is None else widths[nx+ny+z]
        cx = (fz - field[iy, 2]) / hy - (fy - field[iz, 1]) / hz
        cy = (fx - field[iz, 0]) / hz - (fz - field[ix, 2]) / hx
        cz = (fy - field[ix, 1]) / hx - (fx - field[iy, 0]) / hy
        target[cell, 0] += scale * inverse[0 if uniform else 3 * cell] * cx
        target[cell, 1] += scale * inverse[0 if uniform else 3 * cell + 1] * cy
        target[cell, 2] += scale * inverse[0 if uniform else 3 * cell + 2] * cz


@njit(cache=True, parallel=True, error_model="numpy")
def _pml(target, field, eps, phi, decay, weight, axis, stride, extent,
         high, electric, spacing, scale):
    """Fuse history and correction while retaining separate histories at corners."""
    thickness = decay.size
    offset = extent - thickness if high else 0
    u, v = (axis + 1) % 3, (axis + 2) % 3
    for item in prange(phi.shape[0]):
        point = np.int64(item)
        layer = (point // stride) % thickness
        group = point // (stride * thickness)
        cell = point + (group * (extent - thickness) + offset) * stride
        pu = phi[point, 0] * decay[layer]
        pv = phi[point, 1] * decay[layer]
        if (electric and layer + offset > 0) or (not electric and layer + 1 < thickness):
            lo = cell - stride if electric else cell
            hi = lo + stride
            pu -= (field[hi, v] - field[lo, v]) * weight[layer] / spacing
            pv += (field[hi, u] - field[lo, u]) * weight[layer] / spacing
        phi[point, 0], phi[point, 1] = pu, pv
        target[cell, u] += scale * eps[cell, u] * pu
        target[cell, v] += scale * eps[cell, v] * pv


def update(grid, target, field, eps, inverse, spacing, scale, electric):
    """Validate all raw array shapes before entering bounds-check-free kernels."""
    nx, ny, nz = grid.shape
    real = target.dtype.type
    widths = _view(grid._widths[int(electric)]) if grid.nonuniform else None
    deltas = tuple(real(delta[0] if grid.nonuniform else delta) for delta in spacing)
    faces = []
    for face in grid.boundaries:
        if isinstance(face, PeriodicBoundary):
            faces.append(face)
            continue
        if not isinstance(face, PML):
            return False
        axis = face.axis
        extent = grid.shape[axis]
        stride = (ny * nz, nz, 1)[axis]
        thickness = face.thickness
        if not 0 < thickness <= extent:
            return False
        history = ((face._phi_E, face._bE, face._cE) if electric
                   else (face._phi_H, face._bH, face._cH))
        phi, decay, weight = map(_view, history)
        if any(value is None or value.dtype != target.dtype or not value.flags.c_contiguous
               for value in (phi, decay, weight)):
            return False
        if (not phi.flags.writeable or phi.size != 2 * (nx * ny * nz // extent) * thickness
                or decay.shape != (thickness,) or weight.shape != (thickness,)):
            return False
        faces.append((phi.reshape(-1, 2), decay, weight, axis, stride, extent,
                      face.high, electric, real(getattr(face,"_spacing",deltas[axis])),
                      real(scale if electric else -scale)))

    destination = target.reshape(-1, 3)
    source = field.reshape(-1, 3)
    material = np.broadcast_to(inverse, target.shape).reshape(-1, 3)
    _yee(destination, source, inverse.reshape(-1), nx, ny, nz, *deltas, real(scale), electric,widths)
    for face in faces:
        if isinstance(face, PeriodicBoundary):
            if electric:
                face.update_E()
            else:
                face.update_H()
        else:
            _pml(destination, source, material, *face)
    return True
