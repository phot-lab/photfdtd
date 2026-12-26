import math

import numpy as np
import scipy.sparse as sps

from photfdtd.fdtd import constants
from .solve import solve


def calculate_s(vect, k0=None, n=1, sigmaE_max=None):
    """Complex stretch for the staggered electric and magnetic PML grids."""
    omega = constants.c * k0
    distance = np.max(np.abs(vect))
    if sigmaE_max is None:
        sigmaE_max = 1.5 * constants.eps0 * constants.c * n * math.log(1 / 1e-10) / distance
    sigmaE = sigmaE_max * (vect / distance) ** 2
    return 1 - 1j * sigmaE / (omega * constants.eps0 * n ** 2)


def _derivatives(nx, ny, spacing, k0, background, dtype, low, high, *, along_x):
    """Build both staggered derivatives directly from one-dimensional profiles."""
    length = nx if along_x else ny
    stride = 1 if along_x else nx
    forward = np.full(length, 1 / spacing, dtype=dtype)
    backward = forward.copy()
    for (boundary, width), reverse in ((low, False), (high, True)):
        if boundary != "pml":
            continue
        if width is None or not 0 < width <= length:
            raise ValueError(f"PML width must be between 1 and {length} cells")
        depth = np.arange(width, 0, -1, dtype=float)
        if reverse:
            depth = depth[::-1]
        region = slice(-width, None) if reverse else slice(0, width)
        forward[region] *= 1 / calculate_s((depth - 0.5) * spacing, k0, background)
        backward[region] *= 1 / calculate_s(depth * spacing, k0, background)

    # Fortran flattening makes x the unit-stride direction. Preserve the
    # original stencil at row boundaries and use the *row* weight on both
    # diagonals of each derivative, including its backward half-step.
    if along_x:
        forward = np.tile(forward, ny)
        backward = np.tile(backward, ny)
    else:
        forward = np.repeat(forward, nx)
        backward = np.repeat(backward, nx)
    shape = (nx * ny, nx * ny)
    plus = sps.diags((-forward, forward[:-stride]), (0, stride), shape=shape, format="csr")
    minus = sps.diags((backward, -backward[stride:]), (0, -stride), shape=shape, format="csc")
    return plus, minus


def _permittivity(component, dtype, *, inverse=False):
    # Match scalar n[i,j] ** 2 promotion, including NumPy 1.x float16 input.
    power_dtype = np.asarray(component[0, 0] ** 2).dtype
    values = np.square(component.ravel(order="F"), dtype=power_dtype)
    if inverse:
        values = 1.0 / values
    return sps.diags(values, format="csr", dtype=dtype)


def eigen_build(k0, n, dx, dy, x_boundary_low=None, y_boundary_low=None, x_thickness_low=0, y_thickness_low=0,
                x_boundary_high=None, y_boundary_high=None, x_thickness_high=0, y_thickness_high=0,
                background_index=1):
    """Assemble the transverse Maxwell operator and field reconstruction matrices."""
    n = np.asarray(n)
    nx, ny, _ = n.shape
    x_low = (x_boundary_low, x_thickness_low)
    x_high = (x_boundary_high, x_thickness_high)
    y_low = (y_boundary_low, y_thickness_low)
    y_high = (y_boundary_high, y_thickness_high)
    has_pml = any(side[0] == "pml" for side in (x_low, x_high, y_low, y_high))
    dtype = np.complex128 if has_pml or np.iscomplexobj(n) else np.float64

    # Solve supplies a transposed cross section, so the physical x and y
    # boundaries select the second and first matrix coordinates respectively.
    Ax, Cx = _derivatives(nx, ny, dx, k0, background_index, dtype, y_low, y_high, along_x=True)
    Ay, Cy = _derivatives(nx, ny, dy, k0, background_index, dtype, x_low, x_high, along_x=False)
    epsx = _permittivity(n[..., 0], dtype)
    epsy = _permittivity(n[..., 1], dtype)
    epszi = _permittivity(n[..., 2], dtype, inverse=True)

    # The fourth-order products in the block expansion cancel up to
    # [Cx, Cy]. Retain this commutator exactly, including at PML seams.
    k2 = k0 ** 2
    xz = Ax @ epszi
    yz = Ay @ epszi
    Pxx = k2 * epsx + Cy @ Ay + xz @ Cx @ epsx
    # NumPy 2 can keep scalar powers and reciprocals in half/single
    # precision. Preserve the original products when epszi * epsz differs
    # from unity by more than double-precision roundoff.
    if np.asarray(n[0, 0, 2] ** 2).dtype in (np.float16, np.float32, np.complex64):
        Pxy = xz @ Cy @ epsy - Cy @ Ax
        Pyx = yz @ Cx @ epsx - Cx @ Ay
    else:
        # Form the material jump first. Uniform isotropic regions cancel
        # exactly, leaving only the boundary commutator.
        epsz = _permittivity(n[..., 2], dtype)
        Pxy = xz @ (Cy @ epsy - epsz @ Cy) + (Ax @ Cy - Cy @ Ax)
        Pyx = yz @ (Cx @ epsx - epsz @ Cx) + (Ay @ Cx - Cx @ Ay)
        del epsz
    Pyy = k2 * epsy + Cx @ Ax + yz @ Cy @ epsy
    if has_pml:
        # Without PML both backward differences are polynomials in the
        # same shift. With stretching, the row weights can break commutation.
        commutator = (Cx @ Cy - Cy @ Cx) / k2
        if commutator.nnz:
            x_correct = xz @ commutator
            y_correct = yz @ commutator
            Pxx += x_correct @ Ay
            Pxy -= x_correct @ Ax
            Pyx += y_correct @ Ay
            Pyy -= y_correct @ Ax
    operator = sps.bmat([[Pxx, Pxy], [Pyx, Pyy]], format="csr")
    if has_pml:
        operator._photfdtd_shape = (ny, nx)
        # Sparse mode coupling leaves a pair of nearly independent scalar
        # stencils. Keep geometric separators for densely coupled systems.
        operator._photfdtd_sparse_coupling = Pxy.nnz + Pyx.nnz <= nx * ny
    return operator, {"epsx": epsx, "epsy": epsy, "epszi": epszi,
                      "ux": Ax, "uy": Ay, "vx": Cx, "vy": Cy}
