import math

import numpy as np
import scipy.sparse as sps

from photfdtd.fdtd import constants
from .solve import solve


def calculate_s(vect, k0=None, n=1, sigmaE_max=None, *, thickness=None):
    """Stretch for exp(iβs−iωt). Both staggered grids share the same physical wall."""
    depth = np.abs(np.asarray(vect, dtype=float))
    distance = float(depth.max() if thickness is None else thickness)
    n = float(n)
    if not (distance > 0 and k0 > 0 and n > 0):
        raise ValueError("PML thickness, vacuum wavenumber and background must be positive")
    if sigmaE_max is None:
        sigmaE_max = 1.5 * constants.eps0 * constants.c * n * math.log(1e10) / distance
    sigmaE = sigmaE_max * (depth / distance)**2
    return 1 + 1j * sigmaE / (constants.c*k0*constants.eps0*n**2)


def _derivatives(nx, ny, spacing, k0, background, dtype, low, high, *, along_x):
    """Staggered 1-D derivatives, lifted to a Fortran-ordered 2-D plane.

    Zero truncation uses an exterior zero on the high forward and low
    backward stencil. Periodic walls pair only points on the same grid row.
    """
    length = nx if along_x else ny
    walls = [side[0] for side in (low, high)]
    if any(b not in (None, "zero", "periodic", "pml") for b in walls):
        raise ValueError("Boundary must be zero, paired periodic or pml")
    if walls.count("periodic") == 1:
        raise ValueError("Both ends of a periodic dimension must be periodic")
    widths = [w if b == "pml" else 0 for b,w in (low,high)]
    for b,w in zip(walls, widths):
        if b == "pml" and (isinstance(w,bool) or not isinstance(w,(int,np.integer)) or w <= 0):
            raise ValueError("PML width must be a positive integer number of cells")
    if sum(widths) >= length:
        raise ValueError("PML walls must leave a nonempty interior")
    if length == 1:
        blank = sps.csr_matrix((nx*ny,nx*ny),dtype=dtype)
        return blank, blank.tocsc()
    plus = sps.diags((-np.ones(length),np.ones(length-1)),(0,1),
                     dtype=dtype,format="csr") / spacing
    if walls[0] == "periodic":
        plus += sps.csr_matrix(([1/spacing],([length-1],[0])),shape=plus.shape,dtype=dtype)
    minus = -plus.T
    if sum(widths):
        positions = np.arange(length, dtype=float)
        def scale(offset):
            coeff = np.ones(length,dtype=dtype)
            for high_side,width in enumerate(widths):
                if not width:
                    continue
                t = positions+offset
                depth = t-(length-width) if high_side else width-t
                active = depth > 0
                coeff[active] = 1/calculate_s(depth[active]*spacing,k0,background,
                                               thickness=width*spacing)
            return sps.diags(coeff)
        plus = scale(.5) @ plus
        minus = scale(0.) @ minus

    def lift(d, fmt):
        if along_x:
            return sps.kron(sps.eye(ny),d,format=fmt)
        return sps.kron(d,sps.eye(nx),format=fmt)
    return lift(plus,"csr"), lift(minus,"csc")


def _permittivity(component, dtype, *, inverse=False):
    values = np.square(component.ravel(order="F"), dtype=dtype)
    return sps.diags(1./values if inverse else values, format="csr", dtype=dtype)


def eigen_build(k0, n, dx, dy, x_boundary_low=None, y_boundary_low=None, x_thickness_low=0, y_thickness_low=0,
                x_boundary_high=None, y_boundary_high=None, x_thickness_high=0, y_thickness_high=0,
                background_index=1):
    """Assemble the transverse Maxwell operator and field reconstruction matrices."""
    n = np.asarray(n)
    if (n.ndim != 3 or n.shape[2] != 3 or min(n.shape) == 0 or not np.isfinite(n).all()
            or np.any(n == 0) or not all(np.isfinite(v) and v > 0 for v in (k0,dx,dy))):
        raise ValueError("Expected finite nonzero n[nx,ny,3] and positive finite k0, dx, dy")
    nx, ny, _ = n.shape
    x_low = (x_boundary_low, x_thickness_low)
    x_high = (x_boundary_high, x_thickness_high)
    y_low = (y_boundary_low, y_thickness_low)
    y_high = (y_boundary_high, y_thickness_high)
    has_pml = any(side[0] == "pml" for side in (x_low, x_high, y_low, y_high))
    dtype = np.complex128 if has_pml or np.iscomplexobj(n) else np.float64

    Ax, Cx = _derivatives(nx, ny, dx, k0, background_index, dtype, x_low, x_high, along_x=True)
    Ay, Cy = _derivatives(nx, ny, dy, k0, background_index, dtype, y_low, y_high, along_x=False)
    epsx = _permittivity(n[..., 0], dtype)
    epsy = _permittivity(n[..., 1], dtype)
    epszi = _permittivity(n[..., 2], dtype, inverse=True)
    epsz = _permittivity(n[..., 2], dtype)
    # Operators on distinct axes commute, including a separable PML.
    # Form material jumps first to leave constant media exactly uncoupled.
    xz, yz = Ax @ epszi, Ay @ epszi
    Pxx = k0**2*epsx + Cy @ Ay + xz @ Cx @ epsx
    Pyy = k0**2*epsy + Cx @ Ax + yz @ Cy @ epsy
    Pxy = xz @ (Cy @ epsy - epsz @ Cy)
    Pyx = yz @ (Cx @ epsx - epsz @ Cx)
    operator = sps.bmat([[Pxx, Pxy], [Pyx, Pyy]], format="csr")
    if has_pml:
        operator._photfdtd_shape = (ny, nx)
        # Sparse mode coupling leaves a pair of nearly independent scalar
        # stencils. Keep geometric separators for densely coupled systems.
        operator._photfdtd_sparse_coupling = Pxy.nnz + Pyx.nnz <= nx * ny
    return operator, {"epsx": epsx, "epsy": epsy, "epszi": epszi,
                      "ux": Ax, "uy": Ay, "vx": Cx, "vy": Cy}
