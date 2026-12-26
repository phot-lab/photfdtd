import time

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as linalg


def _grid_order(shape):
    """Nested dissection with interleaved transverse components per cell."""
    count = int(np.prod(shape))
    cells = np.arange(count, dtype=np.int32).reshape(shape)
    order = np.empty(count, dtype=np.int32)

    def visit(block, offset):
        if block.size <= 4:
            order[offset:offset + block.size] = block.ravel()
            return
        if block.shape[0] < block.shape[1]:
            block = block.T
        middle = block.shape[0] // 2
        left = block[:middle]
        right = block[middle + 1:]
        visit(left, offset)
        visit(right, offset + left.size)
        start = offset + left.size + right.size
        order[start:start + block.shape[1]] = block[middle]

    # x uses unit stride across row boundaries. Reserve its seam and a
    # central row for the final separator so the two interiors stay apart.
    middle = shape[0] // 2
    top, bottom = cells[:middle, 1:], cells[middle + 1:, 1:]
    visit(top, 0)
    visit(bottom, top.size)
    pos = top.size + bottom.size
    order[pos:pos + middle] = cells[:middle, 0]
    order[pos + middle:count - shape[1]] = cells[middle + 1:, 0]
    order[count - shape[1]:] = cells[middle]
    return np.column_stack((order, order + count)).ravel()


def _nested_inverse(shifted, shape):
    order = _grid_order(shape)
    reverse = np.empty_like(order)
    reverse[order] = np.arange(order.size, dtype=order.dtype)
    factor = linalg.splu(shifted[order, :][:, order].tocsc(), permc_spec="NATURAL",
                        options={"SymmetricMode": True})

    def apply(vector):
        return factor.solve(vector[order])[reverse]

    return linalg.LinearOperator(shifted.shape, matvec=apply, dtype=shifted.dtype)


def _checked_pml_modes(P, sigma, initial, neigs):
    """Prefer the diagonal pivot on sparse PML stencils, then verify P v = λ v."""
    shifted = P.tocsc() - sigma * sps.eye(P.shape[0], dtype=P.dtype, format="csc")
    factor = linalg.splu(shifted, permc_spec="MMD_AT_PLUS_A",
                         diag_pivot_thresh=0.1, relax=4)
    inverse = linalg.LinearOperator(P.shape, matvec=factor.solve, dtype=shifted.dtype)
    del shifted
    values, vectors = linalg.eigs(P, neigs, sigma=sigma, v0=initial, OPinv=inverse)
    # Test the unshifted matrix, one mode at a time to bound temporary storage.
    for value, vector in zip(values, vectors.T):
        rhs = value * vector
        error = np.linalg.norm(P @ vector - rhs)
        scale = np.linalg.norm(rhs)
        if not (np.isfinite(scale) and scale > 0 and error <= 1e-11 * scale):
            return None
    return values, vectors


def solve(P, beta_trial, E_trial=None, neigs=1):
    """Return propagation constants and transverse fields nearest beta_trial."""
    sigma = complex(beta_trial) ** 2
    if sigma.imag == 0:
        sigma = sigma.real

    modes = None
    if getattr(P, "_photfdtd_sparse_coupling", False):
        try:
            modes = _checked_pml_modes(P, sigma, E_trial, neigs)
        except (RuntimeError, np.linalg.LinAlgError):
            # SuperLU singular pivot or ARPACK breakdown. Drop the failed
            # factor before attempting the original full-pivot-threshold path.
            pass

    if modes is None:
        inverse = None
        if hasattr(P, "_photfdtd_shape"):
            shifted = P.tocsc() - sigma * sps.eye(P.shape[0], dtype=P.dtype, format="csc")
            inverse = _nested_inverse(shifted, P._photfdtd_shape)
            del shifted
        elif sps.issparse(P) and P.dtype.kind == "f" and not np.iscomplexobj(sigma):
            # Reorder only by the pattern of A + A.T, without symmetrizing A.
            shifted = P.tocsc() - sigma * sps.eye(P.shape[0], dtype=P.dtype, format="csc")
            factor = linalg.splu(shifted, permc_spec="MMD_AT_PLUS_A")
            inverse = linalg.LinearOperator(P.shape, matvec=factor.solve, dtype=shifted.dtype)
            del shifted
        modes = linalg.eigs(P, neigs, sigma=sigma, v0=E_trial, OPinv=inverse)

    beta_squared, fields = modes
    Ex, Ey = np.split(fields, 2)
    return np.sqrt(beta_squared), Ex.T, Ey.T


def solve_fancy(P, beta_trial, E_trial=None, neigs=1):
    """
    Solves eigenproblem with fancier tools
    """
    from petsc4py import PETSc
    from slepc4py import SLEPc

    t = time.time()

    # convert eigenproblem into a form that petsc can understand
    fancy_P = PETSc.Mat().createAIJ(size=P.shape,
                                    csr=(P.indptr, P.indices,
                                         P.data))

    # initalise solver object
    E = SLEPc.EPS();
    E.create()

    # lets set the solver options
    E.setOperators(fancy_P)
    E.setProblemType(SLEPc.EPS.ProblemType.NHEP)
    E.setDimensions(nev=neigs)
    if E_trial != None:
        E.setInitialSpace(E_trial)

    # now we set up the spectral region to look in 	
    E.setTarget(beta_trial ** 2)
    E.setWhichEigenpairs(7)  # look for closest in absoult value

    # beta_trial**2)
    print('Solving eigenmodes using fancy solver')
    E.solve()

    # now we can start unpacking
    nconv = E.getConverged()
    beta = []
    Ex = []
    Ey = []
    vr, wr = fancy_P.getVecs()
    vi, wi = fancy_P.getVecs()
    for i in range(nconv):
        beta.append(E.getEigenpair(i, vr, vi) ** 0.5)
        # beta.append(E.getEigenvalue(i)**0.5)
        Exr, Eyr = np.split(np.array(vr), 2)
        Exi, Eyi = np.split(np.array(vi), 2)
        Ex.append(Exr + 1j * Exi)
        Ey.append(Eyr + 1j * Eyi)

    E.destroy()
    fancy_P.destroy()

    return beta, Ex, Ey
