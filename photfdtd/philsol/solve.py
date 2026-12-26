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

    visit(cells, 0)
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


def solve(P, beta_trial, E_trial=None, neigs=1):
    """Return propagation constants and transverse fields nearest beta_trial."""
    sigma = complex(beta_trial) ** 2
    if sigma.imag == 0:
        sigma = sigma.real

    inverse = None
    # Geometric nested dissection reduces fill on stretched PML grids.
    # Real dielectric planes typically have much less fill with MMD.
    if hasattr(P, "_photfdtd_shape"):
        shifted = P.tocsc() - sigma * sps.eye(P.shape[0], dtype=P.dtype, format="csc")
        inverse = _nested_inverse(shifted, P._photfdtd_shape)
        del shifted
    elif sps.issparse(P) and P.dtype.kind == "f" and not np.iscomplexobj(sigma):
        # Reorder the shifted operator by the pattern of A + A.T to reduce
        # factor fill. The numerical solve still uses the nonsymmetric matrix.
        shifted = P.tocsc() - sigma * sps.eye(P.shape[0], dtype=P.dtype, format="csc")
        inverse_dtype = shifted.dtype
        factor = linalg.splu(shifted, permc_spec="MMD_AT_PLUS_A")
        del shifted
        inverse = linalg.LinearOperator(P.shape, matvec=factor.solve, dtype=inverse_dtype)

    beta_squared, fields = linalg.eigs(P, neigs, sigma=sigma, v0=E_trial, OPinv=inverse)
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
