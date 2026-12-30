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

    # Seed nested dissection with a central row and a possible periodic seam.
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
    if (P.shape[0] != P.shape[1] or P.shape[0] % 2 or not isinstance(neigs,(int,np.integer))
            or not 1 <= neigs < P.shape[0]-1):
        raise ValueError("Expected a square two-component operator and 1 <= neigs < size-1")
    if not np.isfinite(beta_trial):
        raise ValueError("beta_trial must be finite")
    sigma = complex(beta_trial) ** 2
    if sigma.imag == 0:
        sigma = sigma.real

    elif P.dtype.kind != "c":
        # ARPACK's real-matrix complex shift selects the real part of the
        # resolvent, not necessarily the eigenvalues closest to the target.
        P = P.astype(np.complex128)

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
    for value, vector in zip(beta_squared, fields.T):
        norm = np.linalg.norm(vector)
        scale = abs(value)*norm
        error = np.linalg.norm(P @ vector - value*vector)
        if not (np.isfinite(scale) and scale > 0 and error <= 1.e-7*scale):
            raise RuntimeError("Mode failed the original Maxwell operator residual check")
    Ex, Ey = np.split(fields, 2)
    return np.sqrt(beta_squared), Ex.T, Ey.T


def solve_fancy(P, beta_trial, E_trial=None, neigs=1):
    """Optional serial SLEPc solve with the same vector ordering as solve()."""
    from petsc4py import PETSc
    from slepc4py import SLEPc

    if P.shape[0] != P.shape[1] or P.shape[0] % 2 or not 0 < neigs < P.shape[0]:
        raise ValueError("Expected a square two-component eigenproblem and a valid mode count")
    scalar = PETSc.ScalarType
    complex_build = np.issubdtype(scalar, np.complexfloating)
    target = beta_trial**2
    if not complex_build and (np.iscomplexobj(P.data) or np.imag(target) != 0 or
                              (E_trial is not None and np.iscomplexobj(E_trial))):
        raise ValueError("Use a complex PETSc build for complex fields, PML or target")
    csr = P.tocsr()
    # PETSc AIJ expects CSR. The usual SciPy shift-invert path often
    # supplies CSC; reinterpreting its indptr silently solves P transpose.
    arrays = (csr.indptr.astype(PETSc.IntType, copy=False),
              csr.indices.astype(PETSc.IntType, copy=False),
              csr.data.astype(scalar, copy=False))
    matrix = PETSc.Mat().createAIJ(size=P.shape, csr=arrays, comm=PETSc.COMM_SELF)
    solver = SLEPc.EPS().create(comm=PETSc.COMM_SELF)
    real = matrix.createVecRight()
    imag = None if complex_build else real.duplicate()
    seed = None
    try:
        solver.setOperators(matrix)
        solver.setProblemType(SLEPc.EPS.ProblemType.NHEP)
        solver.setDimensions(nev=neigs)
        if E_trial is not None:
            trial = np.asarray(E_trial, dtype=scalar).reshape(-1)
            if trial.size != P.shape[0]:
                raise ValueError("Initial field size does not match the operator")
            seed = PETSc.Vec().createWithArray(trial, comm=PETSc.COMM_SELF)
            solver.setInitialSpace([seed])
        solver.setTarget(target if complex_build else float(np.real(target)))
        solver.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
        solver.solve()
        if solver.getConverged() < neigs:
            raise RuntimeError("SLEPc did not converge for all requested modes")

        beta, Ex, Ey = [], [], []
        for i in range(neigs):
            if complex_build:
                eigenvalue = solver.getEigenpair(i, real)
                vector = real.getArray(readonly=True).copy()
            else:
                eigenvalue = solver.getEigenpair(i, real, imag)
                vector = real.getArray(readonly=True) + 1j*imag.getArray(readonly=True)
            error = np.linalg.norm(P @ vector - eigenvalue*vector)
            scale = abs(eigenvalue)*np.linalg.norm(vector)
            if not (np.isfinite(scale) and scale > 0 and error <= 1.e-7*scale):
                raise RuntimeError("SLEPc mode failed the original Maxwell operator residual check")
            beta.append(np.sqrt(complex(eigenvalue)))
            x, y = np.split(vector, 2)
            Ex.append(x)
            Ey.append(y)
        return beta, Ex, Ey
    finally:
        solver.destroy()
        for item in (seed, imag, real, matrix):
            if item is not None:
                item.destroy()
