"""Real, lossless 2D Yee-grid port modes for a uniform isotropic grid.

The invariant plane normal is b. TE_b has H_b and in-plane E, TM_b has
E_b and in-plane H. A transverse electric line excites both directions.
"""


MODE3D = dict(min_cells=3, max_cells=16384)


def vector_axes(shape, source, pml):
    """Local right-handed (u, v, propagation) for a vector-mode plane."""
    size = source.get("size", ())
    if (source["type"] != "plane" or min(shape) == 1 or len(size) != 3
            or size.count(1) != 1):
        raise ValueError("矢量导模需要三维网格中的面源 / Use a plane in a 3D grid")
    a = size.index(1)
    u, v = (a+1) % 3, (a+2) % 3
    if min(size[u], size[v]) < MODE3D["min_cells"] or size[u]*size[v] > MODE3D["max_cells"]:
        raise ValueError("矢量导模每边至少 3 格，总面积不超过 16384 格 / "
                         "Mode plane requires at least 3 cells per side and at most 16384 total")
    if source["polarization"] not in ("xyz"[u], "xyz"[v]):
        raise ValueError("导模主偏振必须位于截面内 / Select a tangential dominant polarization")
    if not pml < source["position"][a] < shape[a] - pml - 1:
        raise ValueError("导模面法向两侧各需一格非 PML 介质 / "
                         "Leave at least one non-PML cell on both sides of the mode plane")
    return u, v, a


def mode_axes(shape, source):
    """Return propagation, transverse and invariant axes as integer indices."""
    active = [i for i, cells in enumerate(shape) if cells > 1]
    size = source.get("size", ())
    line = [i for i, cells in enumerate(size) if cells > 1]
    if (source["type"] != "line" or len(active) != 2 or len(line) != 1
            or line[0] not in active or size[line[0]] < 3):
        raise ValueError("二维导模要求沿截面至少 3 格的线源 / "
                         "A 2D port mode requires a transverse line of at least three cells")
    transverse = line[0]
    active.remove(transverse)
    axis = active[0]
    normal = 3 - transverse - axis
    if source["polarization"] not in ("xyz"[transverse], "xyz"[normal]):
        raise ValueError("导模电场须垂直于传播轴 / The launch E must be transverse to propagation")
    return axis, transverse, normal


def slab_mode(epsilon, dx, dt, wavelength, *, in_plane=False, return_b=False, average=False, widths=None):
    """Return peak-normalized transverse E and positive centered admittance.

    Let b² = 4 sin²(β dx/2) and k = 2 dx/(c dt) sin(ω dt/2). For TM_b,
    E_b solves (D+ D- + k² ε) E_b = b² E_b. For TE_b, H_b obeys

        (D+ ε⁻¹ D- + k²) H_b = b² ε⁻¹ H_b.

    The second operator uses the solver's actual staggered material samples.
    Solve for H_b/sqrt(ε) and reconstruct E_t proportional to H_b/ε.
    The magnetic-to-electric ratio after spatial centering is Y for TM_b
    and ε Y for TE_b, with the sign set by the propagation cross product.
    Dirichlet truncation outside the selected line requires cladding margins.
    """
    import numpy as np
    from scipy.linalg import eigh_tridiagonal
    from photfdtd.fdtd import c

    eps = np.asarray(epsilon)
    # A conformal cross section carries the actual transverse and
    # longitudinal Yee coefficients. The latter is not reconstructible
    # from adjacent transverse values on a cut cell.
    longitudinal = None
    if in_plane and eps.ndim == 2 and eps.shape[1] == 2:
        if np.iscomplexobj(eps) or not np.isfinite(eps).all() or np.any(eps <= 0):
            raise ValueError("Invalid dielectric edge profile")
        longitudinal = eps[:,1].astype(np.float64, copy=False)
        eps = eps[:,0]
    if (eps.ndim != 1 or len(eps) < 3 or np.iscomplexobj(eps)
            or not np.isfinite(eps).all() or np.any(eps <= 0)):
        raise ValueError("模式截面需要正实介电常数 / Expected a positive real dielectric profile")
    eps = eps.astype(np.float64, copy=False)
    k = 2 * dx / (c * dt) * np.sin(np.pi * c * dt / wavelength)
    n = len(eps)
    metric = None
    if widths is not None:
        # Widths are ratios to the constant propagation step. H_b lives
        # on primal cell centres and E_b on the dual (low-face) nodes.
        h = np.asarray(widths,dtype=float)
        if h.shape!=(n,) or not np.isfinite(h).all() or np.any(h<=0):
            raise ValueError("Invalid port metric")
        dual = np.r_[h[0],.5*(h[1:]+h[:-1])]
        if in_plane:
            if longitudinal is None:
                raise ValueError("Need both transverse and longitudinal edge coefficients")
            metric = h
            left = 1./(longitudinal*dual)
            right = np.r_[left[1:],1./(eps[-1]*h[-1])]
            scale = eps/metric
        else:
            metric = dual
            right = 1./h
            left = np.r_[right[0],right[:-1]]
            scale = 1./metric
        diagonal = k*k*eps-scale*(left+right)
        off_diagonal = right[:-1]*np.sqrt(scale[:-1]*scale[1:])
    elif in_plane:
        # Every H[j] couples through E_longitudinal[j] and E_longitudinal[j+1].
        # Continue the last cladding value by one cell at the outer boundary.
        if longitudinal is not None:
            left = 1./longitudinal
            right = np.r_[left[1:],1./eps[-1]]
            diagonal = eps*(k*k-left-right)
            off_diagonal = right[:-1]*np.sqrt(eps[:-1]*eps[1:])
        elif average:
            # E along the guide lives on the face between material cells.
            shared = 2. / (eps[:-1] + eps[1:])
            diagonal = eps * (k*k - np.r_[1 / eps[0], shared] - np.r_[shared, 1 / eps[-1]])
            off_diagonal = shared * np.sqrt(eps[:-1] * eps[1:])
        else:
            inverse = 1 / eps
            right = np.r_[inverse[1:], inverse[-1]]
            diagonal = eps * (k*k - inverse - right)
            off_diagonal = np.sqrt(eps[:-1] / eps[1:])
    else:
        diagonal = k*k*eps - 2
        off_diagonal = np.ones(n-1)
    vals, vecs = eigh_tridiagonal(diagonal, off_diagonal,
                                  select="i", select_range=(n-1, n-1))
    b2 = vals[0]
    if not k*k*max(eps[0], eps[-1]) < b2 < 4:
        raise ValueError("未找到传播导模，请扩展线源至两侧包层并检查网格 / "
                         "No guided mode. Include cladding on both sides and check resolution")
    profile = vecs[:, 0]
    if metric is not None:
        profile /= np.sqrt(metric)
    if in_plane:
        profile /= np.sqrt(eps)
        admittance = k * np.sqrt((1 - b2 / 4) / b2)
    else:
        if metric is None and np.array_equal(eps, eps[::-1]):
            profile = (profile + profile[::-1]) / 2
        admittance = np.sqrt(b2 * (1 - b2 / 4)) / k
    profile /= profile[np.argmax(np.abs(profile))]
    if return_b:
        return profile, admittance, np.sqrt(b2)
    return profile, admittance
