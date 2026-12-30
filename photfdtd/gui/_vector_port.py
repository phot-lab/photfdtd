"""Uniform Yee waveguide ports with a real, isotropic dielectric cross section."""
import numpy as np

from photfdtd import fdtd


def _forward(n, staggered):
    from scipy.sparse import diags
    diagonal = -np.ones(n)
    if staggered:
        # The low tangential E sample lies on the aperture edge. Fix it
        # to zero just like the ghost value beyond the last high cell.
        diagonal[0] = 0.
    return diags((diagonal, np.ones(n - 1)), (0, 1), format="csr")


def _polarized_pair(beta, first, second, i, preferred):
    """Resolve a degenerate eigenspace without mixing distinct modes."""
    group = np.abs(beta - beta[i]) <= abs(beta[i]) * 1e-10
    if group.sum() == 1:
        return first[i].real.copy(), second[i].real.copy()
    from scipy.linalg import orth
    fields = np.concatenate((first[group], second[group]), axis=1).T
    # ARPACK can choose complex conjugates for a double real root.
    basis = orth(np.column_stack((fields.real, fields.imag)), rcond=1e-9)
    target = np.split(basis, 2)[preferred]
    _, rotation = np.linalg.eigh(target.T @ target)
    return np.split(basis @ rotation[:, -1], 2)


def transverse_operator(au, av, eu, ev, ea, k, *, staggered=True, backwards=None):
    """Transverse Maxwell block operator and longitudinal reconstruction."""
    import scipy.sparse as sp
    cu, cv = (-au.T, -av.T) if backwards is None else backwards
    mu = sp.diags(eu, format="csr")
    mv = sp.diags(ev, format="csr") if staggered else mu
    inv = sp.diags(1. / ea, format="csr")
    du, dv = inv @ cu @ mu, inv @ cv @ mv
    operator = sp.bmat([
        [k*k*mu + cv @ av + au @ du, au @ dv - cv @ au],
        [av @ du - cu @ av, k*k*mv + cu @ au + av @ dv],
    ], format="csr")
    operator.eliminate_zeros()
    return operator, du, dv


def _light_line(eu, ev, ea, k, metrics=None):
    """Squared transverse cutoff, in grid units, including open slab channels.

    Bulk perimeter index is conservative except when it rejects every
    mode of a rib on a continuous slab. Recognize invariant parallel
    sidewalls and use the largest TE/TM propagation constant of their
    slab. Free ends on the two 1D difference operators relax the exterior
    boundary and give an upper bound. Keep the bulk rule for a uniform
    slab, cropped waveguide and nonuniform substrate edges.
    """
    edge = max(max(e[[0, -1]].max(), e[:, [0, -1]].max()) for e in (eu, ev, ea))
    normal = k*k*edge
    if min(eu.shape) < 5 or edge < max(e.max() for e in (eu, ev, ea)):
        return normal
    for axis,(t, v, a) in enumerate(((eu, ev, ea), (ev.T, eu.T, ea.T))):
        if not all(np.allclose(e[[1, -2, -1]],e[0],rtol=1.e-10,atol=0) and
                   np.allclose(e[:, [0, -1]],e[0, [0, -1]],rtol=1.e-10,atol=0)
                   for e in (t, v, a)):
            continue
        if not np.any(t > t[0]*(1+1e-10)) or t[0].max() <= max(t[0, 0], t[0, -1]):
            continue
        from scipy.linalg import eigh_tridiagonal
        n = t.shape[1]

        def largest(eps, weights, scale):
            # TE uses E parallel to the film. TM uses the symmetric
            # transform of H parallel to the film, with 1/εa between sites.
            diag = k*k*eps - scale*(np.r_[weights, 0.] + np.r_[0., weights])
            off = weights*np.sqrt(scale[1:]*scale[:-1])
            return eigh_tridiagonal(diag, off, eigvals_only=True, select="i",
                                    select_range=(n-1, n-1))[0]

        h,dual = metrics[1-axis] if metrics is not None else (np.ones(n),np.ones(n))
        te = largest(t[0], 1./h[:-1], 1./dual)
        tm = largest(v[0], 1./(a[0, 1:]*dual[1:]), v[0]/h)
        return max(te, tm, k*k*max(t[0, 0], t[0, -1]))
    return normal


def vector_mode(epsilon, dx, dt, wavelength, preferred, *, localized=None, metrics=None):
    """Return E, H in a right-handed (u, v, propagation) basis and 2 sin(β dx/2).

    Eliminate longitudinal fields using discrete Gauss's law. The derivative
    operators have separate transverse edges; no row wraps into the next.
    Outer field samples are zero, so the port must extend into the cladding.
    Accept either scalar cell values or (εu, εv, εa) at staggered Yee edges.
    """
    import scipy.sparse as sp
    from photfdtd.philsol.solve import solve

    eps = np.asarray(epsilon)
    staggered = eps.ndim == 3 and eps.shape[2] == 3
    if ((eps.ndim != 2 and not staggered) or min(eps.shape) < 3 or np.iscomplexobj(eps)
            or not np.isfinite(eps).all() or np.any(eps <= 0)):
        raise ValueError("要求无损二维截面 / A positive real-index cross section is required")
    eps = eps.astype(np.float64, copy=False)
    m, n = eps.shape[:2]
    eu, ev, ea = np.moveaxis(eps, -1, 0) if staggered else (eps, eps, eps)
    eu, ev, ea = eu.ravel(), ev.ravel(), ea.ravel()
    # Standalone FDE uses continuous propagation and physical frequency.
    # A source port instead matches the time/space dispersion of the grid.
    k = (2*np.pi*dx/wavelength if dt is None else
         2 * dx / (fdtd.c * dt) * np.sin(np.pi * fdtd.c * dt / wavelength))
    cutoff = _light_line(eu.reshape(m,n), ev.reshape(m,n), ea.reshape(m,n), k,metrics)
    if localized is not None:
        # A finite PCF window terminates in glass. Its defect mode is
        # selected by core localization, not the outer glass light line.
        cutoff = 0.
    if cutoff >= min(4., k*k * eps.max()):
        raise ValueError("请让模式面覆盖芯层和四侧包层 / Include the core and cladding on all sides")
    au = sp.kron(_forward(m, staggered), sp.eye(n), format="csr")
    av = sp.kron(sp.eye(m), _forward(n, staggered), format="csr")
    cu, cv = -au.T, -av.T
    if metrics is not None:
        # D+ is divided by the physical primal step; D- by the distance
        # between neighbouring cell centres. These are weighted adjoints.
        (hu,du0),(hv,dv0) = metrics
        au = sp.diags(np.repeat(1./hu,n)) @ au
        av = sp.diags(np.tile(1./hv,m)) @ av
        cu = sp.diags(np.repeat(1./du0,n)) @ cu
        cv = sp.diags(np.tile(1./dv0,m)) @ cv
        areas = (np.outer(hu,dv0).ravel(),np.outer(du0,hv).ravel())
    operator, du, dv = transverse_operator(au,av,eu,ev,ea,k,staggered=staggered,backwards=(cu,cv))
    seed = np.random.default_rng(217).standard_normal(2 * m * n)
    beta, first, second = solve(operator, k*np.sqrt(eps.max()) * 1.0001, seed,
                                neigs=min(8 if localized is None else 16, operator.shape[0]-2))
    for i in np.argsort(-beta.real):
        b = beta[i].real
        if abs(beta[i].imag) > 1e-9 or not cutoff < b*b < 4:
            continue
        if staggered:
            u, v = _polarized_pair(beta, first, second, i, preferred)
        else:
            u, v = first[i].real.copy(), second[i].real.copy()
        co, cross = (u, v) if preferred == 0 else (v, u)
        if metrics is None:
            dominant = co @ co > cross @ cross
        else:
            dominant = co @ (areas[preferred]*co) > cross @ (areas[1-preferred]*cross)
        if not dominant:
            continue
        scale = co[np.argmax(np.abs(co))]
        u /= scale
        v /= scale
        # exp(iωt-iβz), with each component evaluated at its Yee position.
        longitudinal = (du @ u + dv @ v) / b
        hu = (av @ longitudinal - b*v) / k
        hv = (b*u - au @ longitudinal) / k
        hz = (au @ v - av @ u) / k
        # Verify all three components of the original, uneliminated Ampere law.
        residual = np.stack((cv @ hz + b*hv - k*eu*u,
                             -b*hu - cu @ hz - k*ev*v,
                             cu @ hv - cv @ hu - k*ea*longitudinal))
        if np.linalg.norm(residual) > 1e-7 * k * np.linalg.norm(co):
            continue
        e = np.stack((u, v, -1j*longitudinal), -1).reshape(m, n, 3)
        h = np.stack((hu, hv, 1j*hz), -1).reshape(m, n, 3)
        if localized is not None:
            error = np.linalg.norm(residual) / (k * np.linalg.norm(co))
            if not localized(e, h, b, error):
                continue
        return e, h, b
    if localized is not None:
        raise ValueError("未找到满足约束的缺陷芯模，请查验网格及孔参数 / "
                         "No localized core mode. Check resolution and hole geometry")
    raise ValueError("无法提取指定主偏振的束缚导模 / No guided mode of the selected dominant polarization")


class _TangentialE(fdtd.PlaneSource):
    """Prescribe only the tangential electric field. Yee updates H and normal E."""
    def update_H(self):
        pass


def add_port(grid, region, axis, polarization, wavelength, options):
    """Apply both tangential electric components, exciting both directions."""
    from . import symmetry
    u, v = (axis + 1) % 3, (axis + 2) % 3
    segment = list(region)
    index = region[axis].start
    segment[axis] = slice(index-1, index+2)
    segment = tuple(segment)
    inverse = symmetry.inverse_region(grid,segment)
    if not isinstance(inverse, np.ndarray):
        inverse = inverse.detach().cpu().numpy()
    planes = inverse.transpose(u, v, axis, 3)
    if not np.allclose(planes, planes[:, :, 1:2], rtol=1.e-10 if getattr(grid, "_gui_conformal",False) else 0., atol=0):
        raise ValueError("在波导直段放置模式面，前中后三个截面必须相同 / "
                         "Place the mode plane on a uniform straight section")
    decay = getattr(grid, "_gui_decay", None)
    if decay is not None and (isinstance(decay, float) or bool((decay[segment] != 1.).any())):
        raise ValueError("矢量模式截面需无损 / The mode cross section must be lossless")
    if getattr(grid, "_gui_average", False):
        epsilon = 1. / np.take(planes[:, :, 1], (u, v, axis), axis=-1)
    else:
        epsilon = 1. / planes[:, :, 1, 0]
    metrics = None
    if hasattr(grid,"_gui_mesh_config"):
        metrics = tuple((grid.cell_widths[i][region[i]]/grid.grid_spacing,
                         grid.dual_widths[i][region[i]]/grid.grid_spacing) for i in (u,v))
    field, magnetic, b = vector_mode(epsilon, grid.grid_spacing, grid.time_step, wavelength,
                                     int(polarization == v),metrics=metrics)
    for i, component in enumerate((u, v)):
        aperture = list(symmetry.cropped(grid,region))
        profile = field[..., i].real[:, :, None].transpose(np.argsort([u, v, axis]))
        if hasattr(grid,"_gui_signs"):
            symmetry.verify_mode(grid,profile,component)
            # Tangential E on a mirror axis is located on cell boundaries.
            # The port solver sets its low ghost to zero. Hard-clamping
            # only that edge (the opposite ghost is outside the aperture)
            # would break parity. Drive the paired interior nodes only.
            for key in grid._gui_signs:
                a = "xyz".index(key)
                if a != component:
                    aperture[a] = slice(aperture[a].start+1, aperture[a].stop)
            profile = profile[tuple(slice(s.start-r.start,s.stop-r.start)
                                    for s,r in zip(aperture,region))]
        src = _TangentialE(**dict(options, polarization="xyz"[component]), waveform="plane")
        grid[tuple(aperture)] = src
        # The discrete FDE uses the requested frequency. Do not round a
        # continuous wave to an integer number of Yee steps per cycle.
        src.period = 1. / (src.frequency * grid.time_step)
        if not isinstance(src.profile, np.ndarray):
            profile = src.profile.new_tensor(profile)
        src.profile *= profile
    return field, magnetic, b
