"""Symmetric subcell coupling between the in-plane Yee electric edges.

The existing update handles the diagonal. This operator adds the two
off-diagonal products of the same inverse dielectric matrix against curl H.
There is no auxiliary D field and no differencing of two almost equal E's.
"""
import numpy as np

from ._materials import load_diagonal


_MAX_CELLS = 65536


class Coupling:
    """Unique destination rows with at most four transverse neighbours each."""

    def __init__(self, grid, edges, partner, weights):
        x, y = np.divmod(edges // 2, grid.Ny)
        axis = edges % 2
        center = edges // 2
        low = center - np.where(axis == 0, 1, grid.Ny)
        # A source row uses ∂y Hz for Dx and -∂x Hz for Dy.
        weights[axis == 0] *= -1. / grid.grid_spacing_x
        weights[axis == 1] *= 1. / grid.grid_spacing_y
        self.numpy = isinstance(grid.E, np.ndarray)
        if not self.numpy:
            import torch
            def place(value):
                return torch.as_tensor(value, device=grid.E.device, dtype=torch.int64).contiguous()
            x, y, axis, center, low, partner = map(place, (x,y,axis,center,low,partner))
            self.weights = torch.as_tensor(weights, device=grid.E.device, dtype=grid.E.dtype)
        else:
            self.weights = weights.astype(grid.E.dtype, copy=False)
        self.where = (x,y,0,axis)
        self.center = center
        self.low = low
        self.partner = partner

    def update(self, grid, scale):
        hz = grid.H[:,:,0,2].reshape(-1)
        delta = hz[self.center] - hz[self.low]
        product = self.weights * delta[self.partner]
        total = product.sum(axis=1) if self.numpy else product.sum(dim=1)
        grid.E[self.where] += scale * total


def load_coupled(grid, eps, tensors, *, pml, minimum):
    """Install a 2D lossless constitutive operator bounded by minimum I and I.

    Each Hz cell contributes four pairs, one at each corner. An E edge
    belongs to four such pairs. A sum of 1/4-weighted symmetric 2x2 blocks
    with spectra in [minimum, 1] has the same bounds. At an exterior face
    the missing terms remain diagonal. PML keeps its matched diagonal law.
    """
    nx, ny, nz = grid.shape
    if (grid.nonuniform or nz != 1 or eps.shape != (nx,ny,1,3) or tensors.shape != (nx,ny,4)
            or not 0 < minimum <= 1 or pml < 0 or not np.isfinite(tensors).all()):
        raise ValueError("Invalid XY interface tensors")
    region = (slice(None),)*3
    # Avoid reading a ghost H and never couple to an E in an absorbing layer.
    use = np.abs(tensors[...,2]) > 1.e-10
    margin = max(pml,1)
    use[:margin,:] = use[:,:margin] = False
    use[nx-pml-1:,:] = use[:,ny-pml-1:] = False
    stats = dict(tilted_cells=int(use.sum()), coupled_pairs=0, limited_pairs=0)
    if not use.any():
        load_diagonal(grid, [(region,eps)])
        return stats
    if use.sum() > _MAX_CELLS:
        raise ValueError("非对角界面超过 65,536 格，请改用对角近似 / "
                         "Over 65,536 coupled cells. Use the diagonal approximation.")
    i,j = np.nonzero(use)
    first,second,cross,_ = tensors[use].T
    # Check both spectral bounds without an eigen-solve or a dense matrix.
    lower = .5*(first+second-np.hypot(first-second,2*cross))
    upper = first+second-lower
    if lower.min() < minimum-1.e-12 or upper.max() > 1+1.e-12:
        raise ValueError("Inverse dielectric tensor outside the passive CFL bounds")
    base = (i*ny+j)*2
    keys = np.concatenate((base,base+2,base+1,base+2*ny+1))
    edges, rows = np.unique(keys, return_inverse=True)
    ex, ey = rows.reshape(2,2,-1)
    x,y = np.divmod(edges//2,ny)
    loc = (x,y,0,edges%2)
    original = 1. / eps[loc]
    partner = np.zeros((edges.size,4),dtype=np.int64)
    weights = np.zeros((edges.size,4))
    for r in range(2):
        for s in range(2):
            a,b = ex[r],ey[s]
            u,v = original[a],original[b]
            # Each of A - minimum I and I - A must have a nonnegative
            # determinant. Keep the staggered diagonal entries unchanged.
            bound = np.minimum((u-minimum)*(v-minimum),(1-u)*(1-v))
            limit = np.sqrt(np.maximum(bound,0.))
            value = np.clip(cross,-limit,limit)
            stats["coupled_pairs"] += int(np.count_nonzero(value))
            stats["limited_pairs"] += int(np.count_nonzero(value != cross))
            col = 2*r+s
            partner[a,col],partner[b,col] = b,a
            weights[a,col] = weights[b,col] = .25*value
    load_diagonal(grid, [(region,eps)])
    if stats["coupled_pairs"]:
        grid._coupling = Coupling(grid, edges, partner, weights)
    return stats
