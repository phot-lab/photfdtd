""" Boundaries for the FDTD Grid.

Available Boundaries:

 - PeriodicBoundary
 - PML

"""
## Imports

# typing
from .typing_ import Tensorlike, ListOrSlice, IntOrSlice
from . import constants as const
import math
# relative
from .grid import Grid
from .backend import backend as bd

## Boundary Conditions [base class]
class Boundary:
    """ an FDTD Boundary [base class] """

    def __init__(self, name: str = None):
        """ Create a boundary

        Args:
            name: name of the boundary
        """
        self.grid = None  # will be registered later
        self.name = name

    def _register_grid(
        self, grid: Grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ):
        """ Register a grid to the boundary

        Args:
            grid: the grid to register the boundary to
            x: the x-location of the boundary
            y: the y-location of the boundary
            z: the z-location of the boundary

        Note:
            This is a helper method. To register the boundary to the grid,
            index the grid and assign to it:
            grid[0,:,:] = Boundary(name="boundary_name")
        """
        if self.grid is not None:
            raise ValueError("This boundary has already been registered")
        if self.name is not None and hasattr(grid, self.name):
            raise ValueError(f"The grid already has an attribute with name {self.name}")
        self.x, self.y, self.z = (self._handle_slice(key) for key in (x, y, z))
        self.grid = grid
        grid._open_axes = None
        grid._faces_prepared = False
        grid.boundaries.append(self)
        if self.name is not None:
            setattr(grid, self.name, self)

    def _attach(self, grid, region, cls, names, width=None):
        """Validate both faces and prepare histories before publishing a wall."""
        for name in names:
            if hasattr(grid, name) or name == self.name:
                raise AttributeError(f"grid already has a boundary at {name}")
        if self.grid is not None:
            raise ValueError("This boundary has already been registered")
        saved, original = vars(self).copy(), type(self)
        self.__class__ = cls
        try:
            if width is not None:
                self.grid = grid
                self._calculate_parameters(thickness=width)
                self.grid = None
            Boundary._register_grid(self, grid, *region)
        except Exception:
            self.__class__ = original
            vars(self).clear()
            vars(self).update(saved)
            raise
        for name in names:
            setattr(grid, name, self)

    def _handle_slice(self, s: ListOrSlice) -> IntOrSlice:
        if isinstance(s, list):
            if len(s) > 1:
                raise ValueError(
                    "Use slices or single numbers to index the grid for a boundary"
                )
            return s[0]
        if isinstance(s, slice):
            if (
                s.start is not None
                and s.stop is not None
                and (s.start == s.stop or abs(s.start - s.stop) == 1)
            ):
                return s.start
            return s
        raise ValueError("Invalid grid indexing used for boundary")

    def update_phi_E(self, dx=None, dy=None, dz=None):
        """ Update convolution [phi_E]

        Note:
            this method is called *before* the electric field is updated
        """

    def update_phi_H(self, dx=None, dy=None, dz=None):
        """ Update convolution [phi_H]

        Note:
            this method is called *before* the magnetic field is updated
        """

    def update_E(self):
        """ Update electric field of the grid

        Note:
            this method is called *after* the grid fields are updated
        """

    def update_H(self):
        """ Update magnetic field of the grid

        Note:
            this method is called *after* the grid fields are updated
        """

    def promote_dtypes_to_complex(self):
        """Stateless boundaries have no history to convert."""

    def __repr__(self):
        return f"PML(name={repr(self.name)})"

    def __str__(self):
        s = "    " + repr(self) + "\n"

        def _handle_slice(s):
            return (
                str(s)
                .replace("slice(", "")
                .replace(")", "")
                .replace(", ", ":")
                .replace("None", "")
            )

        x = _handle_slice(self.x)
        y = _handle_slice(self.y)
        z = _handle_slice(self.z)
        s += f"        @ x={x}, y={y}, z={z}".replace(":,", ",")
        if s[-1] == ":":
            s = s[:-1]
        return s + "\n"


## Periodic Boundaries
class PeriodicBoundary(Boundary):
    """ An FDTD Periodic Boundary

    Note:
        Registering a periodic boundary to the grid will change the periodic
        boundary in one of its subclasses: ``_PeriodicBoundaryX``,
        ``_PeriodicBoundaryY`` or ``_PeriodicBoundaryY``, depending on the
        position in the grid.
    """

    def _register_grid(
        self, grid: Grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ):
        region = x, y, z
        axes = []
        for axis, (key, n) in enumerate(zip(region, grid.shape)):
            if isinstance(key, slice) and key.indices(n) == (0, n, 1):
                continue
            if n <= 1 or self._handle_slice(key) not in (0, -1, n - 1):
                raise IndexError("Use an outer active face for a periodic boundary")
            axes.append(axis)
        if len(axes) != 1:
            raise IndexError("A periodic boundary must specify one complete face")
        axis = axes[0]
        if grid.nonuniform:
            grid.local_spacing(axis,0,grid.shape[axis])
        names = [f"_{'xyz'[axis]}{side}_boundary" for side in ("low", "high")]
        cls = (_PeriodicBoundaryX, _PeriodicBoundaryY, _PeriodicBoundaryZ)[axis]
        self._attach(grid, region, cls, names)


# Periodic Boundaries in the X-direction
class _PeriodicBoundaryX(PeriodicBoundary):
    axis = 0
    def update_E(self):
        """ Update electric field such that periodic boundary conditions in the
        X-direction apply """
        self.grid.E[0, :, :, :] = self.grid.E[-1, :, :, :]

    def update_H(self):
        """ Update magnetic field such that periodic boundary conditions in the
        X-directions apply """
        self.grid.H[-1, :, :, :] = self.grid.H[0, :, :, :]


# Periodic Boundaries in the Y-direction
class _PeriodicBoundaryY(PeriodicBoundary):
    axis = 1
    def update_E(self):
        """ Update electric field such that periodic boundary conditions in the
        Y-direction apply """
        self.grid.E[:, 0, :, :] = self.grid.E[:, -1, :, :]

    def update_H(self):
        """ Update magnetic field such that periodic boundary conditions in the
        Y-direction apply """
        self.grid.H[:, -1, :, :] = self.grid.H[:, 0, :, :]


# Periodic Boundaries in the Z-direction
class _PeriodicBoundaryZ(PeriodicBoundary):
    axis = 2
    def update_E(self):
        """ Update electric field such that periodic boundary conditions in the
        Z-direction apply """
        self.grid.E[:, :, 0, :] = self.grid.E[:, :, -1, :]

    def update_H(self):
        """ Update magnetic field such that periodic boundary conditions in the
        Z-direction apply """
        self.grid.H[:, :, -1, :] = self.grid.H[:, :, 0, :]


## Perfectly Matched Layer (PML)


class PML(Boundary):
    """ A perfectly matched layer (PML)

    a PML is an impedence-matched area at the boundary of the grid for which
    all fields incident perpendicular to the area are absorbed without
    reflection.

    Note:
        Registering a PML to the grid will monkeypatch the PML to become one of
        its subclasses: ``_PMLXlow``, ``_PMLYlow`` or ``_PMLZlow``,
        ``_PMLXhigh``, ``_PMLYhigh``, ``_PMLZhigh`` depending on the position
        in the grid.
    """

    def __init__(self, a: float = 1e-8, name: str = None):
        """ Perfectly Matched Layer

        Args:
            a: stability parameter
            name: name of the PML
        """
        super().__init__(name=name)

        # TODO: to make this a PML parameter, the *normal* curl equations need to be updated
        self.k = 1.0
        self.thickness = 0

        if not math.isfinite(a) or a <= 0:
            raise ValueError("PML damping parameter a must be finite and positive")
        self.a = a

    def _sigma(self, vect: Tensorlike):
        """ create a cubicly increasing profile for the conductivity """
        return 40 * vect ** 3 / (self.thickness + 1) ** 4

    def _register_grid(
        self, grid: Grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ):

        region = x, y, z
        faces = []
        for axis, (key, n) in enumerate(zip(region, grid.shape)):
            if not isinstance(key, slice) or key.step not in (None, 1):
                raise ValueError("PML requires contiguous boundary slices")
            start, stop, _ = key.indices(n)
            if (start, stop) == (0, n):
                continue
            if start >= stop or (start != 0 and stop != n):
                raise ValueError("PML slice must start or end at the grid edge")
            faces.append((axis, stop == n, stop - start))
        if len(faces) != 1:
            raise ValueError("PML must cover one complete outer face")
        axis, high, width = faces[0]
        low_name, high_name = (f"_{'xyz'[axis]}{side}_boundary" for side in ("low", "high"))
        name, other = (high_name, low_name) if high else (low_name, high_name)
        opposite = getattr(grid, other, None)
        if width < 2 or width + getattr(opposite, "thickness", 0) >= grid.shape[axis]:
            raise ValueError("PML needs at least two layers and must leave an interior cell")
        n = grid.shape[axis]
        self._spacing = grid.local_spacing(axis,n-width-1 if high else 0,n if high else width+1)
        cls = ((_PMLXlow, _PMLXhigh), (_PMLYlow, _PMLYhigh), (_PMLZlow, _PMLZhigh))[axis][high]
        self._attach(grid, region, cls, [name], width)

    def _handle_slice(self, s: ListOrSlice) -> slice:
        if isinstance(s, list):
            raise ValueError("One can only use slices to index the grid for a PML")
        if isinstance(s, slice):
            return s
        raise ValueError("Invalid grid indexing used for boundary")

    def _calculate_parameters(self, thickness: int = 10):
        """ Calculate the parameters for the PML

        Args:
            thickness=10: The thickness of the PML. The thickness can be specified as
                integer [gridpoints] or as float [meters].
        """

        self.thickness = thickness

        region = self._section(-thickness, None) if self.high else self._section(None, thickness)
        self.loc = region + (slice(None),)
        self.locx, self.locy, self.locz = (region + (i,) for i in range(3))
        self.shape = tuple(self.grid.E[self.loc].shape[:3])

        # Conductivity varies only along the normal. The last H plane has
        # zero conductivity on both sides because of the Yee half-cell offset.
        self._sigmaE = bd.zeros((thickness,))
        self._sigmaH = bd.zeros((thickness,))
        if self.high:
            self._sigmaE[:] = self._sigma(bd.arange(0.5, thickness + 0.5, 1.0))
            self._sigmaH[:-1] = self._sigma(bd.arange(1.0, thickness, 1.0))
        else:
            self._sigmaE[:] = self._sigma(bd.arange(thickness - 0.5, -0.5, -1.0))
            self._sigmaH[:-1] = self._sigma(bd.arange(thickness - 1.0, 0, -1.0))
        self._set_coefficients()

        # For a single face c is zero along both tangents. Only the two
        # normal derivatives survive in curl. Store their signed contributions
        # directly in cyclic order (u, v), independently for overlapping faces.
        self._phi_E = bd.zeros((*self.shape, 2), dtype=self.grid.E.dtype)
        self._phi_H = bd.zeros((*self.shape, 2), dtype=self.grid.H.dtype)

    def _set_coefficients(self):
        self._bE, self._cE = self._coefficients(self._sigmaE)
        self._bH, self._cH = self._coefficients(self._sigmaH)

    def _coefficients(self, sigma):
        step = getattr(self,"_spacing",getattr(self.grid,"grid_spacing_"+"xyz"[self.axis]))
        factor = const.c * self.grid.time_step / step
        decay = bd.exp(-(sigma / self.k + self.a) * factor)
        weight = (decay - 1.0) * sigma / (sigma * self.k + self.a * self.k ** 2)
        return decay, weight

    def _section(self, start, stop):
        region = [slice(None)] * 3
        region[self.axis] = slice(start, stop)
        return tuple(region)

    @property
    def _tangents(self):
        return (self.axis + 1) % 3, (self.axis + 2) % 3

    def _profile(self, values):
        shape = [1, 1, 1]
        shape[self.axis] = self.thickness
        return values.reshape(tuple(shape))

    def _update_phi(self, field, phi, decay, weight, electric):
        upper = self._section(1, None)
        lower = self._section(None, -1)
        target = upper if electric else lower
        if electric and self.high:
            # A backward difference at the high-side entrance uses the
            # neighbour immediately outside the local PML allocation.
            field = field[self._section(-self.thickness - 1, None)]
            target = self._section(None, None)
        else:
            field = field[self.loc]
        spacing = getattr(self,"_spacing",getattr(self.grid,"grid_spacing_"+"xyz"[self.axis]))
        u, v = self._tangents
        phi *= self._profile(decay)[..., None]
        coeff = self._profile(weight)[target]
        phi[target + (0,)] -= (field[upper + (v,)] - field[lower + (v,)]) * coeff / spacing
        phi[target + (1,)] += (field[upper + (u,)] - field[lower + (u,)]) * coeff / spacing

    def update_phi_E(self, dx=None, dy=None, dz=None):
        self._update_phi(self.grid.H, self._phi_E, self._bE, self._cE, electric=True)

    def update_phi_H(self, dx=None, dy=None, dz=None):
        self._update_phi(self.grid.E, self._phi_H, self._bH, self._cH, electric=False)

    def _apply_phi(self, field, phi, scale):
        # A split derivative always uses the coefficient of its parent curl.
        if field is self.grid.H:
            material = self.grid._inverse_permeability
        else:
            material = self.grid.inverse_permittivity
        scalar = material.shape == (1,)
        if not scalar:
            material = material[self.loc]
        local = field[self.loc]
        for index, component in enumerate(self._tangents):
            coefficient = material[0] if scalar else material[..., component]
            local[..., component] += scale * coefficient * phi[..., index]

    def update_E(self):
        self._apply_phi(self.grid.E, self._phi_E, const.c * self.grid.time_step)

    def update_H(self):
        self._apply_phi(self.grid.H, self._phi_H, -const.c * self.grid.time_step)

    def promote_dtypes_to_complex(self):
        self._phi_E = bd.astype(self._phi_E, bd.complex)
        self._phi_H = bd.astype(self._phi_H, bd.complex)

    def __getattr__(self, name):
        """Reconstruct legacy diagnostic arrays only when explicitly read."""
        if name in ("sigmaE", "sigmaH", "bE", "bH", "cE", "cH"):
            values = getattr(self, "_" + name)
            profile = self._profile(values)
            data = bd.zeros((*profile.shape, 3), dtype=values.dtype)
            if name.startswith("b"):
                data[...] = bd.exp(-self.a * self.grid.courant_number * bd.ones((1,)))
            data[..., self.axis] = profile
            return bd.broadcast_to(data, (*self.shape, 3))
        if name in ("phi_E", "phi_H"):
            phi = getattr(self, "_" + name)
            data = bd.zeros((*self.shape, 3), dtype=phi.dtype)
            for index, component in enumerate(self._tangents):
                data[..., component] = phi[..., index]
            return data
        if name in ("psi_Ex", "psi_Ey", "psi_Ez", "psi_Hx", "psi_Hy", "psi_Hz"):
            phi = getattr(self, "_phi_" + name[4])
            component = "xyz".index(name[5])
            data = bd.zeros((*self.shape, 3), dtype=phi.dtype)
            u, v = self._tangents
            if component == u:
                data[..., self.axis] = -phi[..., 0]
            elif component == v:
                data[..., self.axis] = phi[..., 1]
            return data
        raise AttributeError(name)

    def __setstate__(self, state):
        """Convert saved dense PML states without resetting their history."""
        if "phi_E" in state:
            import numpy as np

            normal = [0, 0, 0]
            normal[self.axis] = slice(None)
            for name in ("sigmaE", "sigmaH", "bE", "bH", "cE", "cH"):
                values = state.pop(name)[tuple(normal) + (self.axis,)]
                state["_" + name] = values.clone() if hasattr(values, "clone") else values.copy()
            u, v = self._tangents
            for field in ("E", "H"):
                phi = state.pop("phi_" + field)
                stack = np.stack if isinstance(phi, np.ndarray) else bd.stack
                state["_phi_" + field] = stack((phi[..., u], phi[..., v]), -1)
                for component in "xyz":
                    state.pop("psi_" + field + component)
        self.__dict__.update(state)


class _PMLXlow(PML):
    axis = 0
    high = False


class _PMLXhigh(PML):
    axis = 0
    high = True


class _PMLYlow(PML):
    axis = 1
    high = False


class _PMLYhigh(PML):
    axis = 1
    high = True


class _PMLZlow(PML):
    axis = 2
    high = False


class _PMLZhigh(PML):
    axis = 2
    high = True


def DomainBorderPML(grid, border_cells=5):
    '''
    Some problem setups require a layer of PML all the way around the problem.
    This is a convenience function to add such a layer to an existing grid.
    Caution: Alters grid in-place.
    '''
    active = [i for i, n in enumerate(grid.shape) if n > 1]
    if not isinstance(border_cells, int) or border_cells < 2:
        raise ValueError("PML needs at least two layers")
    if any(grid.shape[i] <= 2 * border_cells for i in active):
        raise IndexError("PML must leave an interior cell")
    if any(hasattr(grid, f"_{'xyz'[i]}{side}_boundary")
           for i in active for side in ("low", "high")):
        raise ValueError("A boundary already occupies a requested PML face")
    # Each normal derivative owns a separate memory variable at corners.
    for axis in active:
        for side in (slice(None, border_cells), slice(-border_cells, None)):
            region = [slice(None)] * 3
            region[axis] = side
            grid[tuple(region)] = PML()
