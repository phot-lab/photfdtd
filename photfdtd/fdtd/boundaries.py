""" Boundaries for the FDTD Grid.

Available Boundaries:

 - PeriodicBoundary
 - PML

"""
## Imports

# typing
from .typing_ import Tensorlike, ListOrSlice, IntOrSlice
from . import constants as const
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
        self.grid = grid
        self.grid.boundaries.append(self)
        self.x = self._handle_slice(x)
        self.y = self._handle_slice(y)
        self.z = self._handle_slice(z)

        #Put into unique_name_check function?
        if self.name is not None:
            if not hasattr(grid, self.name):
                setattr(grid, self.name, self)
            else:
                raise ValueError(
                    f"The grid already has an attribute with name {self.name}"
                )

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
        super()._register_grid(grid=grid, x=x, y=y, z=z)

        if self.x == 0 or self.x == -1:
            self.__class__ = _PeriodicBoundaryX  # subclass of PeriodicBoundary
            if hasattr(grid, "_xlow_boundary") or hasattr(grid, "_xhigh_boundary"):
                raise AttributeError("grid already has an xlow/xhigh boundary!")
            setattr(grid, "_xlow_boundary", self)
            setattr(grid, "_xhigh_boundary", self)
        elif self.y == 0 or self.y == -1:
            self.__class__ = _PeriodicBoundaryY  # subclass of PeriodicBoundary
            if hasattr(grid, "_ylow_boundary") or hasattr(grid, "_yhigh_boundary"):
                raise AttributeError("grid already has an ylow/yhigh boundary!")
            setattr(grid, "_ylow_boundary", self)
            setattr(grid, "_yhigh_boundary", self)
        elif self.z == 0 or self.z == -1:
            self.__class__ = _PeriodicBoundaryZ  # subclass of PeriodicBoundary
            if hasattr(grid, "_zlow_boundary") or hasattr(grid, "_zhigh_boundary"):
                raise AttributeError("grid already has an zlow/zhigh boundary!")
            setattr(grid, "_zlow_boundary", self)
            setattr(grid, "_zhigh_boundary", self)
        else:
            raise IndexError(
                "A periodic boundary should be placed at the boundary of the "
                "grid using a single index (either 0 or -1)"
            )


# Periodic Boundaries in the X-direction
class _PeriodicBoundaryX(PeriodicBoundary):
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

        self.a = a

    def _sigma(self, vect: Tensorlike):
        """ create a cubicly increasing profile for the conductivity """
        return 40 * vect ** 3 / (self.thickness + 1) ** 4

    def _register_grid(
        self, grid: Grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ):

        super()._register_grid(grid=grid, x=x, y=y, z=z)

        if (
            (self.x.start is None or self.x.start == 0)
            and (self.x.stop is not None)
            and (self.x.stop > 0)
        ):
            self.__class__ = _PMLXlow
            if hasattr(grid, "_xlow_boundary"):
                raise AttributeError("grid already has an xlow boundary!")
            setattr(grid, "_xlow_boundary", self)
            self._calculate_parameters(thickness=self.x.stop)
        elif (
            (self.x.start is not None) and (self.x.stop is None) and (self.x.start < 0)
        ):
            self.__class__ = _PMLXhigh
            if hasattr(grid, "_xhigh_boundary"):
                raise AttributeError("grid already has an xhigh boundary!")
            setattr(grid, "_xhigh_boundary", self)
            self._calculate_parameters(thickness=-self.x.start)
        elif (
            (self.y.start is None or self.y.start == 0)
            and (self.y.stop is not None)
            and (self.y.stop > 0)
        ):
            self.__class__ = _PMLYlow
            if hasattr(grid, "_ylow_boundary"):
                raise AttributeError("grid already has an ylow boundary!")
            setattr(grid, "_ylow_boundary", self)
            self._calculate_parameters(thickness=self.y.stop)
        elif (
            (self.y.start is not None) and (self.y.stop is None) and (self.y.start < 0)
        ):
            self.__class__ = _PMLYhigh
            if hasattr(grid, "_yhigh_boundary"):
                raise AttributeError("grid already has an yhigh boundary!")
            setattr(grid, "_yhigh_boundary", self)
            self._calculate_parameters(thickness=-self.y.start)
        elif (
            (self.z.start is None or self.z.start == 0)
            and (self.z.stop is not None)
            and (self.z.stop > 0)
        ):
            self.__class__ = _PMLZlow
            if hasattr(grid, "_zlow_boundary"):
                raise AttributeError("grid already has an zlow boundary!")
            setattr(grid, "_zlow_boundary", self)
            self._calculate_parameters(thickness=self.z.stop)
        elif (
            (self.z.start is not None) and (self.z.stop is None) and (self.z.start < 0)
        ):
            self.__class__ = _PMLZhigh
            if hasattr(grid, "_zhigh_boundary"):
                raise AttributeError("grid already has an zhigh boundary!")
            setattr(grid, "_zhigh_boundary", self)
            self._calculate_parameters(thickness=-self.z.start)
        else:
            raise IndexError(
                "not a valid slice for a PML. Make sure the slice is at the border of the PML"
            )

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
        mirror = getattr(self.grid, "_symmetry", None)
        if mirror and self.axis in mirror.pec:
            # A PEC-terminated pair uses an unstretched E plane at each
            # interior interface. The high face lacks a backward H neighbour
            # there in the local stencil, so both interfaces use sigma_E = 0.
            self._sigmaE[0 if self.high else -1] = 0
        self._bE, self._cE = self._coefficients(self._sigmaE)
        self._bH, self._cH = self._coefficients(self._sigmaH)

        # For a single face c is zero along both tangents. Only the two
        # normal derivatives survive in curl. Store their signed contributions
        # directly in cyclic order (u, v), independently for overlapping faces.
        self._phi_E = bd.zeros((*self.shape, 2), dtype=self.grid.E.dtype)
        self._phi_H = bd.zeros((*self.shape, 2), dtype=self.grid.H.dtype)

    def _coefficients(self, sigma):
        decay = bd.exp(-(sigma / self.k + self.a) * self.grid.courant_number)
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
        field = field[self.loc]
        upper = self._section(1, None)
        lower = self._section(None, -1)
        target = upper if electric else lower
        spacing = (self.grid.grid_spacing_x, self.grid.grid_spacing_y,
                   self.grid.grid_spacing_z)[self.axis]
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
        # Preserve the original use of inverse permittivity for both fields.
        material = self.grid.inverse_permittivity[self.loc]
        local = field[self.loc]
        for index, component in enumerate(self._tangents):
            local[..., component] += scale * material[..., component] * phi[..., index]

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
    # Doesn't return anything, unlike other .boundaries functions - is that breaking the API?
    # There might be a more straightforward numpy slicing solution...
    # maybe with
    # raw = bd.pad(raw, [(pcb.pml_cells, pcb.pml_cells), (pcb.pml_cells, pcb.pml_cells),
    #    (pcb.pml_cells, pcb.pml_cells)], mode='constant') and then indexing the grid by that?

    if(grid.Nx < border_cells*2 or grid.Ny < border_cells*2 or grid.Nz < border_cells*2):
        raise IndexError("PML border_cells larger than domain!")

    #overly-complicated slicing doesn't overlap,
    #haven't checked if that's important

    #top and bottom
    grid[:, : ,0:border_cells] = PML()
    grid[:, : ,-border_cells:] = PML()

    #left and right
    grid[0:border_cells, :, border_cells:-border_cells] = PML()
    grid[-border_cells:, :, border_cells:-border_cells] = PML()

    #front and back
    grid[border_cells:-border_cells, 0:border_cells, border_cells:-border_cells] = PML()
    grid[border_cells:-border_cells, -border_cells:, border_cells:-border_cells] = PML()
