""" The objects to place in the grid.

Objects define all the regions in the grid with a modified update equation,
such as for example regions with anisotropic permittivity etc.

Available Objects:
 - Object
 - AnisotropicObject

"""

## Imports
import numpy as np
from . import _materials

# typing
from .typing_ import Tensorlike, ListOrSlice

# relative
from .grid import Grid
from .backend import backend as bd
from . import constants as const


## Object
class Object:
    """ An object to place in the grid """

    def __init__(self, permittivity: Tensorlike, name: str = None, background_index: float = None,
                 priority_matrix=None):
        """
        Args:
            permittivity: permittivity tensor
            name: name of the object (will become available as attribute to the grid)
            background_index: added by Tao Jia 2023/12/25
            priority: priority matrix of the waveguide
        """
        self.grid = None
        self.name = name
        self.permittivity = bd.array(permittivity)
        self.background_index = background_index
        self.priority = priority_matrix

    def __getattr__(self, name):
        """Materialize writable component data only on explicit access."""
        if name == "inverse_permittivity" and "_compact_inverse" in self.__dict__:
            shape = (self.Nx, self.Ny, self.Nz, 3)
            if isinstance(self._compact_inverse, (np.ndarray, np.generic)):
                self.inverse_permittivity = np.broadcast_to(self._compact_inverse, shape).copy()
            else:
                self.inverse_permittivity = self._compact_inverse.expand(shape).clone()
            del self._compact_inverse
            return self.inverse_permittivity
        raise AttributeError(name)

    def _register_grid(
            self, grid: Grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ):
        """Register the object to the grid

        Args:
            grid: the grid to register the object into
            x: the x-location of the object in the grid
            y: the y-location of the object in the grid
            z: the z-location of the object in the grid
        """
        if self.name is not None:
            if not hasattr(grid, self.name):
                setattr(grid, self.name, self)
            else:
                print(f"The grid already has an attribute with name {self.name}")
                return

        self.grid = grid
        self.grid.objects.append(self)

        if self.permittivity.dtype is bd.complex:
            self.grid.promote_dtypes_to_complex()



        self.x = self._handle_slice(x, max_index=self.grid.Nx)
        self.y = self._handle_slice(y, max_index=self.grid.Ny)
        self.z = self._handle_slice(z, max_index=self.grid.Nz)

        self.Nx = abs(self.x.stop - self.x.start)
        self.Ny = abs(self.y.stop - self.y.start)
        self.Nz = abs(self.z.stop - self.z.start)

        # set the permittivity of the object
        if bd.is_array(self.permittivity) and len(self.permittivity.shape) == 3:
            self.permittivity = self.permittivity[:, :, :, None]
        region = self.x, self.y, self.z
        priority = 1 if self.priority is None else self.priority
        selected = priority > grid.priority[region]
        if type(self) is Object and grid._material_ids is not None and getattr(grid.E, "is_cuda", False):
            import torch
            inverse = torch.ones_like(self.permittivity) / self.permittivity
            if _materials.assign(grid, region, selected, inverse):
                self._compact_inverse = inverse
                self.__dict__.pop("inverse_permittivity", None)
                grid.priority[region] = selected
                return
        material = grid.inverse_permittivity[region]
        if type(self) is Object and isinstance(material, np.ndarray):
            # Retain the original input shape (scalar, isotropic or anisotropic).
            # The grid holds the full writable array used by both FDTD and FDE.
            one = np.ones((), dtype=self.permittivity.dtype)
            self._compact_inverse = np.divide(one, self.permittivity)
            self.__dict__.pop("inverse_permittivity", None)
            np.copyto(material, self._compact_inverse, where=selected[..., None], casting="unsafe")
        else:
            self.inverse_permittivity = (
                bd.ones((self.Nx, self.Ny, self.Nz, 3), dtype=self.permittivity.dtype)
                / self.permittivity
            )
            material[selected] = self.inverse_permittivity[selected]
        # Preserve the existing overlap rule, which stores the winning mask.
        grid.priority[region] = selected

    def _handle_slice(self, s: ListOrSlice, max_index: int = None) -> slice:
        if isinstance(s, list):
            if len(s) == 1:
                return slice(s[0], s[0] + 1, None)
            raise IndexError(
                "One can only use slices or single indices to index the grid for an Object"
            )
        if isinstance(s, slice):
            start, stop, step = s.start, s.stop, s.step
            if step is not None and step != 1:
                raise IndexError(
                    "Can only use slices with unit step to index the grid for an Object"
                )
            if start is None:
                start = 0
            if start < 0:
                start = max_index + start
            if stop is None:
                stop = max_index
            if stop < 0:
                stop = max_index + stop
            return slice(start, stop, None)
        raise ValueError("Invalid grid indexing used for object")

    def update_E(self, curl_H):
        """custom update equations for inside the object

        Args:
            curl_H: the curl of magnetic field in the grid.

        """
        loc = (self.x, self.y, self.z)

        self.grid.E[loc] = self.grid.E[loc] + (
                self.grid.courant_number * self.inverse_permittivity * curl_H[loc]
        )

    def update_H(self, curl_E):
        """custom update equations for inside the object

        Args:
            curl_E: the curl of electric field in the grid.

        """

    # def promote_dtypes_to_complex(self):
    #     self.E = self.E.astype(bd.complex)
    #     self.H = self.H.astype(bd.complex)

    def __repr__(self):
        return f"{self.__class__.__name__}(name={repr(self.name)})"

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


class AbsorbingObject(Object):
    """ An absorbing object takes conductivity into account """

    def __init__(
            self, permittivity: Tensorlike, conductivity: Tensorlike, name: str = None
    ):
        """
        Args:
            permittivity: permittivity tensor
            conductivity: conductivity tensor (will introduce the loss)
            name: name of the object (will become available as attribute to the grid)
        """
        super().__init__(permittivity, name)
        self.conductivity = bd.array(conductivity)

    def _register_grid(
            self, grid: Grid, x: slice = None, y: slice = None, z: slice = None
    ):
        """Register a grid to the object

        Args:
            grid: the grid to register the object into
            x: the x-location of the object in the grid
            y: the y-location of the object in the grid
            z: the z-location of the object in the grid
        """
        super()._register_grid(grid=grid, x=x, y=y, z=z)

        conductivity = bd.asarray(self.conductivity)
        while conductivity.ndim < self.inverse_permittivity.ndim:
            conductivity = conductivity[..., None]
        self.conductivity = bd.broadcast_to(
            conductivity, self.inverse_permittivity.shape
        )

        self.absorption_factor = (
                0.5
                * self.grid.courant_number
                * self.inverse_permittivity
                * self.conductivity
                * self.grid.grid_spacing
                * const.eta0
        )

    def update_E(self, curl_H):
        """custom update equations for inside the absorbing object

        Args:
            curl_H: the curl of magnetic field in the grid.

        """
        loc = (self.x, self.y, self.z)
        self.grid.E[loc] *= (1 - self.absorption_factor) / (1 + self.absorption_factor)
        self.grid.E[loc] += (
                self.grid.courant_number
                * self.inverse_permittivity
                * curl_H[loc]
                / (1 + self.absorption_factor)
        )

    def update_H(self, curl_E):
        """custom update equations for inside the absorbing object

        Args:
            curl_E: the curl of electric field in the grid.

        """


class AnisotropicObject(Object):
    """ An object with anisotropic permittivity tensor """

    def _register_grid(
            self, grid: Grid, x: slice = None, y: slice = None, z: slice = None
    ):
        """Register a grid to the object

        Args:
            grid: the grid to register the object into
            x: the x-location of the object in the grid
            y: the y-location of the object in the grid
            z: the z-location of the object in the grid
        """
        super()._register_grid(grid=grid, x=x, y=y, z=z)
        eye = bd.zeros((self.Nx * self.Ny * self.Nz, 3, 3))
        eye[:, range(3), range(3)] = 1.0
        self.inverse_permittivity = bd.reshape(
            bd.reshape(self.inverse_permittivity, (-1, 1, 3)) * eye,
            (self.Nx, self.Ny, self.Nz, 3, 3),
        )

    def update_E(self, curl_H):
        """custom update equations for inside the anisotropic object

        Args:
            curl_H: the curl of magnetic field in the grid.

        """
        loc = (self.x, self.y, self.z)
        self.grid.E[loc] += bd.reshape(
            self.grid.courant_number
            * bd.bmm(
                bd.reshape(self.inverse_permittivity, (-1, 3, 3)),
                bd.reshape(curl_H[loc], (-1, 3, 1)),
            ),
            (self.Nx, self.Ny, self.Nz, 3),
        )

    def update_H(self, curl_E):
        """custom update equations for inside the anisotropic object

        Args:
            curl_E: the curl of electric field in the grid.

        """
