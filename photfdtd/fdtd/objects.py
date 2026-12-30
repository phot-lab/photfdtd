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
        _materials.positive_min(permittivity, "permittivity")
        self.permittivity = bd.array(permittivity)
        if self.permittivity.ndim > 4 or (self.permittivity.ndim == 4
                                        and self.permittivity.shape[-1] not in (1, 3)):
            raise ValueError("Only scalar and diagonal permittivities are supported")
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
        grid._check_cfl(self.permittivity)
        if getattr(getattr(grid, "_symmetry", None), "media_ready", False):
            raise ValueError("Register all mirrored materials before the first time step")
        if self.grid is not None:
            raise ValueError("This object has already been registered")
        if self.name is not None and hasattr(grid, self.name):
            raise ValueError(f"The grid already has an attribute with name {self.name}")
        region = tuple(self._handle_slice(key, n) for key, n in zip((x, y, z), grid.shape))
        extent = tuple(s.stop - s.start for s in region)
        # Never change the existing rank or disable a previous loss term until
        # all three inputs are known to fit the exact destination.
        def check_shape(shape, target, label):
            if len(shape) > len(target) or any(a != 1 and a != b for a, b in
                                               zip(reversed(shape), reversed(target))):
                raise ValueError(f"{label} shape {tuple(shape)} cannot broadcast to {target}")

        for field in ("permittivity", "conductivity"):
            coefficient = getattr(self, field, None)
            if coefficient is not None:
                shape = tuple(coefficient.shape)
                check_shape(shape + (1,) if len(shape) == 3 else shape, extent + (3,), field)
        priority = 1 if self.priority is None else self.priority
        if np.isscalar(priority):
            if not np.isrealobj(priority) or not np.isfinite(priority):
                raise ValueError("Material priority must be real and finite")
        else:
            if isinstance(grid.E, np.ndarray):
                priority = np.asarray(priority)
                if not np.isrealobj(priority):
                    raise ValueError("Material priority must be real")
                priority = priority.astype(grid.E.real.dtype, copy=False)
            else:
                import torch
                priority = torch.as_tensor(priority, device=grid.E.device)
                if priority.is_complex():
                    raise ValueError("Material priority must be real")
                if priority.is_floating_point():
                    priority = priority.to(grid.E.real.dtype)
            check_shape(priority.shape, extent, "priority")
            if not (np.isfinite(float(priority.min())) and np.isfinite(float(priority.max()))):
                raise ValueError("Material priority must be finite")
        self.grid = grid
        self.x, self.y, self.z = region
        self.Nx, self.Ny, self.Nz = extent
        if self.permittivity.ndim == 3:
            self.permittivity = self.permittivity[..., None]
        if self.name is not None:
            setattr(grid, self.name, self)
        grid.objects.append(self)
        grid._refresh_planes = True
        occupied = grid._priority_view(region, priority)
        if grid._priority_mask is not None:
            # Preserve scalar comparisons against the original field dtype
            # even when Torch's default floating precision differs.
            if isinstance(priority, (float, np.floating)):
                if grid.E.element_size() == 4:
                    priority = float(np.float32(priority))
                else:
                    priority = float(priority)
            elif getattr(priority, "ndim", None) == 0 and hasattr(priority, "to"):
                priority = priority.to(dtype=grid.E.real.dtype)
        selected = priority > occupied
        if grid._losses:
            for obj in grid._losses:
                common = tuple((max(a.start, b.start), min(a.stop, b.stop))
                               for a, b in zip(region, obj.region))
                if all(lo < hi for lo, hi in common):
                    def relative(base):
                        return tuple(slice(lo - r.start, hi - r.start)
                                     for r, (lo, hi) in zip(base, common))
                    obj.absorption_factor[relative(obj.region)][selected[relative(region)]] = 0
        if isinstance(self, AbsorbingObject):
            self._active = selected
        if isinstance(occupied, np.ndarray):
            np.copyto(occupied, priority, where=selected, casting="unsafe")
        elif np.isscalar(priority):
            occupied.masked_fill_(selected, priority)
        else:
            import torch
            torch.where(selected, priority.to(occupied.dtype), occupied, out=occupied)
        if type(self) is Object and grid._material_ids is not None and getattr(grid.E, "is_cuda", False):
            import torch
            inverse = torch.ones_like(self.permittivity) / self.permittivity
            if _materials.assign(grid, region, selected, inverse):
                self._compact_inverse = inverse
                self.__dict__.pop("inverse_permittivity", None)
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

    def _handle_slice(self, s: ListOrSlice, max_index: int = None) -> slice:
        if isinstance(s, list):
            if len(s) == 1:
                if not -max_index <= s[0] < max_index:
                    raise IndexError("Object index outside the grid")
                pos = s[0] % max_index
                return slice(pos, pos + 1, None)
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
            if not 0 <= start < stop <= max_index:
                raise ValueError("Object must cover a nonempty region inside the grid")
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
            self, permittivity: Tensorlike, conductivity: Tensorlike, name: str = None,
            priority_matrix=None,
    ):
        """
        Args:
            permittivity: permittivity tensor
            conductivity: conductivity tensor (will introduce the loss)
            name: name of the object (will become available as attribute to the grid)
        """
        super().__init__(permittivity, name, priority_matrix=priority_matrix)
        self.conductivity = bd.array(conductivity)
        if not (float(self.conductivity.min()) >= 0 and np.isfinite(float(self.conductivity.max()))):
            raise ValueError("Conductivity must be finite and nonnegative in S/m")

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

        conductivity = self.conductivity
        if conductivity.ndim == 3:
            conductivity = conductivity[..., None]
        self.region = self.x, self.y, self.z
        self.absorption_factor = (0.5 * grid.time_step / const.eps0
                                  * self.inverse_permittivity * conductivity)
        self.absorption_factor *= self._active[..., None]
        del self._active
        grid._losses.append(self)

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
