""" The FDTD Grid

The grid is the core of the FDTD Library. It is where everything comes
together and where the biggest part of the calculations are done.

"""

## Imports

# standard library
import os
import warnings
from os import path, makedirs, chdir, remove
from subprocess import check_call, CalledProcessError
from glob import glob
from datetime import datetime

# 3rd party
from tqdm import tqdm
import numpy as np
from numpy import savez, sqrt

# typing
from .typing_ import Tuple, Number, Tensorlike

# relative
from .backend import backend as bd
from . import _cpu, _cuda, _materials, mesh
from . import constants as const
from .conversions import *

# plot
# import matplotlib
# Note: Use 'Agg' backend for matplotlib to avoid the need for a display (useful for servers)
# To display in jupyter, comment out the following line
# matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation


## Functions


## FDTD Grid Class
class Grid:
    """The FDTD Grid

    The grid is the core of the FDTD Library. It is where everything comes
    together and where the biggest part of the calculations are done.

    """

    from .visualization import plot_structure
    nonuniform = False

    def __init__(
            self,
            shape: Tuple[Number, Number, Number],
            grid_spacing: float = 155e-9,
            grid_spacing_x: float = None,
            grid_spacing_y: float = None,
            grid_spacing_z: float = None,
            permittivity: float = 1.0,
            permeability: float = 1.0,
            courant_number: float = None,
            folder: str = None,
            cell_widths=None,
    ):
        """
        Args:
            shape: shape of the FDTD grid.
            grid_spacing: distance between the grid cells.
            cell_widths: optional three sequences in metres, one width
                per primal cell. None entries retain scalar axis spacing.
                Use an integer shape with this argument.
            permittivity: the relative permittivity of the background.
            permeability: the relative permeability of the background.
            courant_number: defaults to 0.99 / sqrt(number of active axes).
                The resulting time step must be strictly below the material
                CFL limit, including both permittivity and permeability.
        """
        # save the grid spacing
        # Currently self.grid_spacing
        self._matched_pml = True
        self._losses = []
        self._periodic = []
        self._open_axes = None
        self.grid_spacing = float(grid_spacing)
        if grid_spacing_x is None:
            self.grid_spacing_x = self.grid_spacing
        else:
            self.grid_spacing_x = grid_spacing_x
        if grid_spacing_y is None:
            self.grid_spacing_y = self.grid_spacing
        else:
            self.grid_spacing_y = grid_spacing_y
        if grid_spacing_z is None:
            self.grid_spacing_z = self.grid_spacing
        else:
            self.grid_spacing_z = grid_spacing_z
        spacing = (self.grid_spacing_x, self.grid_spacing_y, self.grid_spacing_z)
        if not all(np.isfinite(d) and d > 0 for d in spacing):
            raise ValueError("Grid spacings must be positive finite lengths")
        # save grid shape as integers
        if cell_widths is not None and any(not isinstance(n,(int,np.integer)) for n in shape):
            raise ValueError("cell_widths requires integer grid dimensions")
        self.Nx, self.Ny, self.Nz = self._handle_tuple(shape)

        # dimension of the simulation:
        self.D = int(self.Nx > 1) + int(self.Ny > 1) + int(self.Nz > 1)
        if self.D == 0 or min(self.shape) <= 0:
            raise ValueError("A Yee grid requires positive dimensions and an active axis")
        mesh.initialize(self,cell_widths)

        # courant number of the simulation (optimal value)
        max_courant_number = float(self.D) ** (-0.5)
        if courant_number is None:
            # slight stability factor added
            self.courant_number = 0.99 * max_courant_number
        elif not 0 < courant_number <= max_courant_number:
            raise ValueError(
                f"Invalid courant_number {courant_number} for "
                f"a {self.D}D simulation"
            )
        else:
            self.courant_number = float(courant_number)

        self._cfl = 0.99 if courant_number is None else self.courant_number / max_courant_number
        self._min_mu = _materials.positive_min(permeability, "permeability")
        self._check_cfl(permittivity)
        self.background_index = (np.asarray(permittivity) if isinstance(permittivity, (tuple, list))
                                 else permittivity) ** 0.5
        self.time_step = self._cfl / (const.c * sqrt(
            int(self.Nx > 1) / self.grid_spacing_x ** 2
            + int(self.Ny > 1) / self.grid_spacing_y ** 2
            + int(self.Nz > 1) / self.grid_spacing_z ** 2
        ))
        if not np.isfinite(self.time_step) or self.time_step <= 0:
            raise ValueError("Unrepresentable time step")
        # save electric and magnetic field
        if (os.environ.get("PHOTFDTD_CUDA_LAYOUT") == "soa"
                and bd.__class__.__name__ == "TorchCudaBackend"):
            self.E = bd.zeros((3, *self.shape)).movedim(0, -1)
            self.H = bd.zeros((3, *self.shape)).movedim(0, -1)
        else:
            self.E = bd.zeros((*self.shape, 3))
            self.H = bd.zeros((*self.shape, 3))

        mesh.metrics(self)
        # save the inverse of the relative permittiviy and the relative permeability
        # these tensors can be anisotropic!

        if bd.is_array(permittivity) and len(permittivity.shape) == 3:
            permittivity = permittivity[:, :, :, None]
        self._material_ids = self._material_table = None
        self._inverse_permittivity = None
        if not _materials.initialize(self, permittivity):
            self._inverse_permittivity = bd.ones(self.E.shape, dtype=bd.float)
            self._inverse_permittivity /= bd.array(permittivity, dtype=bd.float)

        if bd.is_array(permeability) and len(permeability.shape) == 3:
            permeability = permeability[:, :, :, None]
        # Uniform media only need one magnetic coefficient until the caller
        # requests a writable array. The stepper broadcasts it directly.
        mu_shape = (1,) if isinstance(permeability, Number) else self.H.shape
        self._inverse_permeability = bd.ones(mu_shape, dtype=bd.float)
        self._inverse_permeability /= bd.array(permeability, dtype=bd.float)

        # Keep common ranks compact, expanding only for fractional or large ranks.
        self._priority = None if getattr(self.E, "is_cuda", False) else bd.zeros(self.shape)
        self._priority_mask = self._priority_region = None

        # save current time index
        self.time_steps_passed = 0

        # dictionary containing the sources:
        self.sources = []

        # dictionary containing the boundaries
        self.boundaries = []

        # dictionary containing the detectors
        self.detectors = []

        # dictionary containing the objects in the grid
        self.objects = []

        # folder path to store the simulation
        self.folder = os.fspath(folder) if folder is not None else None
        self.animate = False

    def __setstate__(self, state):
        """Read grids saved before lazy materialization of uniform media."""
        state.setdefault("_material_ids", None)
        state.setdefault("_material_table", None)
        if "inverse_permittivity" in state:
            state["_inverse_permittivity"] = state.pop("inverse_permittivity")
        if "inverse_permeability" in state:
            state["_inverse_permeability"] = state.pop("inverse_permeability")
        if "priority" in state:
            state["_priority"] = state.pop("priority")
            state["_priority_mask"] = state["_priority_region"] = None
        from .boundaries import PML
        historical = "_matched_pml" not in state and "_pml_model" not in state
        old_model = state.pop("_pml_model", state.pop("pml_model", None))
        if "_matched_pml" not in state:
            has_pml = any(isinstance(b, PML) for b in state.get("boundaries", ()))
            state["_matched_pml"] = not has_pml or (not historical and old_model == "matched")
        if not state["_matched_pml"]:
            # Keep the exact saved fields and histories for inspection only.
            warnings.warn(self._pml_read_only, RuntimeWarning, stacklevel=2)
        elif historical:
            warnings.warn("Resuming historical Yee boundary and material state. "
                          "Rebuild the model to apply corrected physics.", RuntimeWarning)
            state["_open_axes"] = 0
            state["_periodic"] = []
            for src in state.get("sources", ()):
                if getattr(src, "pulse_type", None) == "gaussian":
                    src.pulse_length /= sqrt(2)
                    src.phase_shift = 0.
        state.setdefault("_losses", [])
        state.setdefault("_periodic", [])
        state.setdefault("_open_axes", None)
        state.setdefault("_cfl", 0.99)
        state.setdefault("_min_mu", 1.0)
        self.__dict__.update(state)

    def _check_cfl(self, epsilon):
        lower = _materials.positive_min(epsilon, "permittivity")
        # Equality gives a defective double root (-1) for the shortest
        # periodic Yee wave. Leave room for rounding the stored coefficients.
        eps = np.finfo(np.float32 if "float32" in str(bd.float) else np.float64).eps
        if lower * self._min_mu <= self._cfl ** 2 * (1 + 8 * eps):
            raise ValueError("The time step must be strictly below the material CFL limit. "
                             "Reduce courant_number")

    # Reject obsolete assignments instead of silently attaching an unused option.
    pml_model = property(doc="PML selection was removed. All new grids use matched PML.")
    _pml_read_only = ("旧版 PML 状态只读。请从几何参数重新建模并从零开始计算。 / "
                      "Historical PML state is read-only. Rebuild from geometry and start a fresh run.")

    def _priority_view(self, region, rank=1):
        """Keep rank 0/1 in a bitmask, integer ranks up to 255 in bytes."""
        if self._priority is not None or not getattr(self.E, "is_cuda", False):
            return self.priority[region]
        import torch
        if self._priority_mask is None:
            # A single waveguide can occupy a tiny fraction of a large domain.
            self._priority_region = region
            self._priority_mask = self.E.new_zeros(self.E[region].shape[:3], dtype=torch.bool)
        if self._priority_mask.dtype in (torch.bool, torch.uint8):
            if torch.is_tensor(rank):
                small = not rank.is_floating_point() and int(rank.min()) >= 0 and int(rank.max()) <= 255
                binary = rank.dtype == torch.bool
            else:
                small = 0 <= rank <= 255 and rank == int(rank)
                binary = rank in (0, 1)
            if not small:
                self._priority_mask = self._priority_mask.to(self.E.real.dtype)
            elif not binary and self._priority_mask.dtype == torch.bool:
                self._priority_mask = self._priority_mask.to(torch.uint8)
        if self._priority_region == region:
            return self._priority_mask
        if self._priority_region is not None:
            # Promote once, never reallocate for subsequent overlapping media.
            full = self._priority_mask.new_zeros(self.shape)
            full[self._priority_region] = self._priority_mask
            self._priority_mask, self._priority_region = full, None
        return self._priority_mask[region]

    @property
    def priority(self):
        """Public reads expose the original dense, mutable floating-point array."""
        if self._priority is None:
            if isinstance(self.E, np.ndarray):
                full = np.zeros(self.shape, dtype=self.E.real.dtype)
            else:
                full = self.E.real.new_zeros(self.shape)
            if self._priority_mask is not None:
                full[self._priority_region or ...] = self._priority_mask
            self.priority = full
        return self._priority

    @priority.setter
    def priority(self, value):
        self._priority = value
        self._priority_mask = self._priority_region = None

    def inverse_permittivity_region(self, index):
        """Read spatial slices without expanding an entire CUDA material map."""
        if self._material_ids is not None:
            ids = self._material_ids
            if ids.shape != self.shape:
                ids = (np.broadcast_to(ids, self.shape) if isinstance(ids, np.ndarray)
                       else ids.expand(self.shape))
            return _materials.expand(ids[index], self._material_table)
        return self._inverse_permittivity[index]

    def minimum_inverse_permittivity(self):
        if self._material_ids is not None:
            return _materials.minimum(self._material_ids, self._material_table)
        return self._inverse_permittivity.min()

    @property
    def inverse_permittivity(self):
        """Public writes require a persistent, independently writable tensor."""
        if self._material_ids is not None:
            self.inverse_permittivity = self.inverse_permittivity_region(...)
        return self._inverse_permittivity

    @inverse_permittivity.setter
    def inverse_permittivity(self, value):
        self._inverse_permittivity = value
        self._material_ids = self._material_table = None
        self._refresh_planes = True

    @property
    def inverse_permeability(self):
        """Writable per-component magnetic coefficients, expanded on demand."""
        value = self._inverse_permeability
        if getattr(value, "shape", None) == (1,):
            shape = self.shape + (3,)
            if hasattr(value, "expand"):
                self._inverse_permeability = value.expand(shape).clone()
            else:
                self._inverse_permeability = value.repeat(self.Nx * self.Ny * self.Nz * 3).reshape(shape)
        return self._inverse_permeability

    @inverse_permeability.setter
    def inverse_permeability(self, value):
        self._inverse_permeability = value
        self._refresh_planes = True

    def coordinates(self,axis,component=None):
        """Return edges (N+1), or N Yee coordinates for Ex…Hz, in metres."""
        if isinstance(axis,str):
            axis = "xyz".index(axis)
        if axis not in (0,1,2):
            raise ValueError("Expected axis x, y or z")
        if hasattr(self,"cell_edges"):
            line = self.cell_edges[axis]
        else:
            line = np.arange(self.shape[axis]+1)*getattr(self,"grid_spacing_"+"xyz"[axis])
        if component is None:
            return line
        if component not in ("Ex","Ey","Ez","Hx","Hy","Hz"):
            raise ValueError("Expected Ex, Ey, Ez, Hx, Hy or Hz")
        if self.shape[axis]==1:
            return line[:1]
        half = ("xyz"[axis]==component[1]) == (component[0]=="E")
        return .5*(line[:-1]+line[1:]) if half else line[:-1]

    def index_at(self,axis,position,component=None):
        """Nearest boundary or component sample at a physical coordinate in metres."""
        values = self.coordinates(axis,component)
        end = self.coordinates(axis)[-1]
        if not np.isfinite(position) or not -end*1.e-12<=position<=end*(1+1.e-12):
            raise ValueError("Position outside the grid")
        return int(np.searchsorted((values[1:]+values[:-1])*.5,position,side="right"))

    def local_spacing(self,axis,start,stop):
        """Return a uniform interval's width in metres or reject a graded span."""
        if isinstance(axis,str):
            axis = "xyz".index(axis)
        if axis not in (0,1,2) or not 0<=start<stop<=self.shape[axis]:
            raise ValueError("Local spacing interval is outside the grid")
        if not self.nonuniform:
            return getattr(self,"grid_spacing_"+"xyz"[axis])
        h = self.cell_widths[axis][start:stop]
        if np.any(abs(h-h[0]) > 1.e-12*h[0]):
            raise ValueError("该截面或 PML 需保持等距 / A uniform interval is required on axis "+ "xyz"[axis])
        return float(h[0])

    def _handle_distance(self, distance: Number, axis: "x") -> int:
        """transform a distance to an integer number of gridpoints"""
        if axis not in ("x", "y", "z"):
            raise ValueError("Expected x, y or z")
        if isinstance(distance, (int, np.integer)):
            return int(distance)
        if self.nonuniform:
            edges = self.cell_edges["xyz".index(axis)]
            d = float(distance)
            pos = d if d >= 0 else edges[-1]+d
            return self.index_at(axis,pos)
        cells = float(distance) / getattr(self, "grid_spacing_" + axis)
        return int(cells + (0.5 if cells >= 0 else -0.5))

    def curl_E(self, E: Tensorlike) -> Tensorlike:
        """Transforms an E-type field into an H-type field by performing a curl
        operation

        Args:
            E: Electric field to take the curl of (E-type field located on the
               edges of the grid cell [integer gridpoints])

        Returns:
            The curl of E (H-type field located on the faces of the grid [half-integer grid points])
        du∇ × E[m, n, p]
        """
        curl = bd.zeros(E.shape, dtype=E.dtype)

        curl[:, :-1, :, 0] += (E[:, 1:, :, 2] - E[:, :-1, :, 2])
        curl[:, :, :-1, 0] -= (E[:, :, 1:, 1] - E[:, :, :-1, 1])

        curl[:, :, :-1, 1] += (E[:, :, 1:, 0] - E[:, :, :-1, 0])
        curl[:-1, :, :, 1] -= (E[1:, :, :, 2] - E[:-1, :, :, 2])

        curl[:-1, :, :, 2] += (E[1:, :, :, 1] - E[:-1, :, :, 1])
        curl[:, :-1, :, 2] -= (E[:, 1:, :, 0] - E[:, :-1, :, 0])

        return curl

    def curl_E_with_nonuniform_grid(self, E: Tensorlike) -> Tensorlike:
        """Transforms an E-type field into an H-type field by performing a curl
        operation

        Args:
            E: Electric field to take the curl of (E-type field located on the
               edges of the grid cell [integer gridpoints])

        Returns:
            The curl of E (H-type field located on the faces of the grid [half-integer grid points])
        ∇ × E[m, n, p]
        """
        if self.nonuniform:
            return mesh.curl(self,E,False)
        curl = bd.zeros(E.shape, dtype=E.dtype)

        curl[:, :-1, :, 0] += (E[:, 1:, :, 2] - E[:, :-1, :, 2]) / self.grid_spacing_y
        curl[:, :, :-1, 0] -= (E[:, :, 1:, 1] - E[:, :, :-1, 1]) / self.grid_spacing_z

        curl[:, :, :-1, 1] += (E[:, :, 1:, 0] - E[:, :, :-1, 0]) / self.grid_spacing_z
        curl[:-1, :, :, 1] -= (E[1:, :, :, 2] - E[:-1, :, :, 2]) / self.grid_spacing_x

        curl[:-1, :, :, 2] += (E[1:, :, :, 1] - E[:-1, :, :, 1]) / self.grid_spacing_x
        curl[:, :-1, :, 2] -= (E[:, 1:, :, 0] - E[:, :-1, :, 0]) / self.grid_spacing_y

        return curl

    def curl_H(self, H: Tensorlike) -> Tensorlike:
        """Transforms an H-type field into an E-type field by performing a curl
        operation

        Args:
            H: Magnetic field to take the curl of (H-type field located on half-integer grid points)

        Returns:
            The curl of H (E-type field located on the edges of the grid [integer grid points])
        du∇ × H[m, n, p]
        """
        curl = bd.zeros(H.shape, dtype=H.dtype)

        curl[:, 1:, :, 0] += (H[:, 1:, :, 2] - H[:, :-1, :, 2])
        curl[:, :, 1:, 0] -= (H[:, :, 1:, 1] - H[:, :, :-1, 1])

        curl[:, :, 1:, 1] += (H[:, :, 1:, 0] - H[:, :, :-1, 0])
        curl[1:, :, :, 1] -= (H[1:, :, :, 2] - H[:-1, :, :, 2])

        curl[1:, :, :, 2] += (H[1:, :, :, 1] - H[:-1, :, :, 1])
        curl[:, 1:, :, 2] -= (H[:, 1:, :, 0] - H[:, :-1, :, 0])

        return curl

    def curl_H_with_nonuniform_grid(self, H: Tensorlike) -> Tensorlike:
        """Transforms an H-type field into an E-type field by performing a curl
        operation

        Args:
            H: Magnetic field to take the curl of (H-type field located on half-integer grid points)

        Returns:
            The curl of H (E-type field located on the edges of the grid [integer grid points])
        ∇ × H[m, n, p]
        """
        if self.nonuniform:
            return mesh.curl(self,H,True)
        curl = bd.zeros(H.shape, dtype=H.dtype)

        curl[:, 1:, :, 0] += (H[:, 1:, :, 2] - H[:, :-1, :, 2]) / self.grid_spacing_y
        curl[:, :, 1:, 0] -= (H[:, :, 1:, 1] - H[:, :, :-1, 1]) / self.grid_spacing_z

        curl[:, :, 1:, 1] += (H[:, :, 1:, 0] - H[:, :, :-1, 0]) / self.grid_spacing_z
        curl[1:, :, :, 1] -= (H[1:, :, :, 2] - H[:-1, :, :, 2]) / self.grid_spacing_x

        curl[1:, :, :, 2] += (H[1:, :, :, 1] - H[:-1, :, :, 1]) / self.grid_spacing_x
        curl[:, 1:, :, 2] -= (H[:, 1:, :, 0] - H[:, :-1, :, 0]) / self.grid_spacing_y

        return curl

    def _handle_time(self, time: Number) -> int:
        """transform a time value to an integer number of timesteps"""
        if not isinstance(time, int):
            return int(float(time) / self.time_step + 0.5)
        return time

    def _handle_tuple(
            self, shape: Tuple[Number, Number, Number]
    ) -> Tuple[int, int, int]:
        """validate the grid shape and transform to a length-3 tuple of ints"""
        if len(shape) != 3:
            raise ValueError(
                f"invalid grid shape {shape}\n"
                f"grid shape should be a 3D tuple containing floats or ints"
            )
        x, y, z = shape
        x = self._handle_distance(x, "x")
        y = self._handle_distance(y, "y")
        z = self._handle_distance(z, "z")
        return x, y, z

    def _handle_slice(self, s: slice, axis: "x") -> slice:
        """validate the slice and transform possibly float values to ints"""
        start = (
            s.start
            if not isinstance(s.start, float)
            else self._handle_distance(s.start, axis)
        )
        stop = (
            s.stop if not isinstance(s.stop, float) else self._handle_distance(s.stop, axis)
        )
        if self.nonuniform and isinstance(s.step,float):
            raise ValueError("Use integer slice strides on nonuniform grids")
        step = (
            s.step if not isinstance(s.step, float) else self._handle_distance(s.step, axis)
        )
        return slice(start, stop, step)

    def _handle_single_key(self, key, axis="x"):
        """transform a single index key to a slice or list"""
        try:
            len(key)
            return [self._handle_distance(k, axis) for k in key]
        except TypeError:
            if isinstance(key, slice):
                return self._handle_slice(key, axis)
            else:
                return [self._handle_distance(key, axis)]
        return key

    @property
    def x(self) -> int:
        """get the number of grid cells in the x-direction"""
        return float(self.cell_edges[0][-1]) if self.nonuniform else self.Nx * self.grid_spacing_x

    @property
    def y(self) -> int:
        """get the number of grid cells in the y-direction"""
        return float(self.cell_edges[1][-1]) if self.nonuniform else self.Ny * self.grid_spacing_y

    @property
    def z(self) -> int:
        """get the number of grid cells in the y-direction"""
        return float(self.cell_edges[2][-1]) if self.nonuniform else self.Nz * self.grid_spacing_z

    @property
    def shape(self) -> Tuple[int, int, int]:
        """get the shape of the FDTD grid"""
        return (self.Nx, self.Ny, self.Nz)

    @property
    def time_passed(self) -> float:
        """get the total time passed"""
        return self.time_steps_passed * self.time_step

    def run(self, total_time: Number = None, progress_bar: bool = True, interval: int = 100):
        """run an FDTD simulation.

        Args:
            total_time: the total time for the simulation to run.
            progress_bar: choose to show a progress bar during simulation
            interval: the interval at which to save frames for animation.
                If animate is True, the frames will be saved every `interval`
                time steps.

        """
        if not self._matched_pml:
            raise RuntimeError(self._pml_read_only)
        if isinstance(total_time, float):
            total_time /= self.time_step
        self.total_time = int(total_time)
        time = range(0, self.total_time, 1)
        if progress_bar:
            time = tqdm(time)
        if self.animate:
            if os.path.exists(self.folder + "/frames"):
                for file_name in os.listdir(self.folder + "/frames"):
                    os.remove(self.folder + "/frames/" + file_name)
            else:
                os.makedirs(self.folder + "/frames")
            self.folder_frames = self.folder + "/frames"
        for det in self.detectors:
            initialize = getattr(det, "__init_h5file__", None)
            if initialize is not None:
                initialize()
        for _ in time:
            self.step(interval=interval)

    def step(self, interval=100):
        """do a single FDTD step by first updating the electric field and then
        updating the magnetic field
        Args:
            interval: the interval at which to save frames for animation.
                If animate is True, the frames will be saved every `interval`
                time steps.
        """
        if not self._matched_pml:
            raise RuntimeError(self._pml_read_only)
        if not self.time_steps_passed:
            self._prepare_faces()
        if not (getattr(self.E, "is_cuda", False)
                and not hasattr(self, "_coupling")
                and _cuda.slab_step(self, scale=const.c * self.time_step)):
            self.update_E()
            self.update_H()
        if self.animate and self.time_steps_passed % interval == 0:
            self.save_frame()
        self.time_steps_passed += 1

    def save_frame(self, axis="y", axis_index=0):
        # TODO: for 3d simulation
        """save frames for animation"""

        if "self._Epol" not in locals():
            self._Epol = 'xyz'.index(self.sources[0].polarization)
        if "self.max_abs" not in locals():
            # self.max_abs = 1
            self.max_abs = bd.max(simE_to_worldE(bd.abs(self.E[:, :, :, self._Epol])))

        fig, ax = plt.subplots()
        if self.Nx == 1:
            axis = "x"
        elif self.Ny == 1:
            axis = "y"
        elif self.Nz == 1:
            axis = "z"
        else:
            # 3d仿真，自动绘制grid中心面上的场分布。3D simulation, plot the field distribution on the center plane of the grid.
            axis_index = int(self.E.shape[letter_to_number(axis)] / 2)

        # 添加张量到numpy转换的辅助函数
        def tensor_to_numpy(data):
            """Convert tensor to numpy array for matplotlib"""
            if hasattr(data, 'cpu'):  # PyTorch tensor
                return data.cpu().numpy()
            elif hasattr(data, 'numpy'):  # numpy array or other
                return data.numpy() if hasattr(data, 'numpy') else data
            else:
                return data

        if axis == "x":
            im = ax.imshow(simE_to_worldE(tensor_to_numpy(bd.transpose(self.E[axis_index, :, :, self._Epol]))), cmap="RdBu", interpolation="nearest", aspect="auto",
                           origin="lower", vmin=-self.max_abs, vmax=self.max_abs)
            ax.set_xlabel("y")
            ax.set_ylabel("z")
        elif axis == "y":
            im = ax.imshow(simE_to_worldE(tensor_to_numpy(bd.transpose(self.E[:, axis_index, :, self._Epol]))), cmap="RdBu", interpolation="nearest", aspect="auto",
                           origin="lower", vmin=-self.max_abs, vmax=self.max_abs)
            ax.set_xlabel("x")
            ax.set_ylabel("z")
        elif axis == "z":
            im = ax.imshow(simE_to_worldE(tensor_to_numpy(bd.transpose(self.E[:, :, axis_index, self._Epol]))), cmap="RdBu", interpolation="nearest", aspect="auto",
                           origin="lower", vmin=-self.max_abs, vmax=self.max_abs)
            ax.set_xlabel("x")
            ax.set_ylabel("y")

        cbar = plt.colorbar(im)
        cbar.set_label(f"E{number_to_letter(self._Epol)} V/m")
        plt.title(f"{self.time_steps_passed} time steps")
        plt.savefig(f"{self.folder_frames}/E_{self.time_steps_passed}.png")
        plt.close(fig)  # 自动关闭图形

    def _prepare_faces(self):
        """Project arbitrary initial data onto the staggered outer constraints.

        At a low PML face the normal backward derivative is absent. Keep
        tangential E and normal H at zero there (PEC). At a high face the
        forward derivative is absent, hence the dual PMC condition. Each
        pair stays zero under the transverse curls with interior sources.
        """
        if self.nonuniform and hasattr(self, "_symmetry"):
            raise ValueError("Mirror reduction requires per-axis uniform spacing")
        if getattr(self, "_faces_prepared", False):
            return
        from .boundaries import PML
        for face in self.boundaries:
            if not isinstance(face, PML):
                continue
            a, i = face.axis, -1 if face.high else 0
            tangential, normal = (self.H, self.E) if face.high else (self.E, self.H)
            normal.swapaxes(0, a)[i, ..., a] = 0
            for c in ((a + 1) % 3, (a + 2) % 3):
                tangential.swapaxes(0, a)[i, ..., c] = 0
        for face in self._periodic:
            face.update_E()
            face.update_H()
        self._faces_prepared = True

    def _edge_mask(self):
        """Bare axes close with zero tangential H below and E above the grid.

        This completes the missing one-sided Yee differences as an adjoint
        pair. PML, explicit PEC and periodic faces own their own termination.
        """
        if self._open_axes is None:
            mirror = getattr(self, "_symmetry", None)
            self._open_axes = sum(
                1 << (axis + shift)
                for axis, size in enumerate(self.shape)
                if size > 1 and (not mirror or axis not in mirror.pec)
                for side, shift in (("low", 0), ("high", 3))
                if not hasattr(self, f"_{'xyz'[axis]}{side}_boundary")
            )
        return self._open_axes

    def _close_edges(self, electric, scale):
        mask = (self._edge_mask() >> (0 if electric else 3)) & 7
        if not mask:
            return
        dest, src = (self.E, self.H) if electric else (self.H, self.E)
        inverse = self.inverse_permittivity if electric else self._inverse_permeability
        for axis in range(3):
            if not mask & (1 << axis):
                continue
            edge = 0 if electric else -1
            target, field = dest.swapaxes(axis, 0)[edge], src.swapaxes(axis, 0)[edge]
            material = None if inverse.shape == (1,) else inverse.swapaxes(axis, 0)[edge]
            u, v = (axis + 1) % 3, (axis + 2) % 3
            step = (float(self.cell_widths[axis][edge]) if self.nonuniform else
                    getattr(self, "grid_spacing_" + "xyz"[axis]))
            for c, other, sign in ((u, v, -1), (v, u, 1)):
                coefficient = inverse[0] if material is None else material[..., c]
                target[..., c] += sign * scale * coefficient * (field[..., other] / step)

    def update_E(self):
        """update the electric field by using the curl of the magnetic field"""
        if not self._matched_pml:
            raise RuntimeError(self._pml_read_only)
        if not self.time_steps_passed:
            self._prepare_faces()
        if hasattr(self, "_symmetry"):
            self._symmetry.prepare_media(self)
        # Pair plane fields against the final medium before changing E, H
        # or any PML history. Re-check at reset and after material assignment.
        if not self.time_steps_passed or getattr(self, "_refresh_planes", False):
            for source in self.sources:
                if hasattr(source, "_e_gain"):
                    source._pair()
            self._refresh_planes = False
        scale = const.c * self.time_step
        # Save only lossy subdomains. The same centered conductivity update
        # scales the bulk curl and all overlapping PML contributions.
        before = [(obj, obj.absorption_factor * self.E[obj.region]) for obj in self._losses]
        cuda = _cuda.update(self, electric=True, scale=scale)
        if not (cuda or _cpu.update(self, electric=True, scale=scale)):
            for boundary in self.boundaries:
                boundary.update_phi_E(dx=self.grid_spacing_x, dy=self.grid_spacing_y, dz=self.grid_spacing_z)
            curl = self.curl_H_with_nonuniform_grid(self.H)
            curl *= scale * self.inverse_permittivity
            self.E += curl
            for boundary in self.boundaries:
                boundary.update_E()

        if not cuda:
            self._close_edges(True, scale)
        if not cuda and hasattr(self, "_coupling"):
            self._coupling.update(self, scale)
        for obj, old in before:
            values = self.E[obj.region]
            values -= old
            values /= 1 + obj.absorption_factor

        # add sources to grid:
        for src in self.sources:
            src.update_E()
        for face in self._periodic:
            face.update_E()
        if hasattr(self, "_symmetry"):
            self._symmetry.apply(self.E, electric=True)

        # detect electric field
        for det in self.detectors:
            det.detect_E()

    def update_H(self):
        """update the magnetic field by using the curl of the electric field"""
        if not self._matched_pml:
            raise RuntimeError(self._pml_read_only)
        if not self.time_steps_passed:
            self._prepare_faces()
        if hasattr(self, "_symmetry"):
            self._symmetry.prepare_media(self)
        scale = const.c * self.time_step
        cuda = _cuda.update(self, electric=False, scale=scale)
        if not (cuda or _cpu.update(self, electric=False, scale=scale)):
            for boundary in self.boundaries:
                boundary.update_phi_H(dx=self.grid_spacing_x, dy=self.grid_spacing_y, dz=self.grid_spacing_z)
            curl = self.curl_E_with_nonuniform_grid(self.E)
            curl *= scale * self._inverse_permeability
            self.H -= curl
            for boundary in self.boundaries:
                boundary.update_H()

        if not cuda:
            self._close_edges(False, scale)
        # add sources to grid:
        for src in self.sources:
            src.update_H()
        for face in self._periodic:
            face.update_H()
        if hasattr(self, "_symmetry"):
            self._symmetry.apply(self.H, electric=False)

        # detect electric field
        for det in self.detectors:
            det.detect_H()

    def reset(self):
        """Start a new run with the same geometry and no residual fields."""
        if not self._matched_pml:
            raise RuntimeError(self._pml_read_only)
        self._faces_prepared = False
        self.H[...] = 0
        self.E[...] = 0
        self.time_steps_passed = 0
        for face in self.boundaries:
            if hasattr(face, "_phi_E"):
                face._phi_E[...] = 0
                face._phi_H[...] = 0
        for item in self.sources + self.detectors:
            for key in ("E", "H", "I", "source_voltage", "input_voltage"):
                values = getattr(item, key, None)
                if isinstance(values, list):
                    values.clear()
        for detector in self.detectors:
            for key in ("_target", "_run_end"):
                if hasattr(detector, key):
                    delattr(detector, key)

    def add_source(self, name, source):
        """add a source to the grid"""
        source._register_grid(self)
        self.sources[name] = source
        # if not hasattr(self, "source_profile"):
        #     self.source_profile = {}
        # self.source_profile += {name: bd.empty((3))}

    def add_boundary(self, name, boundary):
        """add a boundary to the grid"""
        boundary._register_grid(self)
        self.boundaries[name] = boundary

    def add_detector(self, name, detector):
        """add a detector to the grid"""
        detector._register_grid(self)
        self.detectors[name] = detector

    def add_object(self, name, obj):
        """add an object to the grid"""
        obj._register_grid(self)
        self.objects[name] = obj

    def promote_dtypes_to_complex(self):
        self.E = self.E.astype(bd.complex)
        self.H = self.H.astype(bd.complex)
        [boundary.promote_dtypes_to_complex() for boundary in self.boundaries]

    def __setitem__(self, key, attr):
        if not isinstance(key, tuple):
            x, y, z = key, slice(None), slice(None)
        elif len(key) == 1:
            x, y, z = key[0], slice(None), slice(None)
        elif len(key) == 2:
            x, y, z = key[0], key[1], slice(None)
        elif len(key) == 3:
            x, y, z = key
        else:
            raise KeyError("maximum number of indices for the grid is 3")

        x = self._handle_single_key(x, "x")
        y = self._handle_single_key(y, "y")
        z = self._handle_single_key(z, "z")
        if hasattr(self, "_symmetry") and hasattr(attr, "polarization"):
            self._symmetry.validate_source((x, y, z), attr.polarization)
        attr._register_grid(grid=self, x=x, y=y, z=z)
        if type(attr).__name__.startswith("_PeriodicBoundary"):
            self._periodic.append(attr)
            for source in self.sources:
                self._periodic_source(source, attr.axis)
        elif hasattr(attr, "update_E") and hasattr(attr, "polarization"):
            for boundary in self._periodic:
                self._periodic_source(attr, boundary.axis)

    def _periodic_source(self, source, axis):
        """E[0] is a ghost of E[-1]; excite the independent sample once."""
        key = "xyz"[axis]
        locations = getattr(source, key, None)
        n = self.shape[axis]
        if isinstance(locations, (int, np.integer)) and locations % n == 0:
            setattr(source, key, n - 1)
        elif isinstance(locations, list) and 0 in locations:
            # A line may cross the periodic seam obliquely. Only omit the
            # ghost copy if its *same transverse site* is explicitly driven.
            points = list(zip(source.x, source.y, source.z))
            copies = set(points)
            mapped = [n - 1 if point[axis] == 0 and
                      point[:axis] + (n - 1,) + point[axis+1:] not in copies
                      else point[axis] for point in points]
            setattr(source, key, mapped)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(shape=({self.Nx},{self.Ny},{self.Nz}), "
            f"grid_spacing_x={self.grid_spacing_x:.2e}, grid_spacing_y={self.grid_spacing_y:.2e}, "
            f"grid_spacing_z={self.grid_spacing_z:.2e}, courant_number={self.courant_number:.2f})"
        )

    def __str__(self):
        """string representation of the grid

        lists all the components and their locations in the grid.
        """
        s = repr(self) + "\n"
        if self.sources:
            s = s + "\nsources:\n"
            for src in self.sources:
                s += str(src)
        if self.detectors:
            s = s + "\ndetectors:\n"
            for det in self.detectors:
                s += str(det)
        if self.boundaries:
            s = s + "\nboundaries:\n"
            for bnd in self.boundaries:
                s += str(bnd)
        if self.objects:
            s = s + "\nobjects:\n"
            for obj in self.objects:
                s += str(obj)
        return s

    def save_simulation(self, sim_name=None):
        """
        Creates a folder and initializes environment to store simulation or related details.
        saveSimulation() needs to be run before running any function that stores data (generate_video(), save_data()).

        Parameters:-
            (optional) sim_name (string): Preferred name for simulation
        """
        full_sim_name = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        if sim_name is not None:
            if any(char in sim_name for char in ("/", "\\", "\x00")):
                raise ValueError("sim_name must be a name, not a path. Set folder on Grid.")
            full_sim_name = full_sim_name + " (" + sim_name + ")"
        if self.folder is None or self.folder == getattr(self, "_auto_output", None):
            from .._paths import new_output_dir
            self.folder = self._auto_output = new_output_dir(
                "fdtd_output" if not sim_name else f"fdtd_output_{sim_name}")
        else:
            makedirs(self.folder, exist_ok=True)
        self.full_sim_name = full_sim_name
        return self.folder

    def generate_video(self, delete_frames=False):
        """Compiles frames into a video

        These framed should be saved through ``fdtd.Grid.visualize(save=True)`` while having ``fdtd.Grid.save_simulation()`` enabled.

        Args:
            delete_frames (optional, bool): delete stored frames after conversion to video.

        Returns:
            the filename of the generated video.

        Note:
            this function requires ``ffmpeg`` to be available in your path.
        """
        print(f"self.folder is {self.folder}")
        frame_folder = path.join(self.folder, "frames")
        if frame_folder is None:
            raise Exception(
                "Save location not initialized. Please read about 'fdtd.Grid.saveSimulation()' or try running 'grid.saveSimulation()'."
            )
        cwd = path.abspath(os.getcwd())
        chdir(frame_folder)
        try:
            check_call(
                [
                    "ffmpeg",
                    "-y",
                    "-framerate",
                    "8",
                    "-i",
                    "file%04d.png",
                    "-r",
                    "30",
                    "-pix_fmt",
                    "yuv420p",
                    "fdtd_sim_video_" + self.full_sim_name + ".mp4",
                ]
            )
        except (FileNotFoundError, CalledProcessError):
            raise CalledProcessError(
                "Error when calling ffmpeg. Is ffmpeg installed and available in your path?"
            )
        if delete_frames:  # delete frames
            for file_name in glob("*.png"):
                remove(file_name)
        video_path = path.abspath(
            path.join(frame_folder, f"fdtd_sim_video_{self.full_sim_name}.mp4")
        )
        chdir(cwd)
        return video_path

    def save_data(self):
        """
        Saves readings from all detectors in the grid into a numpy zip file.
        Each detector is stored in separate arrays. Electric and magnetic field field readings of each detector are also stored separately with suffix " (E)" and " (H)" (Example: ['detector0 (E)', 'detector0 (H)']).
        Therefore, the numpy zip file contains arrays twice the number of detectors.
        REQUIRES 'fdtd.Grid.save_simulation()' to be run before this function.

        Parameters: None
        """
        if self.folder is None:
            raise Exception(
                "Save location not initialized. Please read about 'fdtd.Grid.saveSimulation()' or try running 'grid.saveSimulation()'."
            )
        dic = {}
        for detector in self.detectors:
            dic[detector.name + " (E)"] = [x for x in detector.detector_values()["E"]]
            dic[detector.name + " (H)"] = [x for x in detector.detector_values()["H"]]
        savez(path.join(self.folder, "detector_readings"), **dic)
