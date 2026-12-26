""" Detectors for the FDTD Grid.

Available Detectors:

 - LineDetector

"""

import os

# typing
from .typing_ import ListOrSlice, Tuple, List

# relative
# 改为使用 TYPE_CHECKING，防止循环导入：
# from typing import TYPE_CHECKING
# if TYPE_CHECKING:
#     from .grid import Grid

from .backend import backend as bd
from . import _cuda
from .constants import X, Y, Z, c
from .conversions import simE_to_worldE, simH_to_worldH
import h5py
from numpy import cross


class _FieldDetector:
    """Collect independent field snapshots and stream runs to HDF5."""

    def __init__(self, name=None):
        self.grid = None
        self.E = []
        self.H = []
        self.name = name

    def _register_grid(self, grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice):
        if self.name is not None and hasattr(grid, self.name):
            print(f"The grid already has an attribute with name {self.name}")
            return
        self.grid = grid
        mirror = getattr(grid, "_symmetry", None)
        self._domain_shape = mirror.full_shape if mirror else grid.shape
        self.x, self.y, self.z = self._handle_slices(x, y, z)
        if mirror and mirror.signs and getattr(grid.E, "is_cuda", False):
            vectors = mirror.normalized_coordinates((self.x, self.y, self.z))
            self._mirror_indices = tuple(bd.array(v, dtype=bd.int) for v in vectors)
            lengths = tuple(len(v) for v in vectors)
            self._sample_shape = lengths + (3,) if isinstance(self, BlockDetector) else (lengths[0], 3)
            self._indices = None
        else:
            self._prepare_indices()
            if mirror and mirror.signs:
                self._prepare_mirror_plans()
        if self.name is not None:
            setattr(grid, self.name, self)
        grid.detectors.append(self)

    def _prepare_mirror_plans(self):
        block = isinstance(self, BlockDetector)
        self._plans = {
            field: self.grid._symmetry.sampling_plan((self.x, self.y, self.z), field == "E", block)
            for field in ("E", "H")
        }

    def __init_h5file__(self):
        """Append consecutive runs; a reset clock begins a fresh recording."""
        if not hasattr(self, "_mirror_indices"):
            self._prepare_indices()
        target = os.path.join(self.grid.folder, str(self.name))
        continuing = self.grid.time_steps_passed and getattr(self, "_target", None) == target
        self._target = target
        if self.grid.total_time > 0:
            self._run_end = self.grid.time_steps_passed + self.grid.total_time
        for field, convert in (("E", simE_to_worldE), ("H", simH_to_worldH)):
            mode = "a" if continuing else "w"
            with h5py.File(f"{target}_{field}.h5", mode) as f:
                if field not in f:
                    f.create_dataset(field, shape=(0, *self._sample_shape),
                                     maxshape=(None, *self._sample_shape), dtype="float32")
            # Include any manual steps collected before this run.
            if getattr(self, field):
                self._flush(field, convert)

    @staticmethod
    def _batch_size(sample):
        # Bound each field's unconverted write buffer to 8 MiB (or one sample).
        return min(1000, max(1, (8 * 1024 * 1024) // max(1, sample.nbytes)))

    def _flush(self, field, convert):
        history = getattr(self, field)
        with h5py.File(f"{self._target}_{field}.h5", "r+") as f:
            dataset = f[field]
            start = dataset.shape[0]
            end = start + len(history)
            batch = self._batch_size(history[0])
            dataset.resize(end, axis=0)
            try:
                for offset in range(0, len(history), batch):
                    chunk = history[offset:offset + batch]
                    samples = bd.stack(chunk) if len(chunk) > 1 else chunk[0][None]
                    dataset[start + offset:start + offset + len(chunk)] = bd.numpy(convert(samples))
            except Exception:
                dataset.resize(start, axis=0)
                raise
        setattr(self, field, [])

    def _record(self, field, convert):
        if not hasattr(self, "_indices"):  # grids saved before index caching
            self._prepare_indices()
        data = getattr(self.grid, field)
        sample = None
        if hasattr(self, "_mirror_indices"):
            sample = _cuda.probe(self.grid._symmetry, data, field == "E",
                                 self._mirror_indices, self._sample_shape)
            if sample is None and not hasattr(self, "_plans"):
                self._prepare_mirror_plans()
        if sample is None:
            if hasattr(self, "_plans"):
                sample = self.grid._symmetry.gather(data, self._plans[field])
            else:
                sample = self._snapshot(data)
        history = getattr(self, field)
        history.append(sample)
        # Outside grid.run(), direct step() retains every snapshot in RAM.
        if not hasattr(self, "_run_end"):
            return
        batch = self._batch_size(sample)
        final = self.grid.time_steps_passed + 1 == self._run_end
        if len(history) >= batch or final:
            self._flush(field, convert)
        if final and field == "H":
            del self._run_end

    def detect_E(self):
        self._record("E", simE_to_worldE)

    def detect_H(self):
        self._record("H", simH_to_worldH)

    def real_E(self):
        data = bd.stack(self.E) if isinstance(self.E, list) else self.E
        return simE_to_worldE(data)

    def real_H(self):
        data = bd.stack(self.H) if isinstance(self.H, list) else self.H
        return simH_to_worldH(data)

    def __repr__(self):
        return f"{self.__class__.__name__}(name={repr(self.name)})"

    def __str__(self):
        s = "    " + repr(self) + "\n"
        x = f"[{self.x[0]}, ... , {self.x[-1]}]"
        y = f"[{self.y[0]}, ... , {self.y[-1]}]"
        z = f"[{self.z[0]}, ... , {self.z[-1]}]"
        s += f"        @ x={x}, y={y}, z={z}\n"
        return s

    def detector_values(self):
        """ outputs what detector detects """
        return {"E": self.E, "H": self.H}


class LineDetector(_FieldDetector):
    """A detector along the diagonal defined by the grid slices."""

    def _prepare_indices(self):
        self._indices = tuple(bd.array(axis, dtype=bd.int) for axis in (self.x, self.y, self.z))
        self._sample_shape = (len(self.x), 3)

    def _snapshot(self, field):
        return field[self._indices]

    def _handle_slices(
            self, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ) -> Tuple[List, List, List]:
        """Convert slices in the grid to lists

        This is necessary to make the source span the diagonal of the volume
        defined by the slices.

        Args:
            x: The x-location of the volume in the grid
            y: The y-location of the volume in the grid
            z: The z-location of the volume in the grid

        Returns:
            x, y, z: the x, y and z coordinates of the source as lists

        """

        # if list-indices were chosen:
        if isinstance(x, list) and isinstance(y, list) and isinstance(z, list):
            if len(x) != len(y) or len(y) != len(z) or len(z) != len(x):
                raise IndexError(
                    "sources require grid to be indexed with slices or equal length list-indices"
                )
            return x, y, z

        # if a combination of list-indices and slices were chosen,
        # convert the list-indices to slices.
        # TODO: maybe issue a warning here?
        if isinstance(x, list):
            x = slice(x[0], x[-1], None)
        if isinstance(y, list):
            y = slice(y[0], y[-1], None)
        if isinstance(z, list):
            z = slice(z[0], z[-1], None)

        # if we get here, we can assume slices:
        x0 = x.start if x.start is not None else 0
        y0 = y.start if y.start is not None else 0
        z0 = z.start if z.start is not None else 0
        x1 = x.stop if x.stop is not None else self._domain_shape[0]
        y1 = y.stop if y.stop is not None else self._domain_shape[1]
        z1 = z.stop if z.stop is not None else self._domain_shape[2]

        # we can now convert these coordinates into index lists
        m = max(1, abs(x1 - x0), abs(y1 - y0), abs(z1 - z0))
        x = [v.item() for v in bd.array(bd.linspace(x0, x1, m, endpoint=False), bd.int)]
        y = [v.item() for v in bd.array(bd.linspace(y0, y1, m, endpoint=False), bd.int)]
        z = [v.item() for v in bd.array(bd.linspace(z0, z1, m, endpoint=False), bd.int)]
        return x, y, z

    @property
    def poynting(self):
        # 似乎乘以H的共轭或非共轭都一样（因为H不是复数？）

        return c * cross(self.E, self.H, axis=-1)


    @property
    def flux(self):
        # energy flux (power)
        # *(self.poynting > 0)
        # * self.grid.grid_spacing_x * self.grid.grid_spacing_y
        return bd.sum(self.poynting, axis=1, keepdims=True)


class BlockDetector(_FieldDetector):
    """A detector over a Cartesian block, including both slice endpoints."""

    def __init__(self, name=None, axis="y"):
        super().__init__(name)
        self.axis = axis

    def _handle_slices(self, x, y, z):
        def coordinates(key, extent):
            if isinstance(key, list):
                return key
            start = key.start if key.start is not None else 0
            stop = key.stop if key.stop is not None else extent - 1
            # The high-level API uses equal endpoints for a single plane.
            if stop == extent:
                stop -= 1
            return list(range(start, stop + 1))

        return tuple(coordinates(key, size) for key, size in zip((x, y, z), self._domain_shape))

    def _prepare_indices(self):
        axes = (self.x, self.y, self.z)
        self._sample_shape = (len(self.x), len(self.y), len(self.z), 3)
        self._rectangular = all(
            axis and 0 <= axis[0] and axis[-1] < extent
            and axis == list(range(axis[0], axis[-1] + 1))
            for axis, extent in zip(axes, self.grid.shape)
        )
        if self._rectangular:
            self._indices = tuple(slice(axis[0], axis[-1] + 1) for axis in axes)
        else:
            # Broadcast indexed coordinates without constructing a dense mesh.
            self._indices = (
                bd.array(self.x, dtype=bd.int)[:, None, None],
                bd.array(self.y, dtype=bd.int)[None, :, None],
                bd.array(self.z, dtype=bd.int)[None, None, :],
            )

    def _snapshot(self, field):
        sample = field[self._indices]
        if self._rectangular:
            # A basic slice aliases the live grid and would change on every step.
            return sample.clone() if hasattr(sample, "clone") else sample.copy()
        return sample


## CurrentDetector
class CurrentDetector:
    """ A current detector. """

    """



    """

    # Alternative APIs:
    #
    # 1. Current detection could be a standard detector output,
    # if every h-field probe pointed two ways.
    # 2. No current detector class at all. SoftArbitraryPointSource
    # makes two H-detectors. (can't test separated then).
    # Don't know if this op over a volume is valid. Should be.
    # TODO: Detector geometry as an argument?
    # Lots of interesting I detector geometries that might be worth implementing,
    # ("integrated current loop"), this could be a flag here.
    #
    # Existing sources are all z-polarized; E-detectors output all the polarizations.
    # Unlike other Detectors, this does not yet output a polarized current!
    #
    # *Source* polarization is probably an important feature for 3D electrical work
    # not sure how important it is for optical stuff

    def __init__(self, name=None):
        """Create a block detector

        Args:
            name: name of the Detector

        """
        self.grid = None
        self.orientation = None
        self.I = []
        self.name = name

    def _register_grid(
            self, grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ):
        """Register a grid to the detector

        Args:
            grid: the grid to place the detector into
            x: the x-location of the detector in the grid
            y: the y-location of the detector in the grid
            z: the z-location of the detector in the grid
            orientation: a unit vector (a length 1) describing the orientation?

        Note:
            As its name suggests, this detector is a BLOCK detector.
            Hence the detector spans the VOLUME of the cube
            defined by the slices in the grid.
        """
        if self.name is not None:
            if not hasattr(grid, self.name):
                setattr(grid, self.name, self)
            else:
                print(f"The grid already has an attribute with name {self.name}")
                return

        self.grid = grid
        self.grid.detectors.append(self)

        self.x, self.y, self.z = self._handle_slices(x, y, z)

    def _handle_slices(
            self, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ) -> Tuple[List, List, List]:
        """Convert slices in the grid to lists

        This is necessary to make the source span the volume
        defined by the slices.

        Args:
            x: The x-location of the volume in the grid
            y: The y-location of the volume in the grid
            z: The z-location of the volume in the grid

        Returns:
            x, y, z: the x, y and z coordinates of the source as lists

        """

        # if list-indices were chosen:
        if isinstance(x, list) and isinstance(y, list) and isinstance(z, list):
            if len(x) != len(y) or len(y) != len(z) or len(z) != len(x):
                raise IndexError(
                    "sources require grid to be indexed with slices or equal length list-indices"
                )
            return x, y, z

        # if a combination of list-indices and slices were chosen,
        # convert the list-indices to slices.
        # TODO: maybe issue a warning here?
        if isinstance(x, list):
            x = slice(x[0], x[-1], None)
        if isinstance(y, list):
            y = slice(y[0], y[-1], None)
        if isinstance(z, list):
            z = slice(z[0], z[-1], None)

        # if we get here, we can assume slices:
        x0 = x.start if x.start is not None else 0
        y0 = y.start if y.start is not None else 0
        z0 = z.start if z.start is not None else 0
        x1 = x.stop if x.stop is not None else self.grid.Nx
        y1 = y.stop if y.stop is not None else self.grid.Ny
        z1 = z.stop if z.stop is not None else self.grid.Nz

        # we can now convert these coordinates into index lists
        x = [v.item() for v in bd.arange(x0, x1 + 1)]
        y = [v.item() for v in bd.arange(y0, y1 + 1)]
        z = [v.item() for v in bd.arange(z0, z1 + 1)]
        return x, y, z

    def detect_E(self):
        """ detect the electric field at a certain location in the grid """

    def single_point_current(self, px, py, pz):
        """

        Only Z-polarized for now. Can probably do a cross product to get arbitrary polarizations

        ^
        |
        |
        X---->

        TODO: FIXME: IMPORTANT:
        material magnetic permeability? find test cases!



        Implements the first correction from [Fang 1994] (two
        cells are spatially averaged to account for Yee cell half-step inaccuracies),
        but not the second one (minor loss of accuracy).

        Jiayuan Fang, Danwei Xue.
        Precautions in the calculation of impedance in FDTD computations.
        Proceedings of IEEE Antennas and Propagation Society International Symposium
        and URSI National Radio Science Meeting, vol. 3, 1994, p. 1814–7 vol.3.
        https://doi.org/10.1109/APS.1994.408185.


        Luebbers RJ, Langdon HS.
        A simple feed model that reduces time steps needed for
        FDTD antenna and microstrip calculations.
        IEEE Trans Antennas Propagat 1996;44:1000–5.
        https://doi.org/10.1109/8.504308.

        """

        # [Luebbers 1996 1992]
        # /sqrt(mu_0)s removed!

        # option for unit factor here? Units will get very complicated otherwise

        current_vector_1 = (
                                   (self.grid.H[px, py - 1, pz, X]) - (self.grid.H[px, py, pz, X])
                           ) * self.grid.grid_spacing
        current_vector_2 = (
                                   (self.grid.H[px, py, pz, Y]) - (self.grid.H[px - 1, py, pz, Y])
                           ) * self.grid.grid_spacing

        current_1 = current_vector_1 + current_vector_2
        # current_1 = float(current.cpu())

        current_vector_1 = (
                                   (self.grid.H[px, py - 1, pz - 1, X]) - (self.grid.H[px, py, pz - 1, X])
                           ) * self.grid.grid_spacing
        current_vector_2 += (
                                    (self.grid.H[px, py, pz - 1, Y]) - (self.grid.H[px - 1, py, pz - 1, Y])
                            ) * self.grid.grid_spacing
        # current_2 = float(current_2.cpu())
        current_2 = current_vector_1 + current_vector_2

        I = (current_1 + current_2) / 2.0

        return I

    def detect_H(self):

        # should detector outputs be bd.array() by default?
        # for that matter, should they always be converted to numpy?

        I = []
        for i, row in enumerate(self.x):
            I.append([])
            for j, col in enumerate(self.y):
                I[i].append([])
                for k, pillar in enumerate(self.z):
                    I[i][j].append([])
                    I[i][j][k] = self.single_point_current(row, col, pillar)

        self.I.append(I)

    # can these functions be templated somehow?
    def __repr__(self):
        return f"{self.__class__.__name__}(name={repr(self.name)})"

    def __str__(self):
        s = "    " + repr(self) + "\n"
        x = f"[{self.x[0]}, ... , {self.x[-1]}]"
        y = f"[{self.y[0]}, ... , {self.y[-1]}]"
        z = f"[{self.z[0]}, ... , {self.z[-1]}]"
        s += f"        @ x={x}, y={y}, z={z}\n"
        return s

    def detector_values(self):
        """ outputs what detector detects """
        return {"I": self.I}
