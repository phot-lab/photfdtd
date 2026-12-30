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
import numpy as np


def _samples(key, size, *, closed):
    """Resolve negative indices and strides before indexing any backend.

    A block spans both endpoints by convention. Lines use Python half-open
    slices, with equal endpoints retained for historical point definitions.
    """
    if isinstance(key, list):
        if not key or any(i < -size or i >= size for i in key):
            raise IndexError("Detector index outside grid")
        return [i % size for i in key]
    start, stop, step = key.indices(size)
    if closed and key.stop is not None and -size <= key.stop < size:
        stop += 1 if step > 0 else -1
    if not closed and key.start == key.stop and key.start is not None and -size <= key.start < size:
        return [key.start % size]
    values = list(range(start, stop, step))
    if not values:
        raise ValueError("Empty detector extent")
    return values


def _uniform_stride(axis):
    if len(axis) == 1:
        return 1
    delta = np.diff(axis)
    if not delta[0] or not np.all(delta == delta[0]):
        raise ValueError("Flux requires distinct, uniformly spaced samples")
    return abs(int(delta[0]))


class _FieldDetector:
    """Collect independent field snapshots and stream runs to HDF5."""

    def __init__(self, name=None, *, flux_axis=None):
        if flux_axis not in (None, "x", "y", "z"):
            raise ValueError("flux_axis must be x, y or z")
        self.flux_axis = flux_axis
        self.grid = None
        self.E = []
        self.H = []
        self.name = name

    def _register_grid(self, grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice):
        if self.name is None:
            number = len(grid.detectors)
            while hasattr(grid, f"detector_{number}"):
                number += 1
            self.name = f"detector_{number}"
        if (not isinstance(self.name, str) or not self.name or self.name in (".", "..")
                or any(token in self.name for token in ("/", "\\", ":"))):
            raise ValueError("Use a plain detector name without path separators")
        if hasattr(grid, self.name):
            raise ValueError(f"The grid already has an attribute named {self.name}")
        self.grid = grid
        mirror = getattr(grid, "_symmetry", None)
        self._domain_shape = mirror.full_shape if mirror else grid.shape
        self.x, self.y, self.z = self._handle_slices(x, y, z)
        if self.flux_axis is not None:
            normal = getattr(self, self.flux_axis)
            if len(set(normal)) != 1 or normal[0] <= 0:
                raise ValueError("Flux monitor needs a constant normal coordinate and the preceding cell")
            if mirror and mirror.signs:
                raise ValueError("Use full-domain sampling for spatially averaged H")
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
        if self.grid.folder is None:
            # No output directory was requested. Manual and run() samples
            # remain in memory and can be read through the same SI accessor.
            return
        os.makedirs(self.grid.folder, exist_ok=True)
        target = os.path.join(self.grid.folder, str(self.name))
        continuing = self.grid.time_steps_passed and getattr(self, "_target", None) == target
        self._target = target
        if self.grid.total_time > 0:
            self._run_end = self.grid.time_steps_passed + self.grid.total_time
        for field, convert in (("E", simE_to_worldE), ("H", simH_to_worldH)):
            mode = "a" if continuing else "w"
            with h5py.File(f"{target}_{field}.h5", mode) as f:
                if field not in f:
                    dtype = np.dtype(str(getattr(self.grid, field).dtype).split(".")[-1])
                    ds = f.create_dataset(field, shape=(0, *self._sample_shape),
                                          maxshape=(None, *self._sample_shape), dtype=dtype)
                    ds.attrs["units"] = "V/m" if field == "E" else "A/m"
                    ds.attrs["time_step_s"] = self.grid.time_step
                    ds.attrs["offset_steps"] = 0. if field == "E" else .5
                    ds.attrs["flux_axis"] = getattr(self, "flux_axis", None) or ""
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
        if field == "H" and getattr(self, "flux_axis", None):
            # For S_a, H_b is displaced by +1/2 along a from E_c and H_c
            # likewise from E_b. Keep H_a native. No second history is needed.
            axis = "xyz".index(self.flux_axis)
            previous = list(self._indices)
            index = previous[axis]
            previous[axis] = (slice(index.start-1, index.stop-1)
                              if isinstance(index, slice) else index-1)
            other = data[tuple(previous)]
            here = .5
            if self.grid.nonuniform:
                widths = self.grid.cell_widths[axis]
                j = int(getattr(self,self.flux_axis)[0])
                here = float(widths[j-1]/(widths[j-1]+widths[j]))
            for i in range(3):
                if i != axis:
                    if here == .5:
                        sample[..., i] += other[..., i]
                        sample[..., i] *= .5
                    else:
                        sample[..., i] *= here
                        sample[..., i] += (1.-here)*other[..., i]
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

    def _si_history(self, field, convert):
        """Return SI samples, including flushed runs and trailing manual steps."""
        pieces = []
        target = getattr(self, "_target", None)
        if target:
            with h5py.File(f"{target}_{field}.h5", "r") as handle:
                pieces.append(handle[field][...])
        data = getattr(self, field)
        if len(data):
            samples = bd.stack(data) if isinstance(data, list) else data
            pieces.append(bd.numpy(convert(samples)))
        if not pieces:
            raise ValueError("Detector has no recorded samples")
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

    def real_E(self):
        return self._si_history("E", simE_to_worldE)

    def real_H(self):
        return self._si_history("H", simH_to_worldH)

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

        keys = (x, y, z)
        axes = tuple(_samples(k, n, closed=False)
                     for k, n in zip(keys, self._domain_shape))
        m = max(map(len, axes))
        if all(isinstance(k, list) for k in keys):
            if any(len(axis) != m for axis in axes):
                raise IndexError("Line detector coordinate lists must have equal lengths")
            return axes
        # Follow the diagonal when several sliced dimensions vary.
        return tuple([axis[i*len(axis)//m] for i in range(m)] for axis in axes)

    @property
    def poynting(self):
        """Approximate signed local E×H in W/m², at E sample times.

        H is time-centred except at the first sample (one-sided). With flux_axis the
        named normal component uses spatially centred H. Other components
        retain spatial staggering. Use modal monitors for directional power.
        """
        e, h = self.real_E(), self.real_H()
        if e.shape != h.shape:
            raise ValueError("E and H must cover the same time interval")
        if np.iscomplexobj(e) or np.iscomplexobj(h):
            raise ValueError("Use Analyse(..., phasor=True) with collocated peak phasors")
        if len(h) > 1:
            h[1:] = .5 * (h[1:] + h[:-1])
        return np.cross(e, h)

    @property
    def sample_lengths(self):
        """Per-sample primal lengths on an axis-aligned monitor."""
        axes = (self.x,self.y,self.z)
        varying = [i for i,a in enumerate(axes) if len(set(a))>1]
        if len(varying)!=1 or not np.all(abs(np.diff(axes[varying[0]]))==1):
            raise ValueError("Use a contiguous axis-aligned line for graded flux")
        i = varying[0]
        return self.grid.cell_widths[i][axes[i]] if self.grid.nonuniform else np.full(
            len(axes[i]),getattr(self.grid,"grid_spacing_"+"xyz"[i]))

    @property
    def sample_spacing(self):
        """Distance between consecutive sample centres on a straight line."""
        pos = np.asarray((self.x, self.y, self.z)).T
        if len(pos) < 2:
            raise ValueError("A point detector has no integration length")
        delta = np.diff(pos, axis=0)
        if not np.array_equal(delta, np.broadcast_to(delta[0], delta.shape)) or not delta[0].any():
            raise ValueError("Flux requires a uniformly sampled straight line")
        if self.grid.nonuniform:
            weights = self.sample_lengths
            if not np.allclose(weights,weights[0],rtol=1.e-12,atol=0):
                raise ValueError("Variable spacing: use sample_lengths")
            return float(weights[0])
        step = [getattr(self.grid, "grid_spacing_"+axis) for axis in "xyz"]
        return float(np.linalg.norm(delta[0] * step))

    @property
    def flux(self):
        """Vector line integral in W/m, with shape (time,1,3)."""
        if self.grid.nonuniform:
            return np.sum(self.poynting*self.sample_lengths[None,:,None],axis=1,keepdims=True)
        return self.sample_spacing * np.sum(self.poynting, axis=1, keepdims=True, dtype=np.float64)


class BlockDetector(_FieldDetector):
    """A detector over a Cartesian block, including both slice endpoints."""

    def __init__(self, name=None, axis="y", *, flux_axis=None):
        super().__init__(name, flux_axis=flux_axis)
        self.axis = axis

    def _handle_slices(self, x, y, z):
        return tuple(_samples(key, n, closed=True)
                     for key, n in zip((x, y, z), self._domain_shape))

    def sample_areas(self,normal):
        """Primal area of each sampled face, ordered like the snapshot."""
        if normal not in ("x","y","z") or len(getattr(self,normal))!=1:
            raise ValueError("Expected one layer along the flux normal")
        spans = []
        for axis,name in enumerate("xyz"):
            points = getattr(self,name)
            if name==normal:
                spans.append(np.ones(1))
            elif self.grid.nonuniform:
                if _uniform_stride(points)!=1:
                    raise ValueError("Use contiguous samples for graded flux")
                spans.append(self.grid.cell_widths[axis][points])
            else:
                spans.append(np.full(len(points),_uniform_stride(points)*getattr(self.grid,"grid_spacing_"+name)))
        return spans[0][:,None,None]*spans[1][None,:,None]*spans[2][None,None,:]

    def sample_area(self, normal):
        """Physical area per sample on a Cartesian plane, including strides."""
        if normal not in ("x", "y", "z") or len(getattr(self, normal)) != 1:
            raise ValueError("Block must have a single layer along its flux normal")
        if self.grid.nonuniform:
            areas = self.sample_areas(normal)
            if not np.allclose(areas,areas.flat[0],rtol=1.e-12,atol=0):
                raise ValueError("Variable areas: use sample_areas")
            return float(areas.flat[0])
        return float(np.prod([_uniform_stride(getattr(self, a)) *
                              getattr(self.grid, "grid_spacing_" + a)
                              for a in "xyz" if a != normal]))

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
        if self.name is not None and hasattr(grid, self.name):
            raise ValueError(f"The grid already has an attribute named {self.name}")
        coords = tuple(_samples(key, size, closed=True)
                       for key, size in zip((x, y, z), grid.shape))
        if any(size > 1 and min(axis) == 0 for axis, size in zip(coords, grid.shape)):
            raise ValueError("Current loop requires one preceding cell along each active axis")
        self.x, self.y, self.z = coords
        self.grid = grid
        if self.name is not None:
            setattr(grid, self.name, self)
        grid.detectors.append(self)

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

        for index, extent in zip((px, py, pz), self.grid.shape):
            if index < (1 if extent > 1 else 0) or index >= extent:
                raise ValueError("Current loop requires one preceding cell along each active axis")
        wx,wy = self.grid.grid_spacing_x,self.grid.grid_spacing_y
        if self.grid.nonuniform:
            wx,wy = float(self.grid.dual_widths[0][px]),float(self.grid.dual_widths[1][py])
        current_vector_1 = (
                                   (self.grid.H[px, py - 1, pz, X]) - (self.grid.H[px, py, pz, X])
                           ) * wx
        current_vector_2 = (
                                   (self.grid.H[px, py, pz, Y]) - (self.grid.H[px - 1, py, pz, Y])
                           ) * wy

        current_1 = current_vector_1 + current_vector_2
        # current_1 = float(current.cpu())

        current_vector_1 = (
                                   (self.grid.H[px, py - 1, pz - 1, X]) - (self.grid.H[px, py, pz - 1, X])
                           ) * wx
        current_vector_2 = (
                                    (self.grid.H[px, py, pz - 1, Y]) - (self.grid.H[px - 1, py, pz - 1, Y])
                            ) * wy
        # current_2 = float(current_2.cpu())
        current_2 = current_vector_1 + current_vector_2

        if self.grid.nonuniform:
            h = self.grid.cell_widths[2]
            f = float(h[pz-1]/(h[pz]+h[pz-1]))
            return f*current_1 + (1.-f)*current_2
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
