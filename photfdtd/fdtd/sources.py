""" Sources are objects that inject the fields into the grid.

Available sources:

- PointSource
- LineSource

"""
## Imports

# other
from math import pi, sin
from numbers import Integral
from functools import wraps
import numpy as np
from . import constants as const

# typing
from .typing_ import Tuple, Number, ListOrSlice, List
from numpy import ndarray

# relatvie
from .backend import backend as bd
from .waveforms import *
from .detectors import CurrentDetector
from .conversions import *


def _register_source(prepare):
    """Publish a source only after its stencil and time profile are valid."""
    @wraps(prepare)
    def register(source, grid, x, y, z):
        name = source.name
        if source.grid is not None:
            raise ValueError("This source has already been registered")
        if name is not None and hasattr(grid, name):
            raise ValueError(f"The grid already has an attribute named {name}")
        if getattr(source, "polarization", "z") not in ("x", "y", "z"):
            raise ValueError("Expected x, y or z polarization")
        coordinates = []
        for key, n in zip((x, y, z), grid.shape):
            if isinstance(key, list):
                if not key or any(not -n <= i < n for i in key):
                    raise ValueError("Source index outside the grid")
                key = [i % n for i in key]
            else:
                if key.step not in (None, 1):
                    raise ValueError("Source slices require a unit step")
                if any(i is not None and not -n <= i <= n for i in (key.start, key.stop)):
                    raise ValueError("Source slice outside the grid")
                start, stop, _ = key.indices(n)
                if start >= n:
                    raise ValueError("Source slice starts outside the grid")
                key = slice(start, stop)
            coordinates.append(key)
        saved = vars(source).copy()
        source.grid = grid
        try:
            prepare(source, grid, *coordinates)
            if name is not None:
                setattr(grid, name, source)
        except Exception:
            vars(source).clear()
            vars(source).update(saved)
            raise
        grid.sources.append(source)
    return register


def _bind_time(source, grid):
    """An integer period counts steps. A period in seconds is never rounded."""
    dt = grid.time_step
    seconds = source.period * dt if isinstance(source.period, Integral) else source.period
    if not np.isfinite(seconds) or seconds <= 2 * dt:
        raise ValueError("The source period must exceed two time steps")
    source.period = seconds / dt
    source.frequency = 1.0 / seconds
    if source.pulse_type == "hanning" and source.cycle <= 0:
        raise ValueError("Hann cycle count must be positive")
    if source.pulse_type == "gaussian" and source.pulse_length <= 0:
        raise ValueError("Gaussian power FWHM must be positive")


def _wave(source, q):
    t = q * source.grid.time_step
    if source.pulse_type == "hanning":
        return hanning(source.frequency, t, source.cycle, source.phase_shift)
    if source.pulse_type == "gaussian":
        return pulse_oscillation(source.frequency, t, source.pulse_length,
                                 source.offset, source.phase_shift)
    return sin(2 * pi * q / source.period + source.phase_shift)


## PointSource class
class PointSource:
    """A source placed at a single point (grid cell) in the grid"""

    # TODO: 为点光源和面光源加上gaussian waveform

    def __init__(
            self,
            period: Number = 15,
            amplitude: float = 1.0,
            phase_shift: float = 0.0,
            name: str = None,
            pulse_type: str = "None",
            cycle: int = 5,
            hanning_dt: float = 10.0,
            pulse_length: float = 39e-15,
            offset: float = 112e-15,
            polarization: str = "z",
            real_EH_unit: bool = True
    ):
        """Create a LineSource with a gaussian profile

        Args:
            period: The period of the source. The period can be specified
                as integer [timesteps] or as float [seconds]
            amplitude: The electric field amplitude in simulation units
            phase_shift: The phase offset of the source.
            name: name of the source.
            hanning_dt: timestep used for Hanning window waveform width (optional).
            waveform: "plane"代表平面波，“gaussian”代表高斯波形
            cycle: cycles for Hanning window waveform.
            pulse_length: 脉宽(对于高斯脉冲：半高全宽)单位s
            offset: 脉冲中心时间 修改于23.5.14 单位s
            pulse_type: "gaussian"代表高斯脉冲 "hanning"代表汉宁脉冲 "none"或者其他任何输入代表不使用脉冲
            polarization: 电场偏振方向 "x" "y" "z"
            real_EH_unit: use real unit for E and H?
        """
        self.grid = None
        self.period = period
        self.amplitude = amplitude
        if real_EH_unit:
            self.sim_amplitude = worldE_to_simE(amplitude)
        else:
            self.sim_amplitude = amplitude
        self.phase_shift = phase_shift
        self.name = name
        self.pulse_type = pulse_type if pulse_type in ("gaussian", "hanning") else None
        self.cycle = cycle
        self.frequency = None if isinstance(period, Integral) else 1.0 / period
        self.hanning_dt = hanning_dt  # retained for old projects; the grid sets dt
        self.offset = offset
        self.pulse_length = pulse_length
        self.polarization = polarization

    @_register_source
    def _register_grid(self, grid, x: Number, y: Number, z: Number):
        """Register a grid for the source.

        Args:
            grid: fdtd.Grid, the grid to place the source into.
            x: The x-location of the source in the grid
            y: The y-location of the source in the grid
            z: The z-location of the source in the grid

        Note:
            As its name suggests, this source is a POINT source.
            Hence it should be placed at a single coordinate tuple
            int the grid.
        """
        try:
            (x,), (y,), (z,) = x, y, z
        except (TypeError, ValueError):
            raise ValueError("a point source should be placed on a single grid cell.")
        self.x, self.y, self.z = grid._handle_tuple((x, y, z))
        _bind_time(self, grid)

    def update_E(self):
        """Add the source to the electric field"""
        q = self.grid.time_steps_passed
        src = self.sim_amplitude * _wave(self, q)
        self._Epol = 'xyz'.index(self.polarization)
        # Scalar CUDA assignment may stage a CPU tensor and synchronize.
        # fill_ passes the same hard-source value as a kernel argument.
        field = self.grid.E
        if getattr(field, "is_cuda", False) and isinstance(src, (int, float)):
            field[self.x, self.y, self.z, self._Epol].fill_(src)
        else:
            field[self.x, self.y, self.z, self._Epol] = src

    def update_H(self):
        """Add the source to the magnetic field"""

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(period={self.period}, "
            f"amplitude={self.amplitude}, phase_shift={self.phase_shift}, "
            f"name={repr(self.name)})"
        )

    def __str__(self):
        s = "    " + repr(self) + "\n"
        x = f"{self.x}"
        y = f"{self.y}"
        z = f"{self.z}"
        s += f"        @ x={x}, y={y}, z={z}\n"
        return s

    @property
    def bandwidth(self):
        if self.pulse_type is not None:
            return bandwidth(self.pulse_length)
        else:
            return 25e12


## LineSource class
class LineSource:
    """A source along a line in the FDTD grid"""

    def __init__(
            self,
            period: Number = 15,
            amplitude: float = 1.0,
            phase_shift: float = 0.0,
            name: str = None,
            waveform: str = "plane",
            polarization: str = "z",
            pulse_type: str = None,
            pulse_length: float = 39e-15,
            offset: float = 112e-15,
            cycle: int = 5,
            real_EH_unit: bool = True
    ):
        """Create a LineSource with a gaussian profile
        Args:
            period: The period of the source. The period can be specified
                as integer [timesteps] or as float [seconds]
            amplitude: The amplitude of the source in simulation units
            phase_shift: The phase offset of the source.
            waveform: "plane"代表平面波，“gaussian”代表高斯波形
            pulse_type: "gaussian"代表高斯脉冲 "hanning"代表汉宁脉冲 "none"或者其他任何输入代表不使用脉冲
            pulse_length: 脉宽(对于高斯脉冲：功率半高全宽)单位s
            offset: 脉冲中心时间 修改于23.5.14 单位s
            cycle: cycles for Hanning window pulse.
            polarization: 电场偏振方向 "x" "y" "z"
        """
        self.grid = None
        self.period = period
        self.amplitude = amplitude
        if real_EH_unit:
            self.sim_amplitude = worldE_to_simE(amplitude)
        else:
            self.sim_amplitude = amplitude
        self.phase_shift = phase_shift
        self.name = name
        self.waveform = waveform
        if pulse_type != "gaussian" and pulse_type != "hanning":
            self.pulse_type = None
        else:
            self.pulse_type = pulse_type
        self.cycle = cycle
        self.frequency = None if isinstance(period, Integral) else 1.0 / period
        self.pulse_length = pulse_length
        self.offset = offset
        self.polarization = polarization

    @_register_source
    def _register_grid(
            self, grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ):
        """Register a grid for the source.

        Args:
            grid: the grid to place the source into.
            x: The x-location of the source in the grid
            y: The y-location of the source in the grid
            z: The z-location of the source in the grid

        Note:
            As its name suggests, this source is a LINE source.
            Hence the source spans the diagonal of the cube
            defined by the slices in the grid.
        """
        self.x, self.y, self.z = self._handle_slices(x, y, z)

        _bind_time(self, grid)

        if self.waveform == "gaussian":
            if all(min(v) == max(v) for v in (self.x, self.y, self.z)):
                raise ValueError("A Gaussian line needs at least two distinct points")
            center = len(self.x) // 2
            if grid.nonuniform:
                vectors = [grid.coordinates(k,"E"+self.polarization)[indices]
                           for k,indices in enumerate((self.x,self.y,self.z))]
                square = sum((v-.5*(v[0]+v[-1]))**2 for v in vectors)
                distance_sq = bd.array(square/square.max(),dtype=bd.float)
            else:
                distance_sq = (
                    (bd.array(self.x) - self.x[center]) ** 2
                    + (bd.array(self.y) - self.y[center]) ** 2
                    + (bd.array(self.z) - self.z[center]) ** 2
                )
            # Preserve the original fourth-power spatial profile.
            self.profile = bd.exp(-(distance_sq ** 2) / (2 * (0.5 * distance_sq.max()) ** 2))
            self.profile /= self.profile.max()
        else:
            self.profile = bd.ones((len(self.x),))
        self.profile *= self.sim_amplitude

    def _prepare_indices(self, coordinates):
        """Cache device indices and identify points that need ordered addition."""
        self._coordinates = coordinates
        self._line_slice = None
        if getattr(self.grid.E, "is_cuda", False):
            # A straight, increasing line is a strided view. It needs neither
            # device index arrays nor a gather/scatter pair at every step.
            indices = []
            for axis, extent in zip(coordinates, self.grid.shape):
                if not axis or min(axis) < 0 or max(axis) >= extent:
                    break
                if all(value == axis[0] for value in axis):
                    indices.append(axis[0])
                elif all(value == axis[0] + offset for offset, value in enumerate(axis)):
                    indices.append(slice(axis[0], axis[-1] + 1))
                else:
                    break
            if len(indices) == 3 and sum(isinstance(i, slice) for i in indices) == 1:
                self._line_slice = tuple(indices)
                self._indices = None
                return
        nx, ny, nz = self.grid.shape
        unique = {(x % nx, y % ny, z % nz) for x, y, z in zip(*coordinates)}
        if len(unique) == len(self.x):
            self._indices = tuple(bd.array(axis, dtype=bd.int) for axis in coordinates)
        else:
            self._indices = None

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
            x = [self.grid._handle_distance(_x, "x") for _x in x]
            y = [self.grid._handle_distance(_y, "y") for _y in y]
            z = [self.grid._handle_distance(_z, "z") for _z in z]
            return x, y, z

        # if a combination of list-indices and slices were chosen,
        # convert the list-indices to slices.
        # TODO: maybe issue a warning here?
        if isinstance(x, list):
            x = slice(
                self.grid._handle_distance(x[0], "x"),
                self.grid._handle_distance(x[-1], "x"),
                None,
            )
        if isinstance(y, list):
            y = slice(
                self.grid._handle_distance(y[0], "y"),
                self.grid._handle_distance(y[-1], "y"),
                None,
            )
        if isinstance(z, list):
            z = slice(
                self.grid._handle_distance(z[0], "z"),
                self.grid._handle_distance(z[-1], "z"),
                None,
            )

        # if we get here, we can assume slices:
        x0 = self.grid._handle_distance(x.start if x.start is not None else 0, "x")
        y0 = self.grid._handle_distance(y.start if y.start is not None else 0, "y")
        z0 = self.grid._handle_distance(z.start if z.start is not None else 0, "z")
        x1 = self.grid._handle_distance(x.stop if x.stop is not None else self.grid.Nx, "x")
        y1 = self.grid._handle_distance(y.stop if y.stop is not None else self.grid.Ny, "y")
        z1 = self.grid._handle_distance(z.stop if z.stop is not None else self.grid.Nz, "z")

        # we can now convert these coordinates into index lists
        m = max(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0))
        if m < 2:
            raise ValueError("a LineSource should consist of at least two gridpoints")
        # Keep endpoints half-open and agree with the line detector. Integer
        # arithmetic avoids duplicate or extra cells for GPU/FP32 arange.
        return tuple([a + (b - a) * i // m for i in range(m)]
                     for a, b in ((x0, x1), (y0, y1), (z0, z1)))

    @property
    def bandwidth(self):
        if self.pulse_type is not None:
            return bandwidth(self.pulse_length)
        else:
            return 25e12

    def update_E(self):
        """Add the source to the electric field"""
        q = self.grid.time_steps_passed
        vect = self.profile * _wave(self, q)
        self._Epol = 'xyz'.index(self.polarization)
        coordinates = tuple(self.x), tuple(self.y), tuple(self.z)
        if getattr(self, "_coordinates", None) != coordinates:
            self._prepare_indices(coordinates)
        if getattr(self, "_line_slice", None) is not None:
            line = self.grid.E[self._line_slice + (self._Epol,)]
            line += vect
        elif self._indices is not None:
            self.grid.E[self._indices + (self._Epol,)] += vect
        else:
            # Advanced indexing would discard earlier values at repeated points.
            for x, y, z, value in zip(self.x, self.y, self.z, vect):
                self.grid.E[x, y, z, self._Epol] += value

    def update_H(self):
        """Add the source to the magnetic field"""

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(period={self.period}, "
            f"amplitude={self.amplitude}, phase_shift={self.phase_shift}, "
            f"name={repr(self.name)})"
        )

    def __str__(self):
        s = "    " + repr(self) + "\n"
        x = f"[{self.x[0]}, ... , {self.x[-1]}]"
        y = f"[{self.y[0]}, ... , {self.y[-1]}]"
        z = f"[{self.z[0]}, ... , {self.z[-1]}]"
        s += f"        @ x={x}, y={y}, z={z}\n"
        return s


## PlaneSource class
class PlaneSource:
    """A source along a plane in the FDTD grid"""

    def __init__(
            self,
            period: Number = 15,
            amplitude: float = 1.0,
            phase_shift: float = 0.0,
            waveform: str = "gaussian",
            name: str = None,
            polarization: str = 'z',
            pulse_type: str = None,
            pulse_length: float = 39e-15,
            offset: float = 112e-15,
            real_EH_unit: bool = True,
            axis: str = "y", cycle: int = 5, direction: int = 1
    ):
        """Create a PlaneSource.

        Args:
            period: The period of the source. The period can be specified
                as integer [timesteps] or as float [seconds]
            amplitude: The amplitude of the source in simulation units
            phase_shift: The phase offset of the source.
            waveform: "plane"代表平面波，“gaussian”代表高斯波形
            pulse_type: "gaussian"代表高斯脉冲 "hanning"代表汉宁脉冲 "none"或者其他任何输入代表不使用脉冲
            pulse_length: 脉宽(对于高斯脉冲：功率半高全宽)单位s
            offset: 脉冲中心时间 修改于23.5.14 单位s
            cycle: cycles for Hanning window pulse.
            polarization: Axis of E-field polarization ('x','y',or 'z')电场偏振方向 "x" "y" "z"
            # TODO: 面光源的脉冲应该是怎样的？
        """
        self.grid = None
        self.period = period
        self.amplitude = amplitude
        if real_EH_unit:
            self.sim_amplitude = worldE_to_simE(amplitude)
        else:
            self.sim_amplitude = amplitude
        self.phase_shift = phase_shift
        self.waveform = waveform
        self.name = name
        self.polarization = polarization
        if pulse_type != "gaussian" and pulse_type != "hanning":
            self.pulse_type = None
        else:
            self.pulse_type = pulse_type
        self.frequency = None if isinstance(period, Integral) else 1.0 / period
        self.pulse_length = pulse_length
        self.offset = offset
        if direction not in (-1, 1):
            raise ValueError("Plane direction must be +1 or -1")
        self.axis = axis
        self.direction = direction
        self.cycle = cycle

    @_register_source
    def _register_grid(
            self, grid, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ):
        """Register a grid for the source.

        Args:
            grid: fdtd.Grid, the grid to place the source into.
            x: The x-location of the source in the grid
            y: The y-location of the source in the grid
            z: The z-location of the source in the grid

        Note:
        As its name suggests, this source is a LINE source.
            Hence the source spans the diagonal of the cube
            defined by the slices in the grid.
        """
        self.x, self.y, self.z = self._handle_slices(x, y, z)

        _bind_time(self, grid)

        region = self.x, self.y, self.z
        shape = tuple(s.stop - s.start for s in region)
        axis = shape.index(1)
        self.axis = "xyz"[axis]
        self.profile = bd.ones(shape) * self.sim_amplitude
        if self.waveform == "gaussian":
            for i, size in enumerate(shape):
                if size > 1:
                    # Torch's default arange lives on the CPU. Place each
                    # one-dimensional aperture weight with its field plane.
                    samples = bd.array(np.arange(size), dtype=self.profile.dtype)
                    coord = (samples - (size - 1) / 2.) / ((size - 1) / 4.)
                    if grid.nonuniform:
                        line = grid.coordinates(i,"E"+self.polarization)[region[i]]
                        coord = bd.array((line-.5*(line[0]+line[-1]))*4/(line[-1]-line[0]),
                                         dtype=self.profile.dtype)
                    weight = bd.exp(-0.5 * coord ** 2)
                    self.profile *= (weight / weight.max()).reshape(
                        tuple(size if a == i else 1 for a in range(3)))
        if type(self) is PlaneSource:
            self._pair()

    def _pair(self):
        """Yee total-field interface for a normally incident plane wave.

        The E correction samples incident H half a cell upstream and half
        a step earlier. Its phase matches the discrete carrier dispersion.
        A nonuniform aperture uses the local diagonal plane-wave admittance.
        """
        grid = self.grid
        axis = "xyz".index(self.axis)
        sign = self.direction * (1 if self._Epol == (axis + 1) % 3 else -1)
        plane = [self.x, self.y, self.z]
        index = plane[axis].start
        if index < int(self.direction > 0) or index >= grid.shape[axis] - int(self.direction < 0):
            raise ValueError("Leave one upstream cell for the magnetic plane-source correction")
        self._electric_plane = tuple(plane) + (self._Epol,)
        eps_inv = grid.inverse_permittivity_region(tuple(plane))[..., self._Epol]
        upstream = index - int(self.direction > 0)
        plane[axis] = slice(upstream, upstream + 1)
        self._magnetic_plane = tuple(plane) + (self._Hpol,)
        mu = grid._inverse_permeability
        mu_inv = mu[0] if mu.shape == (1,) else mu[self._magnetic_plane]
        step = grid.local_spacing(axis,max(0,index-1),min(grid.shape[axis],index+2))
        courant = const.c * grid.time_step / step
        velocity = (eps_inv * mu_inv) ** 0.5
        argument = sin(pi / self.period) / (courant * velocity)
        if float(argument.max()) >= 1:
            raise ValueError("Plane-wave carrier is unresolved. Refine the normal spacing")
        half_k = np.arcsin(argument) if isinstance(argument, np.ndarray) else argument.asin()
        self._advance = half_k / (2 * pi * self.frequency) - 0.5 * grid.time_step
        self._e_gain = courant * velocity
        self._h_gain = sign * courant * mu_inv

    def _handle_slices(
            self, x: ListOrSlice, y: ListOrSlice, z: ListOrSlice
    ) -> Tuple[List, List, List]:
        """Validate slices and calculate center of plane

        Args:
            x: The x-location of the volume in the grid
            y: The y-location of the volume in the grid
            z: The z-location of the volume in the grid

        Returns:
            x, y, z: the x, y and z coordinates of the source as slices

        """
        # ensure all slices
        if not isinstance(x, slice):
            if isinstance(x, list):
                (x,) = x
            x = slice(
                self.grid._handle_distance(x, "x"), self.grid._handle_distance(x, "x") + 1, None
            )
        if not isinstance(y, slice):
            if isinstance(y, list):
                (y,) = y
            y = slice(
                self.grid._handle_distance(y, "y"), self.grid._handle_distance(y, "y") + 1, None
            )
        if not isinstance(z, slice):
            if isinstance(z, list):
                (z,) = z
            z = slice(
                self.grid._handle_distance(z, "z"), self.grid._handle_distance(z, "z") + 1, None
            )

        # if we get here, we can assume slices:
        x0 = self.grid._handle_distance(x.start if x.start is not None else 0, "x")
        y0 = self.grid._handle_distance(y.start if y.start is not None else 0, "y")
        z0 = self.grid._handle_distance(z.start if z.start is not None else 0, "z")
        x1 = self.grid._handle_distance(x.stop if x.stop is not None else self.grid.Nx, "x")
        y1 = self.grid._handle_distance(y.stop if y.stop is not None else self.grid.Ny, "y")
        z1 = self.grid._handle_distance(z.stop if z.stop is not None else self.grid.Nz, "z")

        # make sure all slices have a start, stop and no step:
        x = (
            slice(x0, x1)
            if x0 < x1
            else (slice(x1, x0) if x0 > x1 else slice(x0, x0 + 1))
        )
        y = (
            slice(y0, y1)
            if y0 < y1
            else (slice(y1, y0) if y0 > y1 else slice(y0, y0 + 1))
        )
        z = (
            slice(z0, z1)
            if z0 < z1
            else (slice(z1, z0) if z0 > z1 else slice(z0, z0 + 1))
        )

        if [x.stop - x.start, y.stop - y.start, z.stop - z.start].count(0) > 0:
            raise ValueError(
                "Given location for PlaneSource results in slices of length 0!"
            )
        if [x.stop - x.start, y.stop - y.start, z.stop - z.start].count(1) == 0:
            raise ValueError("Given location for PlaneSource is not a 2D plane!")
        if [x.stop - x.start, y.stop - y.start, z.stop - z.start].count(1) > 1:
            raise ValueError(
                "Given location for PlaneSource should have no more than one dimension in which it's flat.\n"
                "Use a LineSource for lower dimensional sources."
            )

        self._Epol = 'xyz'.index(self.polarization)
        # str.index(a)方法给出str中a的所在位置
        if (x.stop - x.start == 1 and self.polarization == 'x') or \
                (y.stop - y.start == 1 and self.polarization == 'y') or \
                (z.stop - z.start == 1 and self.polarization == 'z'):
            raise ValueError(
                "PlaneSource cannot be polarized perpendicular to the orientation of the plane."
            )
        _Hpols = [(z, 1, 2), (z, 0, 2), (y, 0, 1)][self._Epol]
        if _Hpols[0].stop - _Hpols[0].start == 1:
            self._Hpol = _Hpols[1]
        else:
            self._Hpol = _Hpols[2]

        return x, y, z

    def update_E(self):
        q = self.grid.time_steps_passed
        if not hasattr(self, "_e_gain"):
            # Electric-only prescribed modal apertures and pre-pair archives.
            self.grid.E[self.x, self.y, self.z, self._Epol] = self.profile * _wave(self, q)
            return
        t = q * self.grid.time_step + self._advance
        omega = 2 * pi * self.frequency
        if self.pulse_type == "gaussian":
            t = t - self.offset
            wave = bd.sin(-omega * t + self.phase_shift) * bd.exp(
                -2 * log(2) * (t / self.pulse_length) ** 2)
        elif self.pulse_type == "hanning":
            wave = (0.5 * (1 - bd.cos(omega * t / self.cycle))
                    * bd.sin(omega * t + self.phase_shift)
                    * ((t >= 0) & (t < self.cycle / self.frequency)))
        else:
            wave = bd.sin(omega * t + self.phase_shift)
        self.grid.E[self._electric_plane] += self.profile * self._e_gain * wave

    def update_H(self):
        signal = self.profile * _wave(self, self.grid.time_steps_passed)
        if hasattr(self, "_h_gain"):
            self.grid.H[self._magnetic_plane] += self._h_gain * signal
        else:
            self.grid.H[self.x, self.y, self.z, self._Hpol] = signal

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(period={self.period}, "
            f"amplitude={self.amplitude}, phase_shift={self.phase_shift}, "
            f"name={repr(self.name)}, polarization={repr(self.polarization)})"
        )

    def __str__(self):
        s = "    " + repr(self) + "\n"
        x = f"[{self.x.start}, ... , {self.x.stop}]"
        y = f"[{self.y.start}, ... , {self.y.stop}]"
        z = f"[{self.z.start}, ... , {self.z.stop}]"
        s += f"        @ x={x}, y={y}, z={z}\n"
        return s

    @property
    def bandwidth(self):
        if self.pulse_type is not None:
            return bandwidth(self.pulse_length)
        else:
            return 25e12


class SoftArbitraryPointSource:
    r"""

    A source placed at a single point (grid cell) in the grid.
    This source is special: it's both a source and a detector.

    Unlike the other sources, the input is a voltage, not an electric field.
    (really? why? should we convert back and forth?)

    For electrical measurements I've only needed a single-index source,
    so I don't know how the volume/line sources above work.
    We want the FFT function to operate over any detector.
    Maybe all sources should take an arbitary waveform argument?

    Each index in the *waveform* array represents 1 value at a timestep.

    There are many different *geometries* of "equivalent sources".
    The detector/source paradigm used in /fdtd might perhaps not correspond to this in an ideal
    fashion.

    It's not intuitively clear to me what a "soft" source would imply in the optical case, or what
    impedance even means for a laser.

    /fdtd/ seems to have found primary use in optical circles,
    so the default Z should probably be 0.

    "Whilst established for microwaves and electrical circuits,
    this concept has only very recently been observed in the optical domain,
    yet is not well defined or understood."[1]

    [1]: Optical impedance of metallic nano-structures, M. Mazilu and K. Dholakia
    https://doi.org/10.1364/OE.14.007709

    [2]: http://www.gwoptics.org/learn/02_Plane_waves/01_Fabry_Perot_cavity/02_Impedance_matched.php

    /\/\-
    """

    def __init__(
            self, waveform_array: ndarray, name: str = None, impedance: float = 0.0,
            real_EH_unit: bool = False
    ):
        """Create



        Args:
            waveform_array
        """
        self.grid = None
        self.name = name
        self.current_detector = None
        # Voltages stored by the detector and source are normalized by sqrt(eps0).
        # User resistance is in ohms, current is normalized by sqrt(mu0).
        self.waveform_array = worldE_to_simE(waveform_array) if real_EH_unit else waveform_array
        if not np.isfinite(impedance) or impedance < 0:
            raise ValueError("Impedance must be finite and nonnegative in ohms")
        self.impedance = impedance
        self.input_voltage = []  # voltage hard-imposed by the source
        self.source_voltage = []  #
        # "field" rather than "voltage" might be more meaningful
        # FIXME: these voltage time histories have a different dimensionality

    @_register_source
    def _register_grid(self, grid, x: Number, y: Number, z: Number):
        """Register a grid for the source.

        Args:
            grid: fdtd.Grid, the grid to place the source into.
            x: The x-location of the source in the grid
            y: The y-location of the source in the grid
            z: The z-location of the source in the grid

        Note:
            As its name suggests, this source is a POINT source.
            Hence it should be placed at a single coordinate tuple
            int the grid.
        """
        try:
            (x,), (y,), (z,) = x, y, z
        except (TypeError, ValueError):
            raise ValueError("a point source should be placed on a single grid cell.")
        self.x, self.y, self.z = grid._handle_tuple((x, y, z))

        probe_name = self.name + "_I" if self.name is not None else None
        if probe_name is not None and hasattr(grid, probe_name):
            raise ValueError(f"The grid already has an attribute named {probe_name}")
        self.current_detector = CurrentDetector(name=probe_name)
        grid[x, y, z] = self.current_detector

    def update_E(self):

        # It is important that this step happen between the E-field update and the
        # H-field update.

        if self.grid.time_steps_passed < self.waveform_array.shape[0]:
            # check for off-by-one error here
            input_voltage = self.waveform_array[self.grid.time_steps_passed]
        else:
            input_voltage = 0.0  # one could taper the last value off smoothly instead

        if self.grid.time_steps_passed > 0:
            current = self.current_detector.I[-1][0][0][0]
        else:
            current = 0.0

        if self.impedance > 0:
            source_resistive_voltage = self.impedance / const.eta0 * current
            output_voltage = input_voltage + source_resistive_voltage
        else:
            output_voltage = input_voltage

        # right now, this does not compensate for the cell's permittivity!

        self.grid.E[self.x, self.y, self.z, 2] += (
                output_voltage / (float(self.grid.cell_widths[2][self.z])
                                  if self.grid.nonuniform else self.grid.grid_spacing_z)
        )

        self.input_voltage.append([[[input_voltage]]])
        self.source_voltage.append([[[output_voltage]]])

    def update_H(self):
        pass

    def __repr__(self):
        return f"{self.__class__.__name__}()"

    def __str__(self):
        s = "    " + repr(self) + "\n"
        x = f"{self.x}"
        y = f"{self.y}"
        z = f"{self.z}"
        s += f"        @ x={x}, y={y}, z={z}\n"
        return s
