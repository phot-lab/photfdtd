"""Mirror reduction for staggered Yee fields, with PEC outer termination."""

import numpy as np

from .backend import backend as bd
from . import _cuda


class MirrorDomain:
    """Keep the low half of each selected axis and one staggered mirror plane."""

    def __init__(self, shape, symmetry, pec_axes):
        self.full_shape = tuple(shape)
        self.signs = {}
        for name, sign in (symmetry or {}).items():
            if name not in ("x", "y", "z") or isinstance(sign, bool) or sign not in (-1, 1):
                raise ValueError("symmetry maps x, y or z to +1 or -1")
            axis = "xyz".index(name)
            if shape[axis] < 4:
                raise ValueError("Each mirror axis needs at least four cells")
            self.signs[axis] = int(sign)
        self.pec = set(self.signs)
        for name in pec_axes:
            if name not in ("x", "y", "z") or shape["xyz".index(name)] < 2:
                raise ValueError("PEC termination requires a non-singleton x, y or z axis")
            self.pec.add("xyz".index(name))
        self.shape = tuple(n // 2 + 1 if a in self.signs else n for a, n in enumerate(shape))
        self.media_ready = False

    def prepare_media(self, grid):
        """Place scalar material samples on staggered edges before stepping.

        Reflected scalar pixels pair i with N-1-i. A field displaced half a
        cell pairs i with N-2-i and must see the same two adjacent pixels in
        either order. Component-resolved inputs are already Yee coefficients.
        The full PEC reference uses exactly the same projection as the reduced
        domain. Only the retained half is needed, even at the mirror plane.
        """
        if getattr(self, "media_ready", True):
            return
        for electric in (True, False):
            if electric:
                if grid._material_ids is not None and len(grid._material_table) == 1:
                    continue
                inverse = grid.inverse_permittivity
            else:
                inverse = grid._inverse_permeability
            if inverse.shape == (1,) or not self.pec:
                continue
            if any(bool((inverse[..., i] != inverse[..., 0]).any()) for i in (1, 2)):
                continue
            if float(inverse.max()) == float(inverse.min()):
                continue
            if grid._losses:
                raise ValueError("Mirrored lossy media need explicit staggered material coefficients")
            for axis in sorted(self.pec):
                planes = inverse.swapaxes(0, axis)
                if axis in self.signs and self.full_shape[axis] % 2 == 0:
                    # The extra half-domain sample is a ghost of the last
                    # retained scalar pixel, even for a truncated object.
                    planes[-1] = planes[-2]
                for component in range(3):
                    if (component == axis) != electric:
                        continue
                    values = planes[..., component]
                    # Low to high so a block never reads a modified successor.
                    block = max(1, (1 << 18) // (values.shape[1] * values.shape[2]))
                    for start in range(0, len(values) - 1, block):
                        stop = min(start + block, len(values) - 1)
                        old = values[start:stop]
                        following = values[start + 1:stop + 1]
                        old[...] = 2.0 / (1.0 / old + 1.0 / following)
        self.media_ready = True

    def _reflection(self, axis, component, electric):
        # E-normal and H-tangential live half a cell above the integer node.
        half_step = (axis == component) == electric
        end = self.full_shape[axis] - 1 - int(half_step)
        sign = -self.signs[axis] if half_step else self.signs[axis]
        return end, sign

    @property
    def axis_modes(self):
        """CUDA encoding of axis parity, full-domain staggering and PEC walls."""
        return tuple(self.signs[axis] * (2 - self.full_shape[axis] % 2) if axis in self.signs
                     else 3 if axis in self.pec else 0 for axis in range(3))

    def apply(self, field, electric):
        """Enforce outer PEC, then fill the center face after source injection."""
        if _cuda.mirror(self, field, electric):
            return
        for axis in self.pec:
            plane = field.swapaxes(axis, 0)
            for component in range(3):
                half_step = (axis == component) == electric
                values = plane[..., component]
                if not half_step:
                    values[0] = 0
                if axis not in self.signs:
                    # The trailing half-step lies outside the physical domain.
                    values[-1] = 0
                    continue
                end, sign = self._reflection(axis, component, electric)
                if end % 2 == 0 and sign == -1:
                    values[end // 2] = 0
                last = self.shape[axis] - 1
                if 2 * last > end:
                    values[last] = sign * values[end - last]

    def validate_source(self, coordinates, polarization):
        """Reject sources on ghost cells or identically zero electric nodes."""
        component = "xyz".index(polarization)
        for axis in self.pec:
            points = coordinates[axis]
            if isinstance(points, slice):
                start = 0 if points.start is None else points.start
                stop = self.shape[axis] if points.stop is None else points.stop
                points = (start, max(start, stop - 1))
            if min(points) < 0 or max(points) >= self.shape[axis]:
                raise ValueError("Source must lie in the retained domain")
            if min(points) == 0 and component != axis:
                raise ValueError("Tangential electric source on a PEC wall")
            if axis in self.signs:
                end, sign = self._reflection(axis, component, True)
                if 2 * max(points) > end:
                    raise ValueError("Specify only the retained copy of a mirrored source")
                if 2 * max(points) == end and sign == -1:
                    raise ValueError("Odd source component vanishes on the symmetry plane")
            elif max(points) == self.shape[axis] - 1:
                raise ValueError("Source lies on the outer PEC termination")

    def normalized_coordinates(self, coordinates, block=False):
        """Validate and normalize negative indices in the full domain."""
        vectors = []
        for axis, axis_points in enumerate(coordinates):
            size = self.full_shape[axis]
            points = np.asarray(axis_points, dtype=np.int64)
            if np.any((points >= size) | (points < -size)):
                raise IndexError("Detector coordinates outside the full grid")
            points = points % size
            if block:
                dimensions = [1, 1, 1]
                dimensions[axis] = points.size
                points = points.reshape(dimensions)
            vectors.append(points)
        return vectors

    def sampling_plan(self, coordinates, electric, block):
        """Map a detector's full-domain coordinate vectors once per component."""
        vectors = self.normalized_coordinates(coordinates, block)
        plan = []
        for component in range(3):
            indices, factors = [], []
            for axis, points in enumerate(vectors):
                if axis in self.signs:
                    end, sign = self._reflection(axis, component, electric)
                    factor = np.where(points > end, 0, np.where(2 * points > end, sign, 1))
                    points = np.maximum(0, np.minimum(points, end - points))
                    if np.any(factor != 1):
                        factors.append(bd.array(factor, dtype=bd.int))
                indices.append(bd.array(points, dtype=bd.int))
            plan.append((tuple(indices) + (component,), factors))
        return plan

    @staticmethod
    def gather(field, plan):
        samples = []
        for indices, factors in plan:
            values = field[indices]
            for factor in factors:
                values *= factor
            samples.append(values)
        return bd.stack(samples, -1)

    def full_field(self, field, electric):
        """Expand only on explicit request. Keep temporary storage to one component."""
        coordinates = tuple(np.arange(length) for length in self.full_shape)
        plan = self.sampling_plan(coordinates, electric, block=True)
        output = bd.zeros((*self.full_shape, 3), dtype=field.dtype)
        for component, (indices, factors) in enumerate(plan):
            output[..., component] = field[indices]
            for factor in factors:
                output[..., component] *= factor
        return output
