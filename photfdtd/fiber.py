import numpy as np

import photfdtd.fdtd.backend as bd
from .waveguide import Waveguide


class _Radial(Waveguide):
    """Extrusions in native XYZ order. SI radii use each transverse spacing."""

    def _build(self, length, x, y, z, lower, upper, n, name, axis, grid, priority):
        self.axis = axis.lower()
        if self.axis not in ("x", "y", "z"):
            raise ValueError("axis must be x, y or z")
        w = "xyz".index(self.axis)
        self._transverse = [a for a in range(3) if a != w]
        spacing = [getattr(grid._grid, "grid_spacing_"+a) for a in "xyz"]
        self.length = int(grid._handle_unit([length], spacing[w])[0])
        if self.length <= 0:
            raise ValueError("Axial length must span at least one cell")

        def radii(pair):
            return tuple(float(value) if isinstance(value, (int, np.integer)) else
                         float(value)/spacing[a] for a, value in zip(self._transverse, pair))

        self._lower, self._upper = radii(lower), radii(upper)
        if not np.isfinite((*self._lower, *self._upper)).all() or min(*self._lower, *self._upper) < 0:
            raise ValueError("Invalid radius")
        if self._lower != self._upper and self.length < 2:
            raise ValueError("A taper requires two or more sections")
        radii_max = np.maximum(self._lower, self._upper)
        if min(radii_max) < 1 - 1e-10:
            raise ValueError("Radius is unresolved on the selected mesh")
        self.radius = round(max(radii_max))
        if getattr(self, "_square_envelope", False) and spacing[self._transverse[0]] == spacing[self._transverse[1]]:
            radii_max[:] = max(radii_max)
        size = [2*int(np.floor(r+1e-10)) + 1 for r in radii_max]
        size.insert(w, self.length)
        super().__init__(*size, x, y, z, 1, name, n, grid=grid, priority=priority)

    def _compute_permittivity(self):
        shape = (self.xlength, self.ylength, self.zlength)
        u, v = self._transverse
        w = "xyz".index(self.axis)
        a = np.arange(shape[u])[:, None] - shape[u]//2
        b = np.arange(shape[v])[None, :] - shape[v]//2

        def cross_section(r):
            if min(r) == 0:
                return (a == 0) & (b == 0)
            return (a/r[0])**2 + (b/r[1])**2 <= 1 + 1e-12

        if self._lower == self._upper:
            mask = np.expand_dims(cross_section(self._lower), w)
        else:
            mask = np.empty(shape, dtype=bool)
            slices = np.moveaxis(mask, w, 0)
            for section, r in zip(slices, np.linspace(self._lower, self._upper, self.length)):
                section[:] = cross_section(r)
        self._material_mask = bd.array(mask) != 0
        self.permittivity = bd.ones(shape) * self.background_index**2
        self.permittivity += self._material_mask * (self.refractive_index**2 - self.background_index**2)


class Circle(_Radial):
    def __init__(self, length: int or float = 100,
                 x: int or float = None, y: int or float = None, z: int or float = None,
                 radius: int or float = None,
                 refractive_index: int or float = None,
                 name: str = "fiber",
                 axis: str = "z",
                 grid=None,
                 priority: int = 1) -> None:
        self._build(length, x, y, z, (radius, radius), (radius, radius),
                    refractive_index, name, axis, grid, priority)


class Fiber(Circle):
    """光纤
    radius: list，表示从里到外每一层的半径
    refractive_index: list，表示从里到外每一层的折射率
    length: 长度
    x,y,z: 位置坐标（中心）
    name: 名称
    axis: 'x', 'y', "z" 光纤沿哪个轴
    background_index：背景折射率
    priority: the priority of the waveguide( high index indicates high priority).
    """

    # TODO: 渐变折射率光纤
    def __init__(self, length: int or float = 100, x: int or float = None, y: int or float = None,
                 z: int or float = None,
                 radius: list = [10, 40],
                 refractive_index: list = [3.47, 1.45],
                 name: str = "fiber", axis: str = "z",
                 grid=None,
                 priority: int = 1) -> None:
        if len(radius) == 0 or len(radius) != len(refractive_index):
            raise ValueError("Provide a refractive index for each concentric layer")
        self.radius, self.refractive_index = radius, refractive_index
        self.grid, self.name, self.axis, self.priority = grid, name, axis.lower(), priority
        self._internal_objects = []
        previous = None
        for i, (r, n) in enumerate(zip(radius, refractive_index)):
            layer = Circle(length, x, y, z, r, n, f"{name}_{len(radius)-i}", axis, grid, priority)
            if previous is not None and any(a <= b for a, b in zip(layer._lower, previous)):
                raise ValueError("Fiber radii must increase from core to jacket")
            previous = layer._lower
            # Equal-priority media are resolved first-registered first.
            self._internal_objects.append(layer)
        outer = self._internal_objects[-1]
        self.length = outer.length
        for key in ("xlength", "ylength", "zlength", "x_center", "y_center", "z_center"):
            setattr(self, key, getattr(outer, key))
        self.x, self.y, self.z = self.x_center, self.y_center, self.z_center
