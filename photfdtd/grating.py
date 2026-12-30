from .tff import TFF
from numbers import Integral


class Grating(TFF):
    """ Grating"""

    # TODO: 方向耦合器之间加两个直波导，可以添加热光系数，或者Y分支
    def __init__(self,
                 xlength: int or float = 71,
                 ylength: int or float = 1,
                 zlength: int or float = 20,
                 x: int or float = None,
                 y: int or float = None,
                 z: int or float = None,
                 duty_cyle: float = 0.5,
                 n_periods: int = 5,
                 period: int or float = 400e-9,
                 refractive_index: float = None,
                 grid=None,
                 axis: str = "z",
                 name: str = "Grating",
                 priority: int = 1
                 ) -> None:
        if axis not in ("x", "y", "z") or not 0 < duty_cyle < 1:
            raise ValueError("Require axis x/y/z and duty in (0, 1)")
        if not isinstance(n_periods, Integral) or n_periods < 1:
            raise ValueError("Period count must be a positive integer")
        spacing = getattr(grid._grid, "grid_spacing_" + axis)
        cells = int(grid._handle_unit([period], spacing)[0])
        high = round(cells * duty_cyle)
        if not 0 < high < cells:
            raise ValueError("Each part of a period must span at least one cell")
        super().__init__(xlength, ylength, zlength, x, y, z,
                         low_index=grid.background_index,
                         high_index=refractive_index,
                         dl=cells - high,
                         dh=high,
                         layers=n_periods * 2,
                         axis=axis,
                         name=name,
                         grid=grid,
                         priority=priority)
