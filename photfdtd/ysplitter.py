from .waveguide import Waveguide
from . import sbend
import numpy as np
import photfdtd.fdtd.backend as bd


class Taper(Waveguide):
    """inverse taper
    梯形（锥形）耦合部分代码，继承自waveguide
    xlength/xlength_upper: 远处x宽度
    width/xlength_lower：近处x宽度
    ylength: 高度
    zlength: 长度
    x,y,z: 中心坐标
    refractive_index:折射率
    priority: the priority of the waveguide( high index indicates high priority)
    """

    def __init__(
            self,
            xlength_upper: int or float = None,
            xlength_lower: int or float = None,
            xlength: int or float = 40,
            width: int or float = 20,
            ylength: int or float = 40,
            zlength: int or float = 20,
            x: int or float = None,
            y: int or float = None,
            z: int or float = None,
            name: str = "taper",
            refractive_index: float = 3.47,
            grid=None,
            priority: int = 1
    ):
        if xlength_upper == None:
            xlength_upper = xlength
        if xlength_lower == None:
            xlength_lower = width

        xlength_upper, xlength_lower = grid._handle_unit(
            [xlength_upper, xlength_lower], grid._grid.grid_spacing_x)
        if min(xlength_upper, xlength_lower) < 1:
            raise ValueError("Both taper widths must span at least one cell")
        xlength = max(xlength_upper, xlength_lower)
        width = min(xlength_upper, xlength_lower)
        self.direction = bool(xlength_upper >= xlength_lower)
        # else:
        #     xlength = xlength_low
        #     width = xlength_high
        #     self.direction = -1
        super().__init__(xlength, ylength, zlength, x, y, z, width, name, refractive_index, grid=grid, priority=priority)

    def _compute_permittivity(self):
        if self.zlength < 1:
            raise ValueError("Taper length must span at least one cell")
        widths = np.rint(np.linspace(self.width, self.xlength, self.zlength)).astype(int)
        if not self.direction:
            widths = widths[::-1]
        # Tie-breaking at a half cell agrees with Waveguide's integer
        # centre convention, including a one-cell entrance.
        low = self.xlength//2-widths//2
        x = np.arange(self.xlength)[:, None, None]
        self._material_mask = bd.array((x >= low) & (x < low+widths)) != 0
        self.permittivity = bd.ones((self.xlength, self.ylength, self.zlength))*self.background_index**2
        self.permittivity += self._material_mask*(self.refractive_index**2-self.background_index**2)


class Ysplitter(Waveguide):
    """
    Ysplitter or Ybranch, cascaded by a Taper and 2 Sbends
    Y分支波导，由一段直波导，一个梯形taper，两个S波导组成
    x, y, z：taper中心坐标
    xlength: 区域x方向全长,
    ylength: 区域y方向全长/厚度,
    zlength: 区域x方向全长/长度,
    direction=1：1: splitter, -1: combiner
    width：直波导宽度
    name：名称
    refractive_index：折射率
    zlength_waveguide: 矩形区域z方向长度，
    xlength_taper：taper x方向长度,
    xlength_sbend：Sbend x方向长度,
    zlength_taper：taper z方向长度,
    zlength_sbend：Sbend z方向长度,
    width_sbend: sbend的波导宽度,
    priority: the priority of the waveguide( high index indicates high priority)
    """
    # TODO: 两端不一样的波导
    # TODO: 插入损耗，单波导处等光稳定计算输入
    def __init__(
            self,
            xlength: int or float = None,
            ylength: int or float = None,
            zlength: int or float = None,
            x: int or float = None,
            y: int or float = None,
            z: int or float = None,
            direction: int = 1,
            width: int or float = None,
            name: str = "ysplitter",
            refractive_index: float = 3.47,
            xlength_taper: int or float = 40,
            xlength_sbend: int or float = None,
            zlength_taper: int or float = 40,
            zlength_waveguide: int or float = 80,
            zlength_sbend: int or float = None,
            width_sbend: int or float = 20,
            grid=None,
            priority: int = 1
    ):
        xlength, width, xlength_taper, width_sbend, xlength_sbend = grid._handle_unit(
                [xlength, width, xlength_taper, width_sbend, xlength_sbend],
                grid_spacing=grid._grid.grid_spacing_x)
        ylength = grid._handle_unit([ylength], grid_spacing=grid._grid.grid_spacing_y)[0]
        zlength, zlength_waveguide, zlength_taper, zlength_sbend = \
            grid._handle_unit(
                [zlength, zlength_waveguide, zlength_taper, zlength_sbend],
                grid_spacing=grid._grid.grid_spacing_z)
        self.direction = direction
        self.zlength_waveguide = zlength_waveguide
        self.zlength_taper = zlength_taper
        self.xlength_taper = xlength_taper

        if zlength_sbend is not None:
            self.zlength_sbend = zlength_sbend
            zlength = self.zlength_waveguide + self.zlength_taper + self.zlength_sbend
        else:
            self.zlength_sbend = zlength - zlength_waveguide - zlength_taper
        if xlength_sbend is not None:
            self.xlength_sbend = xlength_sbend
            xlength = self.xlength_sbend * 2 - width_sbend * 2 + xlength_taper
        else:
            self.xlength_sbend = int(xlength / 2 - xlength_taper / 2 + width_sbend + 0.5)
        self.width_sbend = width_sbend

        super().__init__(xlength, ylength, zlength, x, y, z,
                         width, name, refractive_index, grid=grid, reset_xyz=False, priority=priority)

    def _set_objects(self):
        """Adjacent half-open intervals with exactly mirrored z order."""
        if self.direction not in (1, -1):
            raise ValueError("Y splitter direction must be +1 or -1")
        forward = self.direction == 1
        taper_start = self.z-self.zlength_taper//2
        taper_stop = taper_start+self.zlength_taper
        stem = taper_start-self.zlength_waveguide if forward else taper_stop
        branches = taper_stop if forward else taper_start-self.zlength_sbend
        common = dict(grid=self.grid, y=self.y, ylength=self.ylength,
                      priority=self.priority, refractive_index=self.refractive_index)
        guide = Waveguide(xlength=self.width, zlength=self.zlength_waveguide,
                          x=self.x, z=stem+self.zlength_waveguide//2,
                          name=self.name+"_waveguide", **common)
        taper = Taper(xlength_upper=self.xlength_taper if forward else self.width,
                      xlength_lower=self.width if forward else self.xlength_taper,
                      zlength=self.zlength_taper, x=self.x, z=self.z,
                      name=self.name+("_taper" if forward else "_trapezoid"), **common)
        low = self.x-self.xlength_taper//2
        starts = (low+self.xlength_taper-self.width_sbend, low+self.width_sbend-self.xlength_sbend)
        self._internal_objects = [guide, taper]
        for i, start in enumerate(starts):
            self._internal_objects.append(sbend.Sbend(
                xlength=self.xlength_sbend, zlength=self.zlength_sbend,
                x=start+self.xlength_sbend//2, z=branches+self.zlength_sbend//2,
                direction=self.direction if i==0 else -self.direction,
                width=self.width_sbend, name=f"{self.name}_sbend{i+1}", **common))
