from .waveguide import Waveguide
import numpy as np
import photfdtd.fdtd.backend as bd


class Sbend(Waveguide):
    """
    s波导代码，继承自waveguide
    xlength: x跨度，+-号控制波导方向
    ylength: 厚度
    zlength: 长度
    x,y,z: 中心坐标 (若希望x,y,z为波导起始位置，把center_postion设为False)
    width：波导宽度
    refractive_index: 折射率
    grid: grid
    priority: the priority of the waveguide( high index indicates high priority).
    """
    # TODO: 像Rsoft里那样设置sbend。The settings of Sbend should be like that in Rsoft.
    def __init__(
            self,
            xlength: int or float = None,
            ylength: int or float = None,
            zlength: int or float = None,
            x: int or float = None,
            y: int or float = None,
            z: int or float = None,
            width: int or float = 20,
            name: str = "sbend",
            refractive_index: float = 3.47,
            grid=None,
            center_postion: bool = True,
            direction: int = None,
            priority: int = 1
    ) -> None:
        xlength, width, x= grid._handle_unit([xlength, width, x], grid_spacing=grid._grid.grid_spacing_x)
        ylength, y = grid._handle_unit([ylength, y], grid_spacing=grid._grid.grid_spacing_y)
        zlength, z = grid._handle_unit([zlength, z], grid_spacing=grid._grid.grid_spacing_z)
        if direction is None:
            direction = -1 if xlength < 0 else 1
        xlength = abs(xlength)
        if direction not in (-1, 1) or not 0 < width <= xlength or zlength < 1:
            raise ValueError("An S-bend requires direction +1 or -1 and a resolved width and length")
        self.direction = direction
        if not center_postion:
            if x is None or z is None:
                raise ValueError("Specify x and z for an entrance-centred S-bend")
            # Already integer cell coordinates. Passing a float to Waveguide
            # here would convert the coordinates from metres a second time.
            x = x - width//2 - (xlength-width if direction < 0 else 0) + xlength//2
            z = z + zlength//2
        super().__init__(xlength, ylength, zlength, x, y, z, width, name, refractive_index, grid=grid, priority=priority)

    def _compute_permittivity(self):
        # Preserve the specified transverse width at every z sample.
        u = np.linspace(0., 1., self.zlength)
        offset = np.rint(.5*(self.xlength-self.width)*(1-np.cos(np.pi*u))).astype(int)
        if self.direction < 0:
            offset = self.xlength-self.width-offset
        x = np.arange(self.xlength)[:, None, None]
        mask = (x >= offset) & (x < offset+self.width)
        self._material_mask = bd.array(mask) != 0
        self.permittivity = bd.ones((self.xlength, self.ylength, self.zlength))*self.background_index**2
        self.permittivity += self._material_mask*(self.refractive_index**2-self.background_index**2)
