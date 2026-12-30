import math
from numbers import Integral
from .fiber import Circle


class Hexagonal_PC(Circle):
    """六边形方格光子晶体(Hexagonal Photonic Crystal)
    n_side: number of crystals on each side of the hexagon
    number: number of layers. If set, H_number will be no longer required,
            H_number = n_side - number
    H_number: number of rings missing that form a cavity
    zlength: height of each crystal
    a: lattice constant 晶格常数，在本结构中是光子晶体中心的间距
    radius: radius of the crystals
    x,y,z: 中心坐标
    refractive_index: 折射率
    name: 名称
    background_index: 环境折射率
    priority: the priority of the waveguide( high index indicates high priority).
    """
    def __init__(
            self,
            n_side: int = None,
            number: int = None,
            H_number: int = None,
            zlength: int or float = None,
            a: int or float= None,
            radius: int or float= None,
            x: int or float = None,
            y: int or float = None,
            z: int or float = None,
            refractive_index: float = 3.47,
            name: str = "arc",
            grid=None,
            priority: int = 1
    ) -> None:
        # TODO: FIXME: NOTE: python中赋值后面加逗号代表创建元组
        if number:
            H_number = n_side - number
        self.n_side = n_side
        self.H_number = 0 if H_number is None else H_number
        if not 0 <= self.H_number < self.n_side:
            raise ValueError("Invalid cavity size")
        g = grid._grid
        x = grid._handle_unit([x], g.grid_spacing_x)[0]
        y = grid._handle_unit([y], g.grid_spacing_y)[0]
        self.zlength, z = grid._handle_unit([zlength, z], g.grid_spacing_z)
        self.a = float(a) if isinstance(a, Integral) else a/g.grid_spacing_x
        self._row_pitch = float(a) if isinstance(a, Integral) else a/g.grid_spacing_y
        self.radius = radius
        if x == None:
            # 如果没设置x，自动选仿真区域中心If x not set, choose the center of grid
            x = int(grid._grid_xlength / 2)
        if y == None:
            y = int(grid._grid_ylength / 2)
        if z == None:
            z = int(grid._grid_zlength / 2)
        self.x, self.x_center = x, x
        self.y, self.y_center = y, y
        self.z, self.z_center = z, z
        self.refractive_index = refractive_index
        self.name = name
        self.grid = grid
        self.priority = priority

        self._set_objects()

    def _set_objects(self):
        self._internal_objects = []
        for i in range(1-self.n_side, self.n_side):
            nx = 2*self.n_side-1-abs(i)
            y = self.y + round(i * self._row_pitch * math.sqrt(3) / 2)
            for col in range(nx):
                j = col - (nx-1)/2
                if abs(i) < self.H_number and abs(j) < self.H_number-abs(i)/2:
                    continue
                x = self.x + round(j * self.a)
                layer = Circle(radius=self.radius, length=self.zlength, x=x, y=y, z=self.z,
                               refractive_index=self.refractive_index,
                               name=f"{self.name}_circle_{len(self._internal_objects)}",
                               axis="z", grid=self.grid, priority=self.priority)
                self._internal_objects.append(layer)



