from .fiber import _Radial


class Cone(_Radial):
    """圆锥形（光纤）
    radius_lower: radius of lower side
    radius_upper: radius of upper side
    refractive_index: n
    length: 长度
    x,y,z: 位置坐标（中心）
    name: 名称
    axis: 'x', 'y', "z" 光纤沿哪个轴
    background_index：背景折射率
    priority: the priority of the waveguide( high index indicates high priority).
    """

    # TODO: not finished yet
    def __init__(self, length: int or float = None, x: int or float = None, y: int or float = None,
                 z: int or float = None,
                 radius_lower: int or float = None, radius_upper: int or float = None,
                 refractive_index: float = None,
                 name: str = "ellipsoid", axis: str = "z",
                 grid=None,
                 priority: int = 1) -> None:
        self._build(length, x, y, z, (radius_lower, radius_lower), (radius_upper, radius_upper),
                    refractive_index, name, axis, grid, priority)
        self.radius_lower, self.radius_upper = round(self._lower[0]), round(self._upper[0])
