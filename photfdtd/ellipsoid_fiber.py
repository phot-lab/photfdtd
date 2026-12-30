from .fiber import _Radial


class Ellipsoid(_Radial):
    """椭圆形（光纤）
    a: int or float，long semi-axis
    b: int or float, short semi-axis
    refractive_index: n
    length: 长度
    x,y,z: 位置坐标（中心）
    name: 名称
    axis: 'x', 'y', "z" 光纤沿哪个轴
    priority: the priority of the waveguide( high index indicates high priority).
    """

    def __init__(self, length: int or float = None, x: int or float = None, y: int or float = None,
                 z: int or float = None,
                 a: int or float = None, b: int or float = None,
                 refractive_index: float = None,
                 name: str = "ellipsoid", axis: str = "z",
                 grid=None,
                 priority: int = 1) -> None:
        self._square_envelope = True
        self._build(length, x, y, z, (a, b), (a, b), refractive_index, name, axis, grid, priority)
        self.a, self.b = map(round, self._lower)

