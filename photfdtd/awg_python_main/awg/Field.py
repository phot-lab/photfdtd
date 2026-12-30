from .core import *
import numpy as np
from tabulate import tabulate

def DataFormat(D,sz):# 数据格式化函数
    if len(D) == 0:
        D = np.zeros(sz, dtype = complex)[0]# 如果数据为空，返回一个零矩阵
        return D

    shape_D = [1]

    if np.shape(D)[0]> 1:# 如果 D 的第一维大于 1
        try:
            shape_D = [len(i) for i in D]# 尝试获取 D 的每一维的长度
        except TypeError:
            shape_D.append(len(D))# 如果 D 不能被迭代，添加 D 的长度
    else:
        shape_D.append(np.shape(D)[0])# 如果 D 是一维数组，添加它的长度

    s =[]

    for i in sz:
        if i > 1:
            s.append(True)
        else:
            s.append(False)

    if False not in s:# 检查输入数据和坐标点是否匹配
        if shape_D != sz:
            print(f"Shape of D: {shape_D}, Expected shape: {sz}")
            raise ValueError("Wrong data format. The field must contain the same number of rows as the y-coordinate points and the same number of columns as the x-coordinate points.")
        if len(D) != max(sz):
            raise ValueError("Wrong data format. Expecting field data to be the same size as the coordinate elements.")

    return D

class Field:
    """
    INPUT:

    X - Coordinate data, one of:
        vector  - A one dimensional vector of x coordinates.
        cell	- A cell array containing x and y coordinates: {x, y}.
            Note: for representing only y coordinates, pass a
            cell array of the form {[], y}.

    E - Electric field data.
    H - (optional) magnetic field data. Both of these fields can be
        one of:
            vector  - A one dimensional vector of data points. In this
                case, the data will be mapped to the x-component
                of the field by default.
            cell	- A cell array containing x, y and z component data
                in the form: {Ux, Uy, Uz}. For omitting data of
                certain components, use empty arrays. For example
                H = {[],Hy,[]}.
    """
    """
    输入：
    X - 坐标数据，可以是以下其中之一：
        - 向量：一个包含 x 坐标的一维向量。
        - 单元格：一个包含 x 和 y 坐标的单元格数组：{x, y}。
            注意：如果仅表示 y 坐标，传入格式为 {[], y}。

    E - 电场数据。
    H - （可选）磁场数据。电场和磁场数据都可以是以下之一：
        - 向量：一个包含数据点的一维向量，默认映射到场的 x 分量。
        - 单元格：一个包含 x、y 和 z 分量数据的单元格数组，格式为 {Ux, Uy, Uz}。如果某个分量数据缺失，可以使用空数组。例如 H = {[], Hy, []}。
    """
    def __init__(self, X, E, H=None):
        """Real coordinates and complex phasors. A 2-D field uses [y, x].

        For scalar E/H, the pair denotes Ex and Hy. Electric-only data
        represent a scalar envelope with density |E|^2, in relative units.
        """
        xy = X if isinstance(X, tuple) else (X,)
        if len(xy) not in (1, 2) or any(not np.isrealobj(a) for a in xy):
            raise ValueError("Specify x or (x, y) with real coordinates")
        self._x, self._y = (np.array(a, dtype=float, copy=True) for a in (xy[0], xy[1] if len(xy)>1 else []))
        for a in (self._x, self._y):
            if a.ndim != 1 or np.any(np.diff(a) <= 0) or not np.isfinite(a).all():
                raise ValueError("Coordinates must be finite, increasing vectors")
        self.dimens = int(self._x.size>0) + 2*int(self._y.size>0)
        if not self.dimens:
            raise ValueError("At least one coordinate vector must be supplied")
        self.Xdata = [self._x, self._y]
        shape = tuple(v.size for v in (self._y, self._x) if v.size)
        self.scalar = not isinstance(E, tuple) and not isinstance(H, tuple)
        def components(data, magnetic=False):
            parts = data if isinstance(data, tuple) else (None, data) if magnetic else (data,)
            if len(parts) > 3:
                raise ValueError("Expected at most 3 components")
            output = []
            for part in parts+(None,)*(3-len(parts)):
                if part is None or not np.size(part):
                    output.append(np.zeros(shape, complex))
                elif np.shape(part) == shape:
                    output.append(np.array(part, complex, copy=True))
                else:
                    raise ValueError(f"Field shape must be {shape}")
            return tuple(output)
        self.Edata = components(E)
        self.Hdata = components(H, True)
        self._has_magnetic = any(a is not None and np.size(a) for a in
                                 (H if isinstance(H, tuple) else (H,)))
        self._Ex, self._Ey, self._Ez = self.Edata
        self._Hx, self._Hy, self._Hz = self.Hdata

    def poynting(self):
        if self.hasMagnetic():
            return .5*np.real(self.Ex*self.Hy.conj() - self.Ey*self.Hx.conj())
        return sum(abs(a)**2 for a in self.Edata)

    def power(self):
        result = self.poynting()
        if self.hasX():
            result = trapezoid(result, self._x, axis=-1)
        if self.hasY():
            result = trapezoid(result, self._y)
        return result

    def normalize(self, P=1):
        initial = self.power()
        if initial <= 0 or P < 0 or not np.isfinite([initial, P]).all():
            raise ValueError("Cannot normalize a nonpositive or nonfinite power")
        scale = np.sqrt(P/initial)
        for a in self.Edata + self.Hdata:
            a *= scale
        return self

    def hasElectric(self):
        """
        Look if any electric field is define.返回是否定义了电场数据。
        """
        return bool(np.any([self.Edata]))

    def hasMagnetic(self):
        """
        Look if any magnetic field is define. 返回是否定义了磁场数据。
        """
        return self._has_magnetic


    def getMagnitudeE(self):
        """
        Return the electric field magnitude.返回电场的幅度（根方差）。
        """
        return [
            sum(abs(self.Edata[j][i]) ** 2 for j in range(len(self.Edata))) ** 0.5
            for i in range(len(self.Edata[0]))
        ]

    def getMagnitudeH(self):
        """
        Return the magnetic field magnitude.返回磁场的幅度（根方差）。
        """
        return [
            sum(abs(self.Hdata[j][i]) ** 2 for j in range(len(self.Hdata))) ** 0.5
            for i in range(len(self.Hdata[0]))
        ]

    def isScalar(self):
        """
        Look if there is only one component field.返回是否为标量场。
        """
        return self.scalar

    def hasX(self):
        """
        Look if there is any field dendity over X.返回是否定义了电场的 x 分量。
        """
        return self.dimens in [1, 3]

    def hasY(self):
        """
        Look if there is any field density over Y.返回是否定义了电场的 y 分量。
        """
        return self.dimens in [2, 3]

    def isBidimensional(self):
        """
        Look if there are X and Y field density.
        """
        return self.dimens >2

    def isElectroMagnetic(self):
        """
        Look if there is electric and magnetic field.
        """
        return self.hasElectric() and self.hasMagnetic()

    def getSize(self):
        """
        Return the field size.
        """
        return [max([1,1][i],[len(self._y),len(self._x)][i]) for i in range(2)]

    def offsetCoordinates(self,dx = 0,dy = 0):#将 self.Xdata 中的坐标点偏移 dx 和 dy
        self._x += dx
        self._y += dy
        return self

    def __str__(self):
        x = f"[{self.Xdata[0][0]},...,{self.Xdata[0][-1]}]" if self.hasX() else "None"
        y = f"[{self.Xdata[1][0]},...,{self.Xdata[1][-1]}]" if self.hasY() else "None"
        return tabulate([['X', x, "X values"], ['Y', y, "Y values"],
                    ['E', np.shape(self.E), "Electrical field shape"],['H', np.shape(self.H), "Magnetic field shape"]], headers=['parameters', 'Value', 'definition'])




    ### Define getter and setter for the Field object ###

    @property
    def x(self):
        return self.Xdata[0]

    @property
    def y(self):
        return self.Xdata[1]

    @property
    def E(self):
        return self.Ex if self.isScalar() else self.Edata

    @property
    def Ex(self):
        return self.Edata[0]

    @property
    def Ey(self):
        return self.Edata[1]

    @property
    def Ez(self):
        return self.Edata[2]

    @property
    def H(self):
        return self.Hy if self.isScalar() else self.Hdata

    @property
    def Hx(self):
        return self.Hdata[0]

    @property
    def Hy(self):
        return self.Hdata[1]

    @property
    def Hz(self):
        return self.Hdata[2]
