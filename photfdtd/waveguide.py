# import numpy as bd
from copy import copy
import photfdtd.fdtd as fdtd
import photfdtd.fdtd.backend as bd


# from .grid import Grid

class Waveguide:
    """
    矩形波导
    xlength:
    ylength:
    zlength:
    x,y,z: 中心位置坐标
    width：波导宽度(在矩形波导中，波导宽度没有意义，它只是作为父类保留这个参数)
    refractive_index: 折射率
    background_index: 环境折射率
    name:名称
    priority: the priority of the waveguide( high index indicates high priority)
    """

    def __init__(
            self,
            xlength: int or float = 1,
            ylength: int or float = 1,
            zlength: int or float = 1,
            x: int or float = None,
            y: int or float = None,
            z: int or float = None,
            width: int or float = None,
            name: str = "waveguide",
            refractive_index: float = None,
            material: str = None,
            reset_xyz: bool = True,
            grid=None,
            priority: int = 1
    ) -> None:
        if x == None:
            # If x not set, choose the center of grid. 如果没设置x，自动选仿真区域中心
            x = int(grid._grid_xlength / 2)
        if y == None:
            y = int(grid._grid_ylength / 2)
        if z == None:
            z = int(grid._grid_zlength / 2)

        xlength, x, = grid._handle_unit([xlength, x], grid_spacing=grid._grid.grid_spacing_x)
        ylength, y, = grid._handle_unit([ylength, y], grid_spacing=grid._grid.grid_spacing_y)
        zlength, z, = grid._handle_unit([zlength, z], grid_spacing=grid._grid.grid_spacing_z)
        width = grid._handle_unit([width], grid_spacing=grid._grid.grid_spacing_x)[0]
        self.xlength = xlength
        self.ylength = ylength
        self.zlength = zlength

        # save the center position保存中心
        self.x_center = copy(x)
        self.y_center = copy(y)
        self.z_center = copy(z)

        if reset_xyz:
            self.x = self.x_center - int(xlength / 2)
            self.y = self.y_center - int(ylength / 2)
            self.z = self.z_center - int(zlength / 2)
        else:
            self.x = copy(x)
            self.y = copy(y)
            self.z = copy(z)

        if not width:
            self.width = self.xlength
        else:
            self.width = width
        self.name = name
        self.refractive_index = refractive_index
        self.background_index = grid.background_index

        self.grid = grid

        self.priority = priority

        self._compute_permittivity()
        self._set_objects()
        self._compute_priority()

    def _compute_permittivity(self):
        """计算介电常数矩阵"""
        permittivity = bd.zeros((self.xlength, self.ylength, self.zlength))
        permittivity += self.refractive_index ** 2

        self.permittivity = permittivity

    def _compute_priority(self):
        # TODO: there is something wrong with these codes, if the core of fiber has a n equals to the background n, error would occur,
        # I don't know how to handle it right now, but this can be solved by setting the n a little larger (0.00001) than background n. - Tao Jia

        # the priority matrix of the waveguide
        for obj in self._internal_objects:
            if hasattr(obj, "permittivity"):
                mask = getattr(obj, "_material_mask", None)
                if mask is None:
                    mask = obj.permittivity == obj.refractive_index ** 2
                obj.priority_matrix = (mask * obj.priority)
                if obj.priority_matrix.shape != obj.permittivity.shape:
                    obj.priority_matrix = obj.priority_matrix * bd.ones(obj.permittivity.shape)

    def _set_objects(self):
        self._internal_objects = [self]


    """为了测试torch暂时注释"""
    # @staticmethod
    # def remove_zero_slices(matrix):
    #     # TODO: np转成bd
    #     # Delete all-zero 2D slices, xx, yy, zz represents the new matrix's position in the original matrix
    #     shape = matrix.shape
    #     if len(shape) == 2:
    #
    #         non_zero_rows = bd.any(matrix != 0, axis=1)
    #         non_zero_columns = bd.any(matrix != 0, axis=0)
    #         # 使用布尔掩码筛选原始矩阵
    #         matrix = matrix[non_zero_rows][:, non_zero_columns]
    #         xx_position, yy_position = bd.where(non_zero_rows), bd.where(non_zero_columns)
    #
    #         zz_position = [0]
    #
    #     else:
    #
    #         zero_slices_x = bd.where(bd.all(matrix == 0, axis=(1, 2)))
    #         zero_slices_y = bd.where(bd.all(matrix == 0, axis=(0, 2)))
    #         zero_slices_z = bd.where(bd.all(matrix == 0, axis=(0, 1)))
    #
    #         matrix = bd.delete(matrix, zero_slices_x, axis=0)
    #         matrix = bd.delete(matrix, zero_slices_y, axis=1)
    #         matrix = bd.delete(matrix, zero_slices_z, axis=2)
    #         xx_position = bd.delete(bd.arange(shape[0]), zero_slices_x)
    #         yy_position = bd.delete(bd.arange(shape[1]), zero_slices_y)
    #         zz_position = bd.delete(bd.arange(shape[2]), zero_slices_z)
    #
    #     return matrix, xx_position, yy_position, zz_position
    #
    # def rotate_X(self, angle: float = None, center: list = None, angle_unit: bool = True):
    #     self._rotate_(angle, center, angle_unit, "x")
    #     self._compute_priority()
    #
    def rotate_Y(self, angle, center=None, angle_unit=True):
        """Rotate a primitive in its XZ plane, as used by the AWG constructors.

        Angles follow the array convention (positive Z rotates towards -X).
        Nearest-neighbour sampling preserves the assigned material values.
        """
        import math
        import numpy as np
        from scipy.ndimage import affine_transform

        if len(self._internal_objects) != 1 or self._internal_objects[0] is not self:
            raise ValueError("Rotate the component primitives individually")
        degrees = angle if angle_unit else math.degrees(angle)
        radians = math.radians(degrees)
        cx, cz = self.x + self.xlength // 2, self.z + self.zlength // 2
        px, _, pz = center if center is not None else (cx, self.y, cz)
        spacing = np.array([getattr(self.grid._grid, "grid_spacing_"+a) for a in "xyz"])
        dx, dz = (cx - px)*spacing[0], (cz - pz)*spacing[2]
        self.x_center = round(px + (dx * math.cos(radians) - dz * math.sin(radians))/spacing[0])
        self.z_center = round(pz + (dz * math.cos(radians) + dx * math.sin(radians))/spacing[2])
        values = self.permittivity
        data = values if isinstance(values, np.ndarray) else values.detach().cpu().numpy()
        c, s = math.cos(radians), math.sin(radians)
        rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        size = np.ceil((abs(rotation) @ (data.shape*spacing))/spacing - 1e-10).astype(int)
        pullback = rotation.T * spacing[None, :] / spacing[:, None]
        offset = (np.asarray(data.shape)-1)/2 - pullback @ ((size-1)/2)
        def resample(volume, outside):
            return affine_transform(volume, pullback, offset=offset, output_shape=tuple(size),
                                    order=0, mode="grid-constant", cval=outside, prefilter=False)
        rotated = resample(data, self.background_index**2)
        if hasattr(self, "_material_mask"):
            mask = self._material_mask
            raw = mask if isinstance(mask, np.ndarray) else mask.detach().cpu().numpy()
            transformed = resample(np.broadcast_to(raw, data.shape), False)
            self._material_mask = transformed if isinstance(mask, np.ndarray) else mask.new_tensor(transformed)
        self.permittivity = rotated if isinstance(values, np.ndarray) else values.new_tensor(rotated)
        self.xlength, self.ylength, self.zlength = rotated.shape
        self.x = self.x_center - self.xlength // 2
        self.z = self.z_center - self.zlength // 2
        self._compute_priority()
    #
    # def rotate_Z(self, angle: float = None, center: list = None, angle_unit: bool = True):
    #     self._rotate_(angle, center, angle_unit, "z")
    #     self._compute_priority()
    #
    # def _rotate_(self, angle: float = None, center: list = None, angle_unit: bool = True, axis: str = None):
    #     """
    #     Rotate a waveguide around the z-axis on x-y plane
    #     @param angle_unit: bool, default to True. False if using radian unit
    #     @param angle: Angle of rotation with respect to the positive direction of the x-axis
    #     @param center: Center position of rotation (on simulation region coordinate), if not given, it will be the center of waveguide.
    #     """
    #     # 分清楚以仿真区域坐标系、center坐标系和波导原点坐标系
    #     if not angle:
    #         pass
    #     matrix = self.permittivity
    #     shape = matrix.shape
    #     if center:
    #         center[0] = self.grid._handle_unit([center[0]], grid_spacing=self.grid._grid.grid_spacing_x)[0]
    #         center[1] = self.grid._handle_unit([center[1]], grid_spacing=self.grid._grid.grid_spacing_y)[0]
    #         center[2] = self.grid._handle_unit([center[2]], grid_spacing=self.grid._grid.grid_spacing_z)[0]
    #         center = [center[0] - self.x, center[1] - self.y, center[2] - self.z]
    #     elif center is None:
    #         # 这里的center是波导原点坐标系，输入的center也是
    #         center = bd.array([shape[0] // 2, shape[1] // 2, shape[2] // 2])
    #
    #     # 角度转弧度
    #     if angle_unit:
    #         angle = bd.radians(angle)
    #
    #     # Rotation matrix 创建绕 z 轴的旋转矩阵
    #     if axis == "z":
    #         rotation_matrix = bd.array([[bd.cos(angle), -bd.sin(angle), 0],
    #                                     [bd.sin(angle), bd.cos(angle), 0],
    #                                     [0, 0, 1]])
    #     elif axis == "y":
    #         rotation_matrix = bd.array([[bd.cos(angle), 0, -bd.sin(angle)],
    #                                     [0, 1, 0],
    #                                     [bd.sin(angle), 0, bd.cos(angle)]])
    #     elif axis == "x":
    #         rotation_matrix = bd.array([[1, 0, 0],
    #                                     [0, bd.cos(angle), -bd.sin(angle)],
    #                                     [0, bd.sin(angle), bd.cos(angle)]])
    #     else:
    #         raise ValueError("Parameter 'axis' need to be set")
    #     # Coordinates relative to center相对坐标 center坐标系
    #     relative_coords = bd.array(bd.meshgrid(range(shape[0]), range(shape[1]), range(shape[2]))).T.reshape(-1, 3)
    #     relative_coords -= center
    #
    #     # Rotate  rotated_coords也是center坐标系
    #     rotated_coords = bd.empty_like(relative_coords)
    #     for i in range(relative_coords.shape[0]):
    #         rotated_coords[i] = rotation_matrix @ relative_coords[i]
    #     #
    #     # []内应该是center坐标系下center的坐标, 这一步代码完成后center_changed是
    #     # center 旋转之后在center坐标系下的新坐标
    #     center_changed = rotation_matrix @ [self.x_center - self.x - center[0], self.y_center - self.y - center[1],
    #                                         self.z_center - self.z - center[2]]
    #     #  center_changed现在成为了center的变化量，与center无关,
    #     center_changed -= [self.x_center - self.x - center[0], self.y_center - self.y - center[1],
    #                        self.z_center - self.z - center[2]]
    #
    #     # Note the min indexes and make the min coordinate equals 0
    #     self.x_changed, self.y_changed, self.z_changed = min(rotated_coords[:, 0]), min(rotated_coords[:, 1]), min(
    #         rotated_coords[:, 2])
    #
    #     rotated_coords[:, 0] -= self.x_changed
    #     rotated_coords[:, 1] -= self.y_changed
    #     rotated_coords[:, 2] -= self.z_changed
    #
    #     relative_coords += center
    #
    #     # Mapping the rotated coordinates according to the original matrix 将旋转后的坐标映射到新矩阵
    #     rotated_matrix = bd.zeros(
    #         [max(abs(rotated_coords[:, 0])) + 1, max(abs(rotated_coords[:, 1])) + 1,
    #          max(abs(rotated_coords[:, 2])) + 1],
    #         dtype=matrix.dtype)
    #     for i in range(len(rotated_coords)):
    #         x, y, z = rotated_coords[i]
    #         rotated_matrix[x, y, z] = matrix[relative_coords[i, 0], relative_coords[i, 1], relative_coords[i, 2]]
    #     # Fill the blank holes
    #     for i in range(rotated_matrix.shape[0]):
    #         for j in range(rotated_matrix.shape[1]):
    #             for k in range(rotated_matrix.shape[2]):
    #                 if rotated_matrix[i, j, k] == 0:
    #                     # if all([rotated_matrix[i - 1, j, k] != 0, rotated_matrix[i + 1, j, k] != 0,
    #                     #         rotated_matrix[i, j - 1, k] != 0, rotated_matrix[i, j + 1, k] != 0]):
    #                     #     rotated_matrix[i, j, k] += (rotated_matrix[i - 1, j, k] + rotated_matrix[i + 1, j, k] +
    #                     #                                 rotated_matrix[i, j - 1, k]
    #                     #                                 + rotated_matrix[i, j + 1, k]) / 4
    #                     if i + 1 < rotated_matrix.shape[0] and all(
    #                             [rotated_matrix[i - 1, j, k] != 0, rotated_matrix[i + 1, j, k] != 0]):
    #                         rotated_matrix[i, j, k] += (rotated_matrix[i - 1, j, k] + rotated_matrix[
    #                             i + 1, j, k]) / 2
    #                     elif j + 1 < rotated_matrix.shape[1] and all(
    #                             [rotated_matrix[i, j - 1, k] != 0, rotated_matrix[i, j + 1, k] != 0]):
    #                         rotated_matrix[i, j, k] += (rotated_matrix[i, j - 1, k] + rotated_matrix[
    #                             i, j + 1, k]) / 2
    #                     elif k + 1 < rotated_matrix.shape[2] and all(
    #                             [rotated_matrix[i, j, k - 1] != 0, rotated_matrix[i, j, k + 1] != 0]):
    #                         rotated_matrix[i, j, k] += (rotated_matrix[i, j, k - 1] + rotated_matrix[
    #                             i, j, k + 1]) / 2
    #     # remove all-zero slices to reduce matrix's size
    #     rotated_matrix = self.remove_zero_slices(rotated_matrix)
    #     rotated_matrix = rotated_matrix[0]
    #     rotated_matrix[rotated_matrix == 0] += self.background_index ** 2
    #
    #     self.permittivity = rotated_matrix
    #
    #     self.xlength = rotated_matrix.shape[0]
    #     self.ylength = rotated_matrix.shape[1]
    #     self.zlength = rotated_matrix.shape[2]
    #
    #     # self.x_center始终是仿真区域坐标系
    #     self.x_center += int(center_changed[0])
    #     self.y_center += int(center_changed[1])
    #     self.z_center += int(center_changed[2])
    #     self.x = self.x_center - int(self.xlength / 2)
    #     self.y = self.y_center - int(self.ylength / 2)
    #     self.z = self.z_center - int(self.zlength / 2)
