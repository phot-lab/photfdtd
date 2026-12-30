import photfdtd
import photfdtd.fdtd as fdtd
import photfdtd.fdtd.backend as bd
import photfdtd.fdtd.constants as constants
import photfdtd.fdtd.conversions as conversions
import photfdtd.fdtd.visualization as viz

# import matplotlib
# TkAgg 是大多数 Python 安装的标准交互式后端
# matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
import numpy as np
import os
from dataclasses import dataclass
from typing import Optional
import h5py
import pickle

@dataclass
class Subregion:
    direction: str
    cell_size: float
    region_start: float
    region_end: float
    growth: float = 1.25


class Grid:
    def __init__(
            self, grid_xlength=100, grid_ylength=200, grid_zlength=50,
            grid_spacing=20e-9,
            grid_spacing_x: float = None,
            grid_spacing_y: float = None,
            grid_spacing_z: float = None,
            subregions: list = None,
            permittivity=1.0, permeability=1.0,
            courant_number=None,
            foldername=None,
            folder=None,
            set_PML: bool = True,
            symmetry=None,
            pec_axes=(),
            cell_widths=None,
    ) -> None:
        """
        Args:
            grid_xlength (int or float): xlength of Simulation Region, SI unit(m) if float or grid_spacing unit if int
            grid_ylength (int or float): ylength of Simulation Region, SI unit(m) if float or grid_spacing unit if int
            grid_zlength (int or float): zlength of Simulation Region, SI unit(m) if float or grid_spacing unit if int
            grid_spacing_x (float, optional): grid spacing in x direction, SI unit(m)
            grid_spacing_y (float, optional): grid spacing in y direction, SI unit(m)
            grid_spacing_z (float, optional): grid spacing in z direction, SI unit(m)
            grid_spacing (float): grid spacing in general, SI unit(m)
            permeability (float, optional): magnetic relative permeability of the background,环境相对磁导率 1.0
            permittivity (float, optional): electrical relative permittivity of the background,环境相对介电常数 1.0
            (refractive_index ** 2 = permeability * permittivity, 对大部分材料permeability=1.0)
            courant_number: 科朗数，None为默认
            foldername: 指定文件夹名或路径。相对路径仍以当前工作目录为基准。
            folder: 优先使用此目录。两者均省略时在工作台根目录的 python 下创建独立目录。
            set_PML: 是否设置PML边界条件, 默认True
            symmetry: map axes to +1 (even tangential E) or -1 (odd).
                Store the low half and terminate the outer wall with PEC.
            pec_axes: terminate both outer walls with PEC on full reference axes.
        Note:
            The units of E and H field in this package have been scaled:
            E(r, t) = √ϵ0 x E_real(r, t)
            H(r, t) = √μ0 x H_real(r, t)
        Example:
            grid = Grid(grid_xlength=4e-6, grid_ylength=4e-6, grid_zlength=4e-6, grid_spacing=20e-9,
            permittivity=background_index ** 2, foldername="test_torch")
        """
        if grid_spacing_x is None:
            grid_spacing_x = grid_spacing
        if grid_spacing_y is None:
            grid_spacing_y = grid_spacing
        if grid_spacing_z is None:
            grid_spacing_z = grid_spacing
        grid_xlength = self._handle_unit(lengths=[grid_xlength],
                                         grid_spacing=grid_spacing_x)[0]
        grid_ylength = self._handle_unit(lengths=[grid_ylength],
                                         grid_spacing=grid_spacing_y)[0]
        grid_zlength = self._handle_unit(lengths=[grid_zlength],
                                         grid_spacing=grid_spacing_z)[0]
        mirror = None
        if symmetry or pec_axes:
            from .fdtd._symmetry import MirrorDomain

            if subregions or cell_widths is not None:
                raise ValueError("Symmetry requires uniform spacing along each axis")
            mirror = MirrorDomain((grid_xlength, grid_ylength, grid_zlength), symmetry, pec_axes)
            grid_xlength, grid_ylength, grid_zlength = mirror.shape
        if subregions:
            from .fdtd.mesh import widths_nm
            if cell_widths is not None:
                raise ValueError("Choose either subregions or cell_widths")
            if any(not isinstance(r,Subregion) or r.direction not in ("x","y","z") for r in subregions):
                raise ValueError("Expected Subregion entries with an axis direction")
            cell_widths = []
            dims = (grid_xlength,grid_ylength,grid_zlength)
            for axis,n,h in zip("xyz",dims,(grid_spacing_x,grid_spacing_y,grid_spacing_z)):
                specs = [dict(axis=axis,start_nm=r.region_start*1e9,end_nm=r.region_end*1e9,
                              spacing_nm=r.cell_size*1e9,growth=r.growth)
                         for r in subregions if r.direction==axis]
                cell_widths.append(widths_nm(dims,h*1e9,specs)["xyz".index(axis)]*1e-9)
            grid_xlength,grid_ylength,grid_zlength = map(len,cell_widths)
        if folder is not None:
            self.folder = os.fspath(folder)
        elif foldername is not None and os.fspath(foldername) != " ":
            self.folder = os.path.join(os.getcwd(), foldername)
        else:
            from ._paths import new_output_dir
            self.folder = new_output_dir("grid")
        os.makedirs(self.folder, exist_ok=True)
        grid = fdtd.Grid(shape=(grid_xlength, grid_ylength, grid_zlength),
                         grid_spacing=grid_spacing,
                         grid_spacing_x=grid_spacing_x,
                         grid_spacing_y=grid_spacing_y,
                         grid_spacing_z=grid_spacing_z,
                         cell_widths=cell_widths,
                         permittivity=permittivity,
                         permeability=permeability,
                         courant_number=courant_number,
                         folder=self.folder
                         )

        self._grid_xlength = grid_xlength
        self._grid_ylength = grid_ylength
        self._grid_zlength = grid_zlength
        # self._total_time = total_time
        self._grid = grid
        for i,name in enumerate("xyz"):
            h = (bd.array(grid.cell_widths[i].copy(),dtype=bd.float) if cell_widths is not None
                 else bd.full(grid.shape[i],getattr(grid,"grid_spacing_"+name)))
            setattr(self,name+"_coordinates",h)
        if getattr(permittivity, "ndim", 0) == 0 and np.isscalar(permittivity):
            self._background_permittivity = float(permittivity)
        if mirror:
            self._grid._symmetry = mirror

        self.background_index = bd.sqrt(bd.array(permittivity) * bd.array(permeability))

        self.flag_PML_not_set = True if set_PML else False

    @property
    def full_shape(self):
        """Grid dimensions before symmetry reduction."""
        mirror = getattr(self._grid, "_symmetry", None)
        return mirror.full_shape if mirror else self._grid.shape

    def coordinates(self,axis,component=None):
        """Physical edges or Yee component coordinates in metres."""
        return self._grid.coordinates(axis,component)

    def index_at(self,axis,position,component=None):
        """Nearest cell boundary or Yee sample to a position in metres."""
        return self._grid.index_at(axis,position,component)

    @property
    def stored_shape(self):
        """Allocated dimensions including the staggered mirror plane."""
        return self._grid.shape

    def full_field(self, field="E"):
        """Return a snapshot in full-domain coordinates and simulation units."""
        if field not in ("E", "H"):
            raise ValueError("field must be E or H")
        data = getattr(self._grid, field)
        mirror = getattr(self._grid, "_symmetry", None)
        if mirror and mirror.signs:
            return mirror.full_field(data, field == "E")
        return data.clone() if hasattr(data, "clone") else data.copy()

    def sample_field(self, x, y, z, field="E"):
        """Sample one full-domain cell without expanding the volume."""
        if field not in ("E", "H"):
            raise ValueError("field must be E or H")
        data = getattr(self._grid, field)
        mirror = getattr(self._grid, "_symmetry", None)
        if mirror and mirror.signs:
            plan = mirror.sampling_plan(([x], [y], [z]), field == "E", block=False)
            return mirror.gather(data, plan)[0]
        return data[x, y, z]

    def _handle_unit(self, lengths, grid_spacing=None) -> list:
        """处理单位，将SI单位转换为网格间距单位
        Handle the unit of lengths, convert SI units to grid spacing units.
        Args:
            lengths (list): 长度列表，SI单位(m)
            grid_spacing (float, optional): 网格间距单位，默认为None，使用Grid对象的grid_spacing属性
        Returns:
            list: 转换后的长度列表，单位为网格间距单位
        Examples:
            xlength, x, = grid._handle_unit([xlength, x], grid_spacing=grid._grid.grid_spacing_x)
            xlength = grid._handle_unit([xlength], grid_spacing=grid._grid.grid_spacing_x)[0]
        """
        if grid_spacing is None:
            grid_spacing = self._grid.grid_spacing
        # 把SI单位变成空间步长单位 SI unit -> grid spacing unit
        for i in range(len(lengths)):
            if lengths[i] is not None:
                # 检查是否为张量类型的整数
                if hasattr(lengths[i], 'dtype') and 'int' in str(lengths[i].dtype):
                    # 如果是整数张量，跳过单位转换
                    continue
                # 检查是否为Python整数
                elif isinstance(lengths[i], int):
                    # 如果是整数，跳过单位转换
                    continue
                else:
                    if getattr(getattr(self,"_grid",None),"nonuniform",False):
                        raise ValueError("Use integer mesh indices on a graded grid. "
                                         "Convert positions with grid.index_at(axis,metres,component).")
                    # 如果是浮点数或浮点张量，进行单位转换
                    lengths[i] = int(bd.round(lengths[i] / grid_spacing))

        return lengths

    def _calculate_time(self) -> int:
        """calculate total time for FDTD simulation
        return: total time in timesteps"""
        g = self._grid
        n = 1 / np.sqrt(float(g.minimum_inverse_permittivity()) * float(g._inverse_permeability.min()))
        length = max((getattr(g,axis) if g.nonuniform else size * getattr(g, "grid_spacing_"+axis))
                     for size, axis in zip(self.full_shape, "xyz") if size > 1)
        return max(1, int(1.5 * length * n / constants.c / g.time_step))

    def _check_parameters(self,
                          x_start=None, x_end=None, y_start=None, y_end=None, z_start=None, z_end=None,
                          object_to_check=None, domain_shape=None):
        """检查参数是否在网格范围内
        Check if the parameters are within the grid range.
        """
        if object_to_check:
            obj = object_to_check  # 缓存引用
            x_start, x_end = obj.x, obj.xlength + obj.x
            y_start, y_end = obj.y, obj.ylength + obj.y
            z_start, z_end = obj.z, obj.zlength + obj.z

        # 缓存网格长度
        grid_x, grid_y, grid_z = domain_shape or self.stored_shape

        def clamp(v, upper):
            if v is None:
                return None
            if v < 0:
                return 0
            if v > upper:
                return upper
            return v

        x_start = clamp(x_start, grid_x)
        x_end = clamp(x_end, grid_x)
        y_start = clamp(y_start, grid_y)
        y_end = clamp(y_end, grid_y)
        z_start = clamp(z_start, grid_z)
        z_end = clamp(z_end, grid_z)

        if object_to_check:
            object_to_check.x = x_start
            object_to_check.xlength = x_end - x_start
            object_to_check.y = y_start
            object_to_check.ylength = y_end - y_start
            object_to_check.z = z_start
            object_to_check.zlength = z_end - z_start

        return x_start, x_end, y_start, y_end, z_start, z_end



    def add_subregion(self,
                      subregions: list = None,
                      direction='x',
                      grid_spacing_x=None,
                      grid_spacing_y=None,
                      grid_spacing_z=None):
        if subregions:
            raise ValueError("Pass subregions to Grid(...) before allocation")
        return self.stored_shape

    def add_object(self, object: photfdtd.Waveguide):
        """添加一个光学波导到网格中
        Add an optical waveguide to the grid.
        Args:
            object: photfdtd.Waveguide object, the waveguide to be added to the grid
            """
        from uuid import uuid4
        group = uuid4().hex
        parts = []
        names = set()
        for part in object._internal_objects:
            if part == 0:
                continue
            origin = part.x, part.y, part.z
            size = part.xlength, part.ylength, part.zlength
            region = tuple(slice(max(0, a), min(n, a + d))
                           for a, d, n in zip(origin, size, self.stored_shape))
            if any(s.start >= s.stop for s in region):
                continue
            # Clip the raster and mask in the same coordinate system. Keep
            # the user's original geometry reusable for a different domain.
            local = tuple(slice(s.start - a, s.stop - a) for s, a in zip(region, origin))
            def clip(value):
                if getattr(value, "ndim", 0) < 3:
                    return value
                return value[tuple(slice(None) if n == 1 else key
                                   for key, n in zip(local, value.shape))]
            if part.name is not None:
                if part.name in names or hasattr(self._grid, part.name):
                    raise ValueError(f"Duplicate grid object name: {part.name}")
                names.add(part.name)
            member = fdtd.Object(permittivity=clip(part.permittivity), name=part.name,
                                 background_index=part.background_index,
                                 priority_matrix=clip(part.priority_matrix))
            member._group = group
            parts.append((region, member))
        if not parts:
            raise ValueError("The object lies outside the stored domain")
        for region, member in parts:
            self._grid[region] = member
        object._fdtd_group = group

    def del_object(self, object: photfdtd.Waveguide):
        """Remove a component and reveal any previously occluded materials.

        Replay the surviving ranks in insertion order in each affected box.
        This editing operation is supported before stepping for ordinary
        dielectric geometries added through add_object.
        """
        g = self._grid
        group = getattr(object, "_fdtd_group", None)
        removed = [o for o in g.objects if group and getattr(o, "_group", None) == group]
        if not removed:
            raise ValueError("The object has not been added to this grid")
        if g.time_steps_passed or getattr(getattr(g, "_symmetry", None), "media_ready", False):
            raise ValueError("Edit materials before stepping the grid")
        if any(type(o) is not fdtd.Object for o in g.objects):
            raise ValueError("Deletion requires ordinary dielectric objects")
        if getattr(g.background_index, "ndim", 0):
            raise ValueError("Deletion requires a scalar background permittivity")
        survivors = [o for o in g.objects if o not in removed]
        background = 1. / getattr(self, "_background_permittivity", float(g.background_index)**2)
        for part in removed:
            box = part.x, part.y, part.z
            rank = g._priority_view(box, 1)
            rank[...] = 0
            inverse = g.inverse_permittivity[box]
            inverse[...] = background
            for other in survivors:
                region = other.x, other.y, other.z
                overlap = tuple((max(a.start, b.start), min(a.stop, b.stop))
                                for a, b in zip(box, region))
                if any(a >= b for a, b in overlap):
                    continue
                def relative(base):
                    return tuple(slice(a - s.start, b - s.start)
                                 for s, (a, b) in zip(base, overlap))
                target, source = relative(box), relative(region)
                original = 1 if other.priority is None else other.priority
                if not np.isscalar(original):
                    original = (np.broadcast_to(original, (other.Nx, other.Ny, other.Nz))[source]
                                if isinstance(rank, np.ndarray) else
                                bd.asarray(original, device=rank.device).expand(
                                    other.Nx, other.Ny, other.Nz)[source])
                rank_view, coef_view = rank[target], inverse[target]
                selected = original > rank_view
                values = getattr(other, "_compact_inverse", None)
                if values is None:
                    values = other.inverse_permittivity
                shape = (other.Nx, other.Ny, other.Nz, 3)
                if isinstance(rank, np.ndarray):
                    values = np.broadcast_to(values, shape)[source]
                    np.copyto(rank_view, original, where=selected, casting="unsafe")
                    np.copyto(coef_view, values, where=selected[..., None], casting="unsafe")
                else:
                    values = values.expand(shape)[source]
                    rank_view[selected] = (original if np.isscalar(original)
                                           else original[selected].to(rank.dtype))
                    coef_view[selected] = values[selected].to(coef_view.dtype)
        for part in removed:
            if part.name is not None and getattr(g, part.name, None) is part:
                delattr(g, part.name)
        g.objects[:] = survivors
        g._refresh_planes = True
        del object._fdtd_group

    def set_PML(self,
                pml_width=None,
                pml_width_x=None,
                pml_width_y=None,
                pml_width_z=None) -> None:
        """
        设置PML边界条件
        :param pml_width:
        :param pml_width_x:
        :param pml_width_y:
        :param pml_width_z:
        :return: None
        """
        if pml_width is not None:
            pml_width_x = pml_width if pml_width_x is None else pml_width_x
            pml_width_y = pml_width if pml_width_y is None else pml_width_y
            pml_width_z = pml_width if pml_width_z is None else pml_width_z
        pml_width_x = self._handle_unit([pml_width_x],
                                        grid_spacing=self._grid.grid_spacing_x)[0]
        pml_width_y = self._handle_unit([pml_width_y],
                                        grid_spacing=self._grid.grid_spacing_y)[0]
        pml_width_z = self._handle_unit([pml_width_z],
                                        grid_spacing=self._grid.grid_spacing_z)[0]
        mirror = getattr(self._grid, "_symmetry", None)
        widths = (pml_width_x, pml_width_y, pml_width_z)
        for axis, width in enumerate(widths):
            if self._grid.nonuniform and self.full_shape[axis]>1 and width:
                n = self.full_shape[axis]
                self._grid.local_spacing(axis,0,width+1)
                self._grid.local_spacing(axis,n-width-1,n)
            if self.full_shape[axis] > 1 and (width or 0) * 2 >= self.full_shape[axis]:
                raise ValueError(f"PML on {'xyz'[axis]} must leave an interior cell")
        for axis, width in enumerate(widths):
            if self._grid.shape[axis] == 1 or width is None or width <= 0:
                continue
            name = "xyz"[axis]
            region = [slice(None)] * 3
            region[axis] = slice(0, width)
            self._grid[tuple(region)] = fdtd.PML(name=f"pml_{name}low")
            if mirror and axis in mirror.signs:
                continue
            region[axis] = slice(-width, None)
            self._grid[tuple(region)] = fdtd.PML(name=f"pml_{name}high")
        self.flag_PML_not_set = False

    def set_source(
            self,
            source_type: str = "pointsource",
            wavelength=None,
            period=None,
            amplitude: float = 1.0,
            phase_shift: float = 0.0,
            name: str = "source",
            waveform: str = "gaussian",
            pulse_type: str = "none",
            cycle: int = 5,
            hanning_dt: float = 10.0,
            polarization: str = "x",
            pulse_length: float = 39e-15,
            offset: float = 50e-15,
            x: int or float = None,
            y: int or float = None,
            z: int or float = None,
            xlength: int or float = 0,
            ylength: int or float = 0,
            zlength: int or float = 0,
            x_start: int or float = None,
            y_start: int or float = None,
            z_start: int or float = None,
            x_end: int or float = None,
            y_end: int or float = None,
            z_end: int or float = None,
            axis: str = "y"
    ):
        """
        Set a source in the grid.
        Args:
            source_type (str): 光源种类：点或线或面。Source type: "pointsource", "linesource", "planesource".
            wavelength (float): 波长(m)。Wavelength in meters.
            period (float): 周期。Period of the source.
            amplitude (float): 振幅。Amplitude of the source.
            phase_shift (float): 相移。Phase shift of the source.
            name (str): 名称。Name of the source.
            waveform (str): 波形，默认为"gaussian"。Waveform type, default to "gaussian".
                Options: "plane" (平面波/plane wave), "gaussian" (高斯波/Gaussian wave).
            cycle (int): 汉宁窗脉冲的周期数（仅使用汉宁hanning脉冲时有用）。
                Number of cycles of Hanning window pulse (only used for Hanning pulse).
            hanning_dt (float): 汉宁窗宽度（仅使用汉宁hanning脉冲时有用）。
                Hanning window width (only used for Hanning pulse).
            polarization (str): 偏振。Polarization direction.
            pulse_type (str): 脉冲类型。Pulse type. Options: "gaussian", "hanning", "CW".
            pulse_length (float): 脉宽(s)（仅用于高斯脉冲）。Pulse length in seconds (only for Gaussian pulse).
            offset (float): 脉冲中心(s)（仅用于高斯脉冲）。Pulse center in seconds (only for Gaussian pulse).
            x_start (int or float): 线光源x起始位置。X start position for line source.
            y_start (int or float): 线光源y起始位置。Y start position for line source.
            z_start (int or float): 线光源z起始位置。Z start position for line source.
            x_end (int or float): 线光源x结束位置。X end position for line source.
            y_end (int or float): 线光源y结束位置。Y end position for line source.
            z_end (int or float): 线光源z结束位置。Z end position for line source.
            x (int or float): 中心位置x坐标，用于线光源和点光源。X center position for line source and point source.
            y (int or float): 中心位置y坐标，用于线光源和点光源。Y center position for line source and point source.
            z (int or float): 中心位置z坐标，用于线光源和点光源。Z center position for line source and point source.
            xlength (int or float): 面光源x方向长度。Cross length in x direction for plane source.
            ylength (int or float): 面光源y方向长度。Cross length in y direction for plane source.
            zlength (int or float): 面光源z方向长度。Cross length in z direction for plane source.
            axis (str): 面光源的传播方向。Propagation axis for plane source. Options: "x", "y", "z".
        Note:
            Knowable bug: spectrum may not be correctly generated when pulselength is too short.
            已知bug：当脉冲长度过短时，频谱可能无法正确生成。
        """

        if pulse_type == "cw" or pulse_type == "CW" or pulse_type == "cW" or pulse_type == "Cw":
            # 如果是连续波光源 If it is a continuous wave source
            pulse_type = "none"

        if period is None:
            if wavelength is not None:
                period = wavelength / constants.c
            else:
                raise ValueError("please set wavelength or period for the source")

        ###
        if self.flag_PML_not_set:
            seconds = period*self._grid.time_step if isinstance(period, (int, np.integer)) else period
            if self._grid.nonuniform:
                h = [v[0] for v in self._grid.cell_widths]
                self.set_PML(None,*(round(seconds*constants.c/(2*d)) for d in h))
            else:
                self.set_PML((seconds * constants.c) / 2)

        xlength, x, x_start, x_end = self._handle_unit([xlength, x, x_start, x_end],
                                                       grid_spacing=self._grid.grid_spacing_x)
        ylength, y, y_start, y_end = self._handle_unit([ylength, y, y_start, y_end],
                                                       grid_spacing=self._grid.grid_spacing_y)
        zlength, z, z_start, z_end = self._handle_unit([zlength, z, z_start, z_end],
                                                       grid_spacing=self._grid.grid_spacing_z)
        if x == None:
            # 如果没设置x，自动选仿真区域中心If x not set, choose the center of grid
            x = int(self._grid_xlength / 2)
        if y == None:
            y = int(self._grid_ylength / 2)
        if z == None:
            z = int(self._grid_zlength / 2)

        if source_type == "pointsource":
            # 创建一个点光源
            # x = x + xlength // 2
            # y = y + ylength // 2
            # z = z + zlength // 2
            if any(not 0 <= p < n for p, n in zip((x,y,z), self.stored_shape)):
                raise ValueError("Point source is outside the simulation region")
            self._grid[x, y, z] = fdtd.PointSource(period=period, amplitude=amplitude, phase_shift=phase_shift,
                                                   name=name, cycle=cycle, hanning_dt=hanning_dt, pulse_type=pulse_type,
                                                   pulse_length=pulse_length, offset=offset, polarization=polarization)

        elif source_type == "linesource":  # 创建一个线光源

            if x_start is None:
                x = x - xlength // 2
                x_start = x
                x_end = x + xlength
            if y_start is None:
                y = y - ylength // 2
                y_start = y
                y_end = y + ylength
            if z_start is None:
                z = z - zlength // 2
                z_start = z
                z_end = z + zlength

            x_start, x_end, y_start, y_end, z_start, z_end = self._check_parameters(x_start, x_end, y_start, y_end, z_start, z_end)
            if self._grid_zlength == 1:
                self._grid[x_start: x_end, y_start: y_end] = fdtd.LineSource(period=period, amplitude=amplitude,
                                                                             phase_shift=phase_shift, name=name,
                                                                             pulse_type=pulse_type, cycle=cycle,
                                                                             pulse_length=pulse_length,
                                                                             offset=offset,
                                                                             waveform=waveform,
                                                                             polarization=polarization)
            else:
                self._grid[x_start: x_end, y_start: y_end, z_start: z_end] = fdtd.LineSource(period=period,
                                                                                             amplitude=amplitude,
                                                                                             phase_shift=phase_shift,
                                                                                             name=name,
                                                                                             pulse_type=pulse_type,
                                                                                             cycle=cycle,
                                                                                             pulse_length=pulse_length,
                                                                                             offset=offset,
                                                                                             waveform=waveform,
                                                                                             polarization=polarization)


        elif source_type == "planesource":
            region = self._plane_slices(axis, (x, y, z), (xlength, ylength, zlength),
                                        self.stored_shape, closed=False)
            self._grid[region] = fdtd.PlaneSource(
                period=period, amplitude=amplitude, phase_shift=phase_shift, name=name,
                waveform=waveform, polarization=polarization, pulse_type=pulse_type,
                pulse_length=pulse_length, offset=offset, axis=axis, cycle=cycle)
        else:
            raise ValueError("Invalid source type.")

    @staticmethod
    def _plane_slices(axis, centre, lengths, shape, *, closed):
        """PlaneSource uses half-open stops, BlockDetector inclusive stops."""
        if axis not in ("x", "y", "z"):
            raise ValueError("Expected x, y or z as plane normal")
        region = []
        for a, mid, width, size in zip("xyz", centre, lengths, shape):
            if mid is None:
                mid = size // 2
            if a == axis:
                width = 1
            if width < 1:
                raise ValueError("Plane width must be positive")
            start = mid - width // 2
            lo, hi = max(0, start), min(size, start + width)
            if hi <= lo:
                raise ValueError("Plane lies outside the simulation region")
            region.append(slice(lo, hi - int(closed)))
        return tuple(region)

    def _try_to_find_source(self):
        """尝试在网格中找到一个光源
        Try to find a source in the grid.
        Returns:
            fdtd.Source: the first source found in the grid
        """
        try:
            found_source = self._grid.sources[0]
            print(f"Found source successfully: {found_source.name}")
            return found_source
        except:
            raise Exception("No source found in Grid.")

    def source_data(self,
                    time: Optional[int] or Optional[float] = None,
                    source_name: Optional[str] = None):
        """
        获取光源数据，绘制光源的空间分布、时域信号和频谱
        Get the source data from the grid.
        :param time: if None, use the current time steps passed in the grid. Or in timesteps(int) or in second(float).
        :param source_name: If None, try to find a source automatically. If specified, find the source with the name.
        :return: found_source, source_field, spectrum (original complex spectrum)
        """
        if time is None:
            if self._grid.time_steps_passed != 0:
                time = self._grid.time_steps_passed
            else:
                time = 1000e-15
        time = self._grid._handle_time(time)

        if source_name is not None:
            found_source = None
            for source in self._grid.sources:
                if source.name == source_name:
                    print("Found source successfully")
                    found_source = source
                    flag_found_source = True
                    break
            if found_source is None:
                print("There is no source named %s in the Grid, trying to find a source automatically." % source_name)
                found_source = self._try_to_find_source()
        else:
            found_source = self._try_to_find_source()
            source_name = found_source.name
        # TODO: y和z分量

        if isinstance(found_source, fdtd.LineSource):
            print("This is a Linesource")
            source_profile = found_source.profile
            size = len(found_source.profile)
            source_field = bd.zeros((time, size, 3))
        elif isinstance(found_source, fdtd.PointSource):
            print("This is a Pointsource")
            source_profile = found_source.sim_amplitude
            size = 1
            source_field = bd.zeros((time, size, 3))
        elif isinstance(found_source, fdtd.PlaneSource):
            print("This is a Planesource")
            # TODO: To be finished
            source_profile = found_source.profile
            shape = found_source.profile.shape
            source_field = bd.zeros((time, shape[0], shape[1], shape[2], 3))

        _Epol = 'xyz'.index(found_source.polarization)
        from .fdtd.sources import _wave
        for q in range(time):
            vect = source_profile * _wave(found_source, q)
            if isinstance(found_source, fdtd.PlaneSource):
                source_field[q, :, :, :, _Epol] = bd.array(vect)
            else:
                source_field[q, :, _Epol] = bd.array(vect)

        # convert to world E
        source_field = conversions.simE_to_worldE(source_field)
        # Spectrum
        if isinstance(found_source, fdtd.PlaneSource):
            fr = fdtd.FrequencyRoutines(self._grid, objs=source_field[:, int(shape[0] / 2), int(shape[1] / 2),
                                                         int(shape[2] / 2), _Epol])
        else:
            fr = fdtd.FrequencyRoutines(self._grid, objs=source_field[:, int(size / 2), _Epol])
        spectrum_freqs, fourier = fr.FFT(amplitude=True)
        keep = spectrum_freqs > 0
        spectrum_freqs, fourier = spectrum_freqs[keep], fourier[keep]
        spectrum = abs(fourier)
        time = bd.arange(len(source_field)) * self._grid.time_step * 1e15

        # 创建一个画布，包含两个子图
        fig, axes = plt.subplots(2, 2, figsize=(12, 6))  # 1行2列的子图

        # 左侧子图: 源 Profile (space distribution)图
        if isinstance(found_source, fdtd.PointSource):
            axes[0][0].clear()  # 清空当前子图
            axes[0][0].axis("off")  # 关闭坐标轴
            axes[0][0].text(0.5, 0.5, "Space distribution is unavailable for point source",
                            ha="center", va="center", fontsize=12)  # 居中显示文本
        elif isinstance(found_source, fdtd.LineSource):
            coords = np.stack([self.coordinates(a,"E"+found_source.polarization)[getattr(found_source,a)]
                               for a in "xyz"],axis=1)
            length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
            axes[0][0].plot(length * 1e6,
                            bd.numpy(conversions.simE_to_worldE(found_source.profile)))
            # axes[0][0].set_xticks()  # 每隔10个显示一个刻度
            axes[0][0].set_xlabel('um')
            axes[0][0].set_ylabel(f"E{conversions.number_to_letter(_Epol)} (V/m)")
            axes[0][0].set_title(f"Space distribution")
            axes[0][0].legend(["Source Profile"])
        elif isinstance(found_source, fdtd.PlaneSource):
            # 选择方向
            shape = source_profile.shape

            # 找到 shape 中值为 1 的维度
            squeeze_axis = bd.where(bd.array(shape) == 1)[0]

            if len(squeeze_axis) == 1:  # 确保只有一个维度为 1
                source_profile_2d = bd.squeeze(conversions.simE_to_worldE(source_profile), axis=squeeze_axis[0])
            else:
                raise ValueError("No single dimension found, or more than one dimension is 1")

            # 绘制 2D 颜色图
            im = axes[0][0].imshow(bd.numpy(source_profile_2d).T, cmap="viridis", aspect="auto", origin="lower")
            # 添加颜色条
            plt.colorbar(im, ax=axes[0][0])
            # 设置标题和标签
            axes[0][0].set_title("Space distribution")
            if found_source.axis == "x":
                axes[0][0].set_xlabel("Y")
                axes[0][0].set_ylabel("Z")
            if found_source.axis == "y":
                axes[0][0].set_xlabel("X")
                axes[0][0].set_ylabel("Z")
            if found_source.axis == "z":
                axes[0][0].set_xlabel("X")
                axes[0][0].set_ylabel("Y")

        # 右侧子图: Time Signal 图
        time = bd.numpy(time)
        source_field = bd.numpy(source_field)
        if isinstance(found_source, fdtd.PlaneSource):
            axes[0][1].plot(time, source_field[:, int(shape[0] / 2), int(shape[1] / 2), int(shape[2] / 2), 0],
                            label="Ex")
            axes[0][1].plot(time, source_field[:, int(shape[0] / 2), int(shape[1] / 2), int(shape[2] / 2), 1],
                            label="Ey")
            axes[0][1].plot(time, source_field[:, int(shape[0] / 2), int(shape[1] / 2), int(shape[2] / 2), 2],
                            label="Ez")
        else:
            axes[0][1].plot(time, source_field[:, int(size / 2), 0], label="Ex")
            axes[0][1].plot(time, source_field[:, int(size / 2), 1], label="Ey")
            axes[0][1].plot(time, source_field[:, int(size / 2), 2], label="Ez")
        # axes[0][1].set_xticks()  # 每隔10个显示一个刻度
        axes[0][1].set_xlabel('fs')
        axes[0][1].set_ylabel("E (V/m)")
        axes[0][1].set_title(f"Time Signal of {source_name}")
        axes[0][1].legend()

        # Spectrum
        axes[1][0].plot(spectrum_freqs * 1e-12, spectrum)
        axes[1][0].set_xlabel('frequency (THz)')
        axes[1][0].set_ylabel(f"|E{conversions.number_to_letter(_Epol)}| (V/m)")
        axes[1][0].set_title(f"Spectrum of {source_name}")

        axes[1][1].plot(constants.c / spectrum_freqs * 1e6, spectrum)
        axes[1][1].set_xlabel('wavelength (um)')
        axes[1][1].set_ylabel(f"|E{conversions.number_to_letter(_Epol)}| (V/m)")
        axes[1][1].set_title(f"Spectrum of {source_name}")

        plt.tight_layout()

        file_name = "Source profile"
        plt.savefig(os.path.join(self.folder, f"{file_name}.png"))
        plt.show()
        plt.close()

        return found_source, source_field, fourier

    def set_detector(self,
                     detector_type: str = 'linedetector',
                     x_start: int or float = None,
                     y_start: int or float = None,
                     z_start: int or float = None,
                     x_end: int or float = None,
                     y_end: int or float = None,
                     z_end: int or float = None,
                     x: int or float = None,
                     y: int or float = None,
                     z: int or float = None,
                     xlength: int or float = 1,
                     ylength: int or float = 1,
                     zlength: int or float = 1,
                     name: str = 'detector',
                     axis: str = None,
                     flux_axis: str = None,
                     ):
        """
        Adding detectors
        @param detector_type: 'blockdetector' or 'linedetector'
        @param flux_axis: Optional plane normal for averaging tangential H onto E before recording.
        @param x_start, y_start, z_start, x_end, y_end, z_end: parameters for 'linedetector'
        @param x, y, z: center position, parameters for 'blockdetector'
        @param xlength, ylength, zlength: cross length, parameters for 'blockdetector'
        @param name:
        @param axis: "x", "y", "z", only for blockdetector
        @return: None
        """

        if x == None:
            # 如果没设置x，自动选仿真区域中心If x not set, choose the center of grid
            x = int(self.full_shape[0] / 2)
        if y == None:
            y = int(self.full_shape[1] / 2)
        if z == None:
            z = int(self.full_shape[2] / 2)

        xlength, x, x_start, x_end = \
            self._handle_unit([xlength, x, x_start, x_end],
                              grid_spacing=self._grid.grid_spacing_x)
        ylength, y, y_start, y_end = \
            self._handle_unit([ylength, y, y_start, y_end],
                              grid_spacing=self._grid.grid_spacing_y)
        zlength, z, z_start, z_end = \
            self._handle_unit([zlength, z, z_start, z_end],
                              grid_spacing=self._grid.grid_spacing_z)
        # 设置监视器
        if detector_type == 'linedetector':

            if x_start is None:
                x = x - xlength // 2
                x_start = x
                x_end = x + xlength
            if y_start is None:
                y = y - ylength // 2
                y_start = y
                y_end = y + ylength
            if z_start is None:
                z = z - zlength // 2
                z_start = z
                z_end = z + zlength

            x_start, x_end, y_start, y_end, z_start, z_end = self._check_parameters(
                x_start, x_end, y_start, y_end, z_start, z_end, domain_shape=self.full_shape
            )
            self._grid[x_start: x_end, y_start: y_end, z_start: z_end] = fdtd.LineDetector(name=name, flux_axis=flux_axis)

        elif detector_type == 'blockdetector':

            if not axis:
                # Tell which dimension to draw automatically
                dims_with_size_one = [i for i, size in enumerate(self._grid.shape) if size == 1]
                if not dims_with_size_one:
                    raise ValueError("Parameter 'axis' shouldn't be None for blockdetector in 3D simulation")
                axis = conversions.number_to_letter(dims_with_size_one[0])

            region = self._plane_slices(axis, (x, y, z), (xlength, ylength, zlength),
                                        self.full_shape, closed=True)
            self._grid[region] = fdtd.BlockDetector(name=name, axis=axis, flux_axis=flux_axis)
        else:
            raise ValueError("Invalid detector type.")


    def _try_to_find_detector(self):
        """尝试在网格中找到一个监视器
        Try to find a detector in the grid.
        Returns:
            found_detector: the first detector found in the grid"""

        try:
            found_detector = self._grid.detectors[0]
            print("Found detector successfully without name")
            return found_detector
        except:
            raise Exception("No detector found in Grid.")

    def detector_profile(self, detector_name: str = None, field: str = "E", field_axis: str = "x", timesteps: int = -1):
        """Return the signed SI profile of a single field component."""
        detector = (self._try_to_find_detector() if detector_name is None else
                    next((d for d in self._grid.detectors if d.name == detector_name), None))
        if not isinstance(detector, fdtd.LineDetector) or field not in ("E", "H"):
            raise ValueError("Select a line detector and E or H")
        data = detector.real_E() if field == "E" else detector.real_H()
        profile = data[timesteps, :, "xyz".index(field_axis)]
        coords = np.stack([self.coordinates(a,field+field_axis)[getattr(detector,a)]
                           for a in "xyz"], axis=1)
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
        fig, ax = plt.subplots()
        ax.plot(distance*1e6, profile)
        ax.set(xlabel="Distance (µm)", title=detector.name,
               ylabel=field+field_axis+(" (V/m)" if field == "E" else " (A/m)"))
        fig.savefig(os.path.join(self.folder, f"detector_profile_timestep={timesteps}.png"))
        plt.close(fig)
        return profile

    def run(self,
            time=None,
            save=True,
            animate: bool = False,
            interval=100
            ):
        """
        @param time: int for timesteps or float for seconds
        @param save: Bool: save the grid?
        @param animate: Bool: 是否生成动画？ ffmpeg required
        @param interval: Int: animation interval每隔多少个时间步保存一次图
        """
        if time is None:
            time = self._calculate_time()

        self._grid.animate = animate

        if not isinstance(time, int):
            time = self._grid._handle_time(time)
        print("The total time for FDTD simulation is %i timesteps or %f fs." % (
            time, time * self._grid.time_step * 1e15))
        self._grid.run(total_time=time, interval=interval)

        if save:
            self.save_simulation()
        if animate:
            self.animate()

    def animate(self,
                folder_path=None,
                output_video_path=None,
                fps=10):
        """
        使用 FFmpeg 将指定文件夹下的图片按文件名中的数字顺序生成视频。
        FFmpeg is required to generate video from images in the specified folder.
        Args:
            folder_path (str): 图片文件夹路径。
            output_video_path (str): 输出视频文件路径。
            fps (int): 视频帧率，默认为10。
        """
        import subprocess
        import re
        # 获取文件夹下的所有文件名

        if not folder_path:
            folder_path = self.folder + "/frames"
        if not output_video_path:
            output_video_path = self.folder + "/video.mp4"
        file_names = os.listdir(folder_path)

        # 定义提取数字的函数
        def extract_number(file_name):
            match = re.search(r'E_(\d+)\.png', file_name)
            return int(match.group(1)) if match else float('inf')

        # 按文件名中的数字排序
        sorted_file_names = sorted(file_names, key=extract_number)

        # 生成图片列表文件
        list_file_path = self.folder + "/image_list.txt"
        with open(list_file_path, "w") as f:
            for file_name in sorted_file_names:
                if file_name.startswith("E_") and file_name.endswith(".png"):
                    f.write(f"file '{os.path.join(folder_path, file_name)}'\n")

        # See if ffmpeg is installed
        try:
            subprocess.run(["ffmpeg", "-version"],
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL,
                           check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("FFmpeg is not installed or not found in PATH. Please install FFmpeg to animate.")
            return

        # 构建 FFmpeg 命令
        command = [
            "ffmpeg",
            "-r", str(fps),
            "-f", "concat",
            "-safe", "0",
            "-i", list_file_path,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            output_video_path
        ]

        # 执行 FFmpeg 命令
        subprocess.run(command)

        # 删除图片列表文件
        try:
            os.remove(list_file_path)
        except:
            print(f"Unalbe to remove {list_file_path}")

    def calculate_Transmission(self, detector_name_1=None, detector_name_2=None,
                               wl_start=None, wl_end=None, field_axis=None,
                               detector_index=None, source_name=None, save_to_txt=True,
                               grid=None):
        """Return (vacuum wavelengths in metres, output/input net spectral flux).

        Use two parallel monitors in homogeneous leads. field_axis is the
        positive surface normal. This net-flux estimate corrects H's half-step
        in time, but old same-index files do not contain the spatial neighbour.
        It does not separate propagating modes or incident/reflected waves.
        """
        grid = self if grid is None else grid
        if detector_index is not None or source_name is not None:
            raise ValueError("Integrated flux requires two complete detector recordings")
        g = grid._grid
        if detector_name_1 is None and detector_name_2 is None and len(g.detectors) == 2:
            first, second = g.detectors
        else:
            detectors = {d.name: d for d in g.detectors}
            if detector_name_1 not in detectors or detector_name_2 not in detectors:
                raise ValueError("Specify two existing field detectors")
            first, second = detectors[detector_name_1], detectors[detector_name_2]
        if first is second or type(first) is not type(second):
            raise ValueError("Two distinct detectors of the same type are required")

        if field_axis is None:
            normals = [a for a in "xyz" if len(set(getattr(first, a))) == 1
                       and len(set(getattr(second, a))) == 1
                       and getattr(first, a)[0] != getattr(second, a)[0]]
            if len(normals) != 1:
                raise ValueError("Specify the flux normal field_axis")
            field_axis = normals[0]
        if field_axis not in ("x", "y", "z"):
            raise ValueError("field_axis must be the flux normal x, y or z")
        axis = "xyz".index(field_axis)
        sampling = {getattr(d, "flux_axis", None) for d in (first, second)}
        if sampling == {None}:
            import warnings
            warnings.warn("Native H is spatially staggered. For centred power, set flux_axis "
                          "on both detectors before recording.", RuntimeWarning, stacklevel=2)
        elif sampling != {field_axis}:
            raise ValueError("Flux sample axes must match on both detectors")

        def spectrum(probe):
            if not isinstance(probe, (fdtd.LineDetector, fdtd.BlockDetector)):
                raise ValueError("Expected field detectors")
            if len(set(getattr(probe, field_axis))) != 1:
                raise ValueError("Detector is not perpendicular to field_axis")
            if g.nonuniform:
                ds = probe.sample_lengths if isinstance(probe,fdtd.LineDetector) else probe.sample_areas(field_axis).ravel()
            elif isinstance(probe, fdtd.LineDetector):
                ds = probe.sample_spacing
            else:
                ds = probe.sample_area(field_axis)
            e, h = probe.real_E(), probe.real_H()
            if len(e) < 3 or e.shape != h.shape or np.iscomplexobj(e) or np.iscomplexobj(h):
                raise ValueError("Need at least three paired, real E and H samples")
            freq = np.fft.rfftfreq(len(e), g.time_step)
            phase = np.exp(1j*np.pi*freq*g.time_step)  # conjugated H
            total = np.zeros_like(freq)
            # Sum cross-spectra in bounded batches instead of two full field FFTs.
            for a, b, sign in (((axis+1)%3, (axis+2)%3, 1), ((axis+2)%3, (axis+1)%3, -1)):
                ea = e[..., a].reshape(len(e), -1)
                hb = h[..., b].reshape(len(e), -1)
                batch = max(1, 262144 // len(e))
                for k in range(0, ea.shape[1], batch):
                    ef = np.fft.rfft(ea[:, k:k+batch], axis=0)
                    hf = np.fft.rfft(hb[:, k:k+batch], axis=0)
                    cross = ef*hf.conj()
                    if g.nonuniform:
                        cross *= ds[k:k+batch]
                    total += sign*np.real(phase*np.sum(cross, axis=1))
            return len(e), freq[1:], total[1:] if g.nonuniform else total[1:]*ds

        n, freq, pin = spectrum(first)
        m, _, pout = spectrum(second)
        if n != m:
            raise ValueError("Input and output recordings must have the same length")
        wl = constants.c / freq
        valid = pin > np.max(abs(pin))*1e-10
        if wl_start is not None:
            valid &= wl >= wl_start
        if wl_end is not None:
            valid &= wl <= wl_end
        if not valid.any():
            raise ValueError("No positive input flux in the selected wavelength range")
        wl = wl[valid][::-1]
        ratio = (pout[valid]/pin[valid])[::-1]
        if save_to_txt:
            np.savetxt(os.path.join(grid.folder, "Transmission.txt"), np.column_stack((wl, ratio)),
                       header="vacuum_wavelength_m   signed_net_flux_ratio")
        return wl, ratio

    calculate_Transmission_old = calculate_Transmission

    def _sweep_(self, wl_start=1.5, wl_end=1.6, points=100, material=""):
        raise NotImplementedError("Use explicit material-specific sweeps or the workbench R/T monitor")

    def _plot_sweep_result(self, folder=""):
        raise NotImplementedError("This legacy sweep format has no calibrated incident reference")

    def save_simulation_old(self):
        """
        保存整个 Grid 的到npz.文件
        save the whole Grid to npz file.
        这个函数已经过时，建议使用 save_simulation() 函数。
        This function is deprecated, please use save_simulation() instead.
        """
        return

        # Serialize the class instance
        saved_grid = pickle.dumps(self)
        np.savez(os.path.join(self.folder, "saved_grid"), serialized_instance=saved_grid)

    def save_simulation(self):
        """Write a version 2 HDF5 checkpoint without copying the live grid.

        Use Grid.read_simulation from this version or newer to load it.
        Errors propagate while preserving any previous complete checkpoint.
        """
        from ._simulation_io import save_grid

        save_grid(self)

    @staticmethod
    def read_simulation_old(folder: str = None):
        """读取保存的grid
        静态方法，调用时应使用 data = Grid.read_simulation(folder="...")
        folder: 保存监视器数据的文件路径
        read the saved grid from a folder.
        这个函数已经过时，建议使用 read_simulation() 函数。
        This function is deprecated, please use read_simulation() instead.
        """
        return
        if not folder:
            raise Exception("Please indicate the folder where your grid has been saved")
        if not folder.endswith(".npz"):
            folder_bdz = folder + "\saved_grid.npz"
        try:
            readings = np.load(folder_bdz, allow_pickle=True)
        except:
            folder_bdz = folder + "\detector_readings.npz"
            readings = np.load(folder_bdz, allow_pickle=True)
        return pickle.loads(readings['serialized_instance'])

    @staticmethod
    def read_simulation(folder: str = None):
        """读取 HDF5 保存的数据
        Read HDF5 checkpoints, restoring v2 tensors on the active Torch backend.
        The NumPy backend loads all fields as NumPy arrays. Dtypes are preserved.
        """

        if not folder:
            raise ValueError("Folder path is required")

        if os.path.exists(os.path.join(folder, "saved_grid.h5")):
            from ._simulation_io import read_grid

            return read_grid(folder)

        npz_path = os.path.join(folder, "saved_grid.npz")
        if os.path.exists(npz_path):
            with np.load(npz_path, allow_pickle=True) as readings:
                return pickle.loads(readings["serialized_instance"])

        raise FileNotFoundError("No saved simulation found in the specified folder")

    def read_detector(self, folder=None, name_det=None):
        """
        从保存监视器数据的路径读取监视器数据
        Read the detector data from the saved path.
        Args:
            folder: Optional. The folder path to save the dB map. Default to grid.folder. 保存图片的地址，默认为grid.folder
            name_det: The name of the detector to read. 监视器名称
        """
        if name_det is None:
            raise ValueError("Parameter name_det should not be None")
        if not folder:
            folder = self.folder
        E_path = os.path.join(folder, f"{name_det}_E.h5")
        H_path = os.path.join(folder, f"{name_det}_H.h5")

        # 打开 HDF5 文件
        for path in [E_path, H_path]:
            with h5py.File(path, "r") as f:
                # 打印文件中的所有数据集（类似于查看文件目录）
                def print_h5_structure(name, obj):
                    print(name, "->", obj)

                f.visititems(print_h5_structure)  # 遍历并打印 HDF5 文件结构

                # 读取某个数据集（假设文件中有 "E" 数据集）
                if "E" in f:
                    E = f["E"][:]  # 读取整个数据集
                    print("E shape:", E.shape)  # 打印数据形状
                    print("E dtype:", E.dtype)  # 打印数据类型
                elif "H" in f:
                    H = f["H"][:]  # 读取整个数据集
                    print("H shape:", H.shape)  # 打印数据形状
                    print("H dtype:", H.dtype)  # 打印数据类型

        return E, H

    def slice_grid(self, grid=None, x_slice=None, y_slice=None, z_slice=None):
        """Copy the stored material region. Bounds are half-open cell indices."""
        grid = self if grid is None else grid
        g = grid._grid
        region, shape = [], []
        for bounds, size in zip((x_slice, y_slice, z_slice), g.shape):
            lo, hi = bounds if bounds is not None and len(bounds) else (0, size)
            if not 0 <= lo < hi <= size:
                raise ValueError("Invalid material slice")
            region.append(slice(lo, hi))
            shape.append(hi - lo)
        region = tuple(region)
        inv_mu = g._inverse_permeability
        mu = 1 / float(inv_mu[0]) if inv_mu.ndim == 1 else 1 / inv_mu[region]
        result = Grid(*shape, grid_spacing=g.grid_spacing,
                      cell_widths=tuple(h[s] for h,s in zip(g.cell_widths,region)) if g.nonuniform else None,
                      grid_spacing_x=g.grid_spacing_x, grid_spacing_y=g.grid_spacing_y,
                      grid_spacing_z=g.grid_spacing_z, courant_number=None,
                      permittivity=1/g.inverse_permittivity_region(region), permeability=mu,
                      folder=f"{grid.folder}_sliced_grid")
        result.background_index = grid.background_index
        result._grid.background_index = grid._grid.background_index
        return result

    """Visualization functions"""
    def save_fig(self,
                 axis=None,
                 axis_index=0,
                 axis_number=None,
                 animate=False,
                 geo=None,
                 show_structure=True,
                 show_energy=False):
        """
        Saving the geometry figure. This function can also show energy while show_energy = True.
        @param geo: Refractive index profile, will be calculated automatically if None. 也可以为None，程序会自己计算
        @param axis: axis to plot. 轴(若为二维XY模拟，则axis只能='z')
        @param axis_index: index of axis
        @param axis_number: an outdated version of axis_index
        @param animate: 是否生成动画。
        @param show_structure: 是否显示结构
        @param show_energy: 是否显示能量分布
        @return: None
        """
        return viz.save_fig(grid=self, axis=axis, axis_index=axis_index, axis_number=axis_number, animate=animate,
                 geo=geo, show_structure=show_structure, show_energy=show_energy)
        # if not axis:
        #     # Tell which dimension to draw automatically
        #     dims_with_size_one = [i for i, size in enumerate(self._grid.inverse_permittivity.shape) if size == 1]
        #     if not dims_with_size_one:
        #         axis = "y"
        #     else:
        #         axis = conversions.number_to_letter(dims_with_size_one[0])
        #
        # if axis_index is None:
        #     if axis_number is None:
        #         axis_index = int(self._grid.Ny / 2)
        #     else:
        #         axis_index = axis_number
        #
        # if not show_energy:
        #     time = 0
        #
        # else:
        #     time = self._grid.time_steps_passed
        # index = "_%s=%d, total_time=%d" % (axis, axis_index, time)
        # if self._grid is None:
        #     raise RuntimeError("The grid should have been set before saving figure.")
        #
        # axis = axis.lower()  # 识别大写的 "X"
        # folder = self.folder
        # if axis == "x":  # 绘制截面/剖面场图
        #     self._grid.plot_structure(x=axis_index, save=True, animate=animate,
        #                               index=index, folder=folder, geo=geo,
        #                               background_index=self.background_index, show_structure=show_structure,
        #                               show_energy=show_energy)
        # elif axis == "y":
        #     self._grid.plot_structure(y=axis_index, save=True, animate=animate,
        #                               index=index, folder=folder, geo=geo,
        #                               background_index=self.background_index, show_structure=show_structure,
        #                               show_energy=show_energy)
        # elif axis == "z":
        #     self._grid.plot_structure(z=axis_index, save=True, animate=animate,
        #                               index=index, folder=folder, geo=geo,
        #                               background_index=self.background_index, show_structure=show_structure,
        #                               show_energy=show_energy)
        # else:
        #     raise ValueError("Unknown axis parameter.")
        #
        # plt.close()  # 清除画布

    def plot_n(self,
               axis: str = None,
               axis_index: int = 0,
               filepath: str = None):
        """
        Draw a refractive index plot. It is basically same with solve.plot().
        @param axis: axis to plot, can be 'x', 'y' or 'z'. If None, it will be automatically determined.
        @param axis_index: index of axis, default to 0.
        @param filepath: the path to save the figure. If None, it will be saved in the folder of the grid.
        @return: None
        """
        return viz.plot_n(grid=self, axis=axis, axis_index=axis_index, filepath=filepath)
        # if not axis:
        #     # Tell which dimension to draw automatically
        #     dims_with_size_one = [i for i, size in enumerate(self._grid.inverse_permittivity.shape) if size == 1]
        #     if not dims_with_size_one:
        #         axis = "y"
        #         axis_index = int(self._grid.Ny / 2)
        #     else:
        #         axis = conversions.number_to_letter(dims_with_size_one[0])
        #
        # if not filepath:
        #     filepath = self.folder
        # grid = self._grid
        # geometry = bd.sqrt(1 / bd.to_float(grid.inverse_permittivity))
        # axis = axis.lower()
        #
        # # 去掉作为轴的那一维
        # if axis == 'x':
        #     n = geometry[axis_index, :, :, :]
        # elif axis == 'y':
        #     n = geometry[:, axis_index, :, :]
        # elif axis == 'z':
        #     n = geometry[:, :, axis_index, :]
        # else:
        #     raise ValueError('Parameter "axis" should be x, y or z! ')
        # x = n.shape[0]
        # y = n.shape[1]
        #
        # # It's quite important to transpose n
        # from matplotlib import cm
        # n = bd.transpose(n, [1, 0, 2])
        #
        # if axis == "x":
        #     plt.xlabel('y/um')
        #     plt.ylabel('z/um')
        #     x_stick = x * grid.grid_spacing_y * 1e6
        #     y_stick = y * grid.grid_spacing_z * 1e6
        # elif axis == "y":
        #     plt.xlabel('x/um')
        #     plt.ylabel('z/um')
        #     x_stick = x * grid.grid_spacing_x * 1e6
        #     y_stick = y * grid.grid_spacing_z * 1e6
        # elif axis == "z":
        #     plt.xlabel('x/um')
        #     plt.ylabel('y/um')
        #     x_stick = x * grid.grid_spacing_x * 1e6
        #     y_stick = y * grid.grid_spacing_y * 1e6
        # plt.imshow(bd.numpy(n[:, :, 0]), cmap=cm.jet, origin="lower",
        #            extent=[0, x_stick, 0, y_stick])
        # plt.clim([bd.min(n), bd.max(n)])
        # plt.colorbar()
        # plt.title("refractive_index_real")
        # # 保存图片
        # plt.savefig(fname='%s\\%s_%s=%d.png' % (filepath, 'index', axis, axis_index))
        #
        # # plt.show()
        # plt.clf()
        # plt.close()

    @staticmethod
    def dB_map(grid=None, folder=None, axis=None, field="E", field_axis="z",
               interpolation="spline16", total_time=None, save: bool = True):
        """
        Draw a field dB_map. At least 1 block detector is required. 绘制场分贝图 需要面监视器数据
        @param grid: Photfdtd.Grid
        @param folder: Optional. The folder path to save the dB map. Default to grid.folder. 保存图片的地址，默认为grid.folder
        @param axis: "x" or "y" or "z" 选择绘制dB图的截面
        @param field_axis: {x,y,z} of "E" or "H" field
        @param field: “E”或“H”
        @param interpolation: Optional. 'matplotlib.pyplot.imshow' interpolation 绘图方式
        @param save: bool, to save or not. 是否保存
        @param total_time: Optional, only used for title 模拟经历的时间，可选，仅命名用


        """
        if field not in ("E", "H"):
            raise ValueError("Choose E or H")
        maps = {}
        for detector in grid._grid.detectors:
            if isinstance(detector, fdtd.BlockDetector) and axis in (None, detector.axis):
                maps[detector.name] = viz.dB_map_2D(
                    block_det=detector.real_E() if field == "E" else detector.real_H(),
                    interpolation=interpolation, axis=axis or detector.axis, field=field,
                    field_axis=field_axis, save=save, folder=folder or grid.folder,
                    name_det=detector.name, total_time=total_time or grid._grid.time_passed)
        if not maps:
            raise ValueError("No matching plane detector")
        return maps

    def plot_field(self, axis="y", axis_index=0, field="E", field_axis=None, folder=None, cmap="jet",
                   show_geometry=True, show_field=True, vmax=None, vmin=None):
        """
        Plot a field map at current state. No need for detectors. 绘制当前时刻场分布（不需要监视器）
        @param show_geometry: bool 是否绘制波导结构
        @param show_field: bool 是否绘制场
        @param grid: Photfdtd.Grid
        @param field: "E"或"H"
        @param field_axis: {x,y,z,None} of E or H, if None, the energy intensity of E or H will be plotted
        @param axis: "x"或"y"或"z"表示绘制哪个截面
        @param axis_index: 例如绘制z=0截面 ，则axis设为"z"而axis_index为0
        @param folder: Optional. The folder path to save the dB map. Default to grid.folder. 保存图片的地址，默认为grid.folder
        @param cmap: Optional. matplotlib.pyplot.imshow(cmap)
        @param vmax: Optional. Max value of the color bar. 颜色条的最大、最小值
        @param vmin: Optional. Min value of the color bar.

        """
        return viz.plot_field(grid=self, axis=axis, axis_index=axis_index, field=field, field_axis=field_axis,
                              folder=folder, cmap=cmap, show_geometry=show_geometry, show_field=show_field,
                              vmax=vmax, vmin=vmin)
        # if not show_field:
        #     title = "%s=%i" % (axis, axis_index)
        # elif not field_axis:
        #     title = "%s^2" % field
        # else:
        #     title = f"{field}{field_axis}"
        # if not folder:
        #     folder = grid.folder
        # background_index = grid.background_index
        # grid = grid._grid
        # if not show_field:
        #     if axis == "z":
        #         field = bd.zeros_like(grid.E[:, :, axis_index, 0])
        #     elif axis == "y":
        #         field = bd.zeros_like(grid.E[:, axis_index, :, 0])
        #     elif axis == "x":
        #         field = bd.zeros_like(grid.E[axis_index, :, :, 0])
        # else:
        #     if field == "E":
        #         if not field_axis:
        #             # 能量
        #             # TODO：这种算能量的方法对吗
        #             if axis == "z":
        #                 field = grid.E[:, :, axis_index, 0] ** 2 + grid.E[:, :, axis_index, 1] ** 2 + grid.E[:, :,
        #                                                                                               axis_index,
        #                                                                                               2] ** 2
        #             elif axis == "y":
        #                 field = grid.E[:, axis_index, :, 0] ** 2 + grid.E[:, axis_index, :, 1] ** 2 + grid.E[:,
        #                                                                                               axis_index,
        #                                                                                               :, 2] ** 2
        #             elif axis == "x":
        #                 field = grid.E[axis_index, :, :, 0] ** 2 + grid.E[axis_index, :, :, 1] ** 2 + grid.E[axis_index,
        #                                                                                               :,
        #                                                                                               :, 2] ** 2
        #         else:
        #             if axis == "z":
        #                 field = grid.E[:, :, axis_index, ord(field_axis) - 120]
        #             elif axis == "y":
        #                 field = grid.E[:, axis_index, :, ord(field_axis) - 120]
        #             elif axis == "x":
        #                 field = grid.E[axis_index, :, :, ord(field_axis) - 120]
        #     elif field == "H":
        #         if not field_axis:
        #             # 能量
        #             if axis == "z":
        #                 field = grid.H[:, :, axis_index, 0] ** 2 + grid.H[:, :, axis_index, 1] ** 2 + grid.H[:, :,
        #                                                                                               axis_index,
        #                                                                                               2] ** 2
        #             elif axis == "y":
        #                 field = grid.H[:, axis_index, :, 0] ** 2 + grid.H[:, axis_index, :, 1] ** 2 + grid.H[:,
        #                                                                                               axis_index,
        #                                                                                               :, 2] ** 2
        #             elif axis == "x":
        #                 field = grid.H[axis_index, :, :, 0] ** 2 + grid.H[axis_index, :, :, 1] ** 2 + grid.H[axis_index,
        #                                                                                               :,
        #                                                                                               :, 2] ** 2
        #         else:
        #             if axis == "z":
        #                 field = grid.H[:, :, axis_index, ord(field_axis) - 120]
        #             elif axis == "y":
        #                 field = grid.H[:, axis_index, :, ord(field_axis) - 120]
        #             elif axis == "x":
        #                 field = grid.H[axis_index, :, :, ord(field_axis) - 120]
        #     if not vmax:
        #         # vmax = max(abs(field.min().item()), abs(field.max().item()))
        #         vmax = field.max().item()
        #     if not vmin:
        #         if not field_axis:
        #             vmin = 0
        #         else:
        #             vmin = field.min().item()
        #
        # # 创建颜色图
        # plt.figure()
        # if axis == "x":
        #     x_stick = field.shape[0] * grid.grid_spacing_y * 1e6
        #     y_stick = field.shape[1] * grid.grid_spacing_z * 1e6
        # if axis == "y":
        #     x_stick = field.shape[0] * grid.grid_spacing_x * 1e6
        #     y_stick = field.shape[1] * grid.grid_spacing_z * 1e6
        # if axis == "z":
        #     x_stick = field.shape[0] * grid.grid_spacing_x * 1e6
        #     y_stick = field.shape[1] * grid.grid_spacing_y * 1e6
        # field = bd.numpy(field)
        # plt.imshow(bd.transpose(field), vmin=vmin, vmax=vmax, cmap=cmap,
        #            extent=[0, x_stick, 0, y_stick],
        #            origin="lower")  # cmap 可以选择不同的颜色映射
        # if show_field:
        #     cbar = plt.colorbar()
        # if show_geometry:
        #     geo = bd.sqrt(1 / bd.to_float(grid.inverse_permittivity))
        #
        #     # geo是四维矩阵，取最后一个维度
        #     geo = geo[:, :, :, -1]
        #
        #     # 根据不同的轴选择截面
        #     if axis == "x":
        #         n_to_draw = geo[axis_index, :, :]
        #     elif axis == "y":
        #         n_to_draw = geo[:, axis_index, :]
        #     elif axis == "z":
        #         n_to_draw = geo[:, :, axis_index]
        #
        #     # 创建轮廓数据
        #     contour_data = bd.where(n_to_draw != bd.array(background_index), 1, 0)
        #
        #     plt.contour(
        #         bd.numpy(bd.linspace(0, x_stick, field.shape[0])),
        #         bd.numpy(bd.linspace(0, y_stick, field.shape[1])),
        #         bd.numpy(contour_data.T),
        #         colors='black', linewidths=1)


        # 添加标题和坐标轴标签
        # plt.title(f"{title}")
        #
        # if axis == "z":
        #     plt.xlabel('x/um')
        #     plt.ylabel('y/um')
        # elif axis == "x":
        #     plt.xlabel('y/um')
        #     plt.ylabel('z/um')
        # elif axis == "y":
        #     plt.xlabel('x/um')
        #     plt.ylabel('z/um')
        # if show_field:
        #     fname = "%s//%s_%s=%i.png" % (folder, title, axis, axis_index)
        # else:
        #     fname = "%s//%s.png" % (folder, title)
        # plt.savefig(fname=fname)
        # plt.close()

    @staticmethod
    def plot_fieldtime(grid=None, folder=None, field_axis="z", field="E", index=None, index_3d=None, name_det=None):
        """
        Plot one recorded field component against physical time.
        """
        return viz.plot_fieldtime(grid=grid, folder=folder, field_axis=field_axis,
                                  field=field, index=index, index_3d=index_3d, name_det=name_det)

    def visualize_single_detector(self,
                                  detector=None,
                                  name_det=None,
                                  index=0,
                                  index_3d=None,
                                  field_axis="x",
                                  field="E"):
        """
        Visualization of the result of a single detector
        绘制单个监视器的结果
        @param detector: photfdtd.grid.detector
        @param name_det: 监视器名称
        @param index: 用于线监视器，选择读取数据的点
        @param index_3d: 用于面监视器，选择读取数据的点
        @param field_axis: "x", "y", "z"
        @param field: ”E"或"H"
        @return frequency, spectrum: 频率和频谱
        关于傅里叶变换后的单位：有的人说是原单位，有的人说是原单位乘以积分时积的单位(s)
        https://stackoverflow.com/questions/1523814/units-of-a-fourier-transform-fft-when-doing-spectral-analysis-of-a-signal
        """
        return viz.visualize_single_detector(grid=self, detector=detector, name_det=name_det, index=index,
                                             index_3d=index_3d, field_axis=field_axis, field=field)
        # if field_axis is not None:
        #     # 如果field_axis是字母，转换为数字
        #     if field_axis in ["x", "y", "z"]:
        #         field_axis = conversions.letter_to_number(field_axis)
        # if detector is None and name_det is not None:
        #     # 通过监视器名称找到监视器
        #     for d in self._grid.detectors:
        #         if d.name == name_det:
        #             detector = d
        #
        # if name_det is None:
        #     name_det = detector.name
        #
        # if field == "E":
        #     data = self.read_detector(name_det)[0]
        # elif field == "H":
        #     data = self.read_detector(name_det)[1]
        # # if field == "E":
        # #     data = bd.array(detector.real_E())
        # # elif field == "H":
        # #     data = bd.array(detector.real_H())
        # else:
        #     raise ValueError("Parameter field should be either 'E' or 'H")
        # data = bd.numpy(data)
        # # if data is None:
        # #     detector = self._grid.detectors[0]
        # #     data = bd.array([x for x in detector.detector_values()["%s" % field]])
        #
        # shape = data.shape
        # if data.ndim == 3:
        #     # 线监视器
        #     if not index:
        #         index = int(shape[1] / 2)
        #     indexed_data = data[:, index, field_axis]
        # elif data.ndim == 5:
        #     # 面监视器
        #     if not index_3d:
        #         index_3d = [int(shape[1] / 2), int(shape[2] / 2), int(shape[3] / 2)]
        #     indexed_data = data[:, index_3d[0], index_3d[1], index_3d[2], field_axis]
        #
        # # Spectrum
        # # TODO: consider multiple sources?考虑有不同光源的情况？
        # source = self._try_to_find_source()
        # fr = fdtd.FrequencyRoutines(self._grid, objs=indexed_data)
        # spectrum_freqs, spectrum = fr.FFT(
        #     freq_window_tuple=[source.frequency - source.bandwidth,
        #                        source.frequency + source.bandwidth], )
        # # spectrum是复值
        #
        # ### 试试ufdtd书中的方法，对空间中每个点的电场分别傅里叶变换
        # # F = bd.empty(shape=data[0].shape, dtype=object)
        # # for i in range(data[0].shape[0]):
        # #     for j in range(3):
        # #         fr = fdtd.FrequencyRoutines(self._grid, objs=data[:, i, j])
        # #         spectrum_freqs, spectrum = fr.FFT(
        # #             freq_window_tuple=[source.frequency - source.bandwidth,
        # #                             source.frequency + source.bandwidth], )
        # #         F[i, j] = abs(spectrum)
        # ###
        #
        # # TODO: 目前只考虑了线监视器
        # length = bd.numpy(bd.linspace(0, shape[1], shape[1]) * self._grid.grid_spacing_x)
        # time = bd.numpy(bd.linspace(0, shape[0], shape[0]) * self._grid.time_step * 1e15)
        #
        # # 创建一个画布，包含两个子图
        # fig, axes = plt.subplots(2, 2, figsize=(12, 6))  # 1行2列的子图
        #
        # # 左侧子图: Space distribution at when the field is maximum
        # flattened_index = bd.argmax(data)
        # time_step_max_field = bd.unravel_index(flattened_index, data.shape)[0]
        # if data.ndim == 3:
        #     axes[0][0].plot(length * 1e6, data[time_step_max_field, :, field_axis])
        #     # axes[0][0].set_xticks()  # 每隔10个显示一个刻度
        #     axes[0][0].set_xlabel('um')
        #     axes[0][0].set_ylabel("E (V/m)")
        #     axes[0][0].set_title(f"Space distribution of {name_det} at {time_step_max_field * self._grid.time_step * 1e15} fs")
        #     axes[0][0].legend(["Detector profile"])
        # elif data.ndim == 5:
        #     # 绘制 2D 颜色图
        #     im = axes[0][0].imshow(bd.transpose(bd.squeeze(data[time_step_max_field, :, :, :, field_axis])), cmap="viridis", aspect="auto", origin="lower")
        #     # 添加颜色条
        #     plt.colorbar(im, ax=axes[0][0])
        #     # 设置标题和标签
        #     axes[0][0].set_title("Space distribution")
        #     if detector.axis == "x":
        #         axes[0][0].set_xlabel("Y")
        #         axes[0][0].set_ylabel("Z")
        #     if detector.axis == "y":
        #         axes[0][0].set_xlabel("X")
        #         axes[0][0].set_ylabel("Z")
        #     if detector.axis == "z":
        #         axes[0][0].set_xlabel("X")
        #         axes[0][0].set_ylabel("Y")
        #     # axes[0][0].set_xticks()  # 每隔10个显示一个刻度
        #     axes[0][0].set_title(f"Space distribution of {name_det} at {time_step_max_field * self._grid.time_step * 1e15} fs")
        #     axes[0][0].legend(["Detector profile"])
        #
        #
        # # 右侧子图: Time Signal 图
        # if data.ndim == 3:
        #     axes[0][1].plot(time, data[:, index, 0], label="Ex")
        #     axes[0][1].plot(time, data[:, index, 1], label="Ey")
        #     axes[0][1].plot(time, data[:, index, 2], label="Ez")
        # else:
        #     axes[0][1].plot(time, data[:, index_3d[0], index_3d[1], index_3d[2], 0], label="Ex")
        #     axes[0][1].plot(time, data[:, index_3d[0], index_3d[1], index_3d[2], 1], label="Ey")
        #     axes[0][1].plot(time, data[:, index_3d[0], index_3d[1], index_3d[2], 2], label="Ez")
        # axes[0][1].set_xlabel('fs')
        # axes[0][1].set_ylabel("E (V/m)")
        # axes[0][1].set_title(f"Time Signal of {name_det}")
        # axes[0][1].legend()
        #
        # # Spectrum
        # axes[1][0].plot(spectrum_freqs * 1e-12, abs(spectrum))
        # axes[1][0].set_xlabel('frequency (THz)')
        # axes[1][0].set_ylabel(f"|E{conversions.number_to_letter(field_axis)}| (V/m)")
        # axes[1][0].set_title(f"Spectrum of {name_det}")
        #
        # axes[1][1].plot(constants.c / spectrum_freqs * 1e6, abs(spectrum))
        # axes[1][1].set_xlabel('wavelength (um)')
        # axes[1][1].set_ylabel(f"|E{conversions.number_to_letter(field_axis)}| (V/m)")
        # axes[1][1].set_title(f"Spectrum of {name_det}")
        #
        # plt.tight_layout()
        #
        # file_name = f"{name_det} profile"
        # plt.savefig(os.path.join(self.folder, f"{file_name}.png"))
        #
        # plt.close()
        #
        # return spectrum_freqs * 1e-12, spectrum

    def visualize_detectors(self,
                          field_axis="x",
                          field="E"):
        """
        绘制所有监视器的频谱。Draw the spectrum of all detectors.
        @param field_axis: "x", "y", "z"
        @param field: ”E"或"H"
        NOTE：
            This function will plot the spectrum of all detectors in the grid by
            using visualize_single_detector() for each one.
            这个函数使用 visualize_single_detector() 绘制网格中所有监视器的频谱。
        """
        return viz.visualize_detectors(grid=self, field_axis=field_axis, field=field)
        # # TODO: axis参数与其他可视化参数一致
        # if field_axis is not None:
        #     field_axis = conversions.letter_to_number(field_axis)
        # # spectrums = bd.empty(self._grid.detectors.shape)
        # # names = bd.empty(self._grid.detectors.shape)
        # for d in self._grid.detectors:
        #     freqs, spectrum = self.visualize_single_detector(detector=d, field=field, field_axis=field_axis)
        #     plt.plot(freqs, abs(spectrum), linestyle='-', label=d.name)
        # source, __, spectrum_source = self.source_data()
        # plt.plot(freqs, spectrum_source, linestyle='-', label=source.name)
        #
        # plt.ylabel('%s%s' % (field, conversions.number_to_letter(field_axis)))
        # plt.xlabel("frequency (THz)")
        # plt.title("Spectrum of detectors")
        # plt.legend()
        # file_name = "Spectrum of detectors"
        # plt.savefig(os.path.join(self.folder, f"{file_name}.png"))
        # plt.close()



    def visualize(self, axis: object = None, axis_index: int = None, field: str = "E", field_axis: str = None) -> None:
        """
        Generally visualize the grid, including field, energy, and detector data.
        可视化仿真结果，包括折射率分布，场分布，频谱和所有监视器结果。
        @param axis: axis to visualize, e.g., "x", "y", "z". If None, it will automatically detect.
        @param axis_index: int, the index of the axis to visualize. If None, it will be set to the middle of the axis.
        @param field: "E" or "H", the field to visualize. Default is "E".
        @param field_axis: str, the axis of the field to visualize, e.g., "x", "y", "z". If None, it will use the source's polarization.
        """
        # TODO: wl 能自动找到脉冲范围
        return viz.visualize(grid=self, axis=axis, axis_index=axis_index, field=field, field_axis=field_axis)
        # if axis is None:
        #     # 自动检测要绘制的维度
        #     dims_with_size_one = [i for i, size in enumerate(self._grid.inverse_permittivity.shape) if size == 1]
        #     axis = conversions.number_to_letter(dims_with_size_one[0] if dims_with_size_one else 1)
        #
        # axis_index = axis_index or self._grid.inverse_permittivity.shape[conversions.letter_to_number(axis)] // 2
        #
        # # 获取 source 数据
        # for s in self._grid.sources:
        #     source, _, _ = self.source_data(source_name=s.name)
        #
        # # 获取 field_axis
        # if field_axis is None:
        #     field_axis = getattr(source, "polarization", None)
        #     if field_axis is None:
        #         print("Grid.visualize: No source found in grid")
        #
        # self.save_fig(axis=axis, axis_index=axis_index)
        # self.save_fig(axis=axis, axis_index=axis_index, show_energy=True)
        # self.plot_n(axis=axis, axis_index=axis_index)
        # self.plot_field(grid=self, field=field, field_axis=field_axis, axis=axis, axis_index=axis_index)
        #
        # if self._grid.detectors:  # 检查是否为空
        #     self.visulize_detector(field_axis=field_axis, field=field)
        #
        #     for detector in self._grid.detectors:
        #         # self.detector_profile(detector_name=detector.name, field=field, field_axis=field_axis)
        #         # self.plot_fieldtime(grid=self, field=field, field_axis=field_axis, name_det=detector.name)
        #         if isinstance(detector, fdtd.detectors.BlockDetector):
        #             self.dB_map(grid=self, field=field, field_axis=field_axis)
        #         # self.calculate_Transmission(detector_name=detector.name, source_name=self._try_to_find_source().name)
