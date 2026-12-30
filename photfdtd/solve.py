# import utils
import photfdtd.philsol as ps
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from os import path
import photfdtd.fdtd as fdtd
import os


class Solve:
    """
    绘制二维截面、计算波导模式，通过加入philsol包实现 https://github.com/philmain28/philsol
    # TODO:似乎有更好的库来代替philsol？
    """

    def __init__(self,
                 grid,
                 axis: str = 'x',
                 axis_index: int = None,
                 index: int = 0,
                 filepath: str = None

                 ):
        '''
        23.03.18
        本函数除了作为__init__函数，其主要功能是将fdtd.grid变量及其内部保存的waveguide映射到矩阵self.geometry中。
        self.geometry是一个四维矩阵 [x,y,z,3]，这是因为对于各向异性材料，它们在x，y，z三个方向上折射率不同，所以需要四维才能表现。
        但暂时还不能编辑各向异性材料
        :param grid: photfdtd.fdtd.grid
        :param: axis: 哪个轴的截面
        :param: axis_index/index: index of the axis choosed 轴上哪点
        :param: filepath: 保存图片的文件夹，省略时跟随 grid.folder
        '''
        self.grid = grid._grid
        self.axis = axis.lower()
        if self.axis not in ("x", "y", "z"):
            raise ValueError('Parameter "axis" should be x, y or z!')
        self.index = index if axis_index is None else axis_index
        self.filepath = filepath or grid.folder
        if self.filepath is None:
            from ._paths import new_output_dir
            self.filepath = new_output_dir("modes")
        section = [slice(None)] * 3
        section["xyz".index(self.axis)] = self.index
        self._section = tuple(section)
        self._geometry = None
        self._check_section_materials()
        if hasattr(self.grid, "inverse_permittivity_region"):
            section_data = self.grid.inverse_permittivity_region(self._section)
        else:
            section_data = self.grid.inverse_permittivity[self._section]
        self.n = self._indices(section_data)
        self.x, self.y = self.n.shape[:2]
        self.transverse = tuple(i for i in range(3) if i != "xyz".index(self.axis))
        if self.axis == "z":
            self.dx = self.grid.grid_spacing_x * 1e6
            self.dy = self.grid.grid_spacing_y * 1e6
        elif self.axis == "y":
            self.dx = self.grid.grid_spacing_x * 1e6
            self.dy = self.grid.grid_spacing_z * 1e6
        elif self.axis == "x":
            self.dx = self.grid.grid_spacing_y * 1e6
            self.dy = self.grid.grid_spacing_z * 1e6

    def _check_section_materials(self):
        """The FDE operator accepts diagonal epsilon and unit relative mu.

        An FDTD conductivity correction is not a refractive index. Reject
        it only when it affects the chosen section. Never materialize a
        broadcast magnetic volume just to inspect one plane.
        """
        g = self.grid
        def differs(value, reference):
            if getattr(value, "ndim", 0) >= 3:
                value = value[self._section]
            return bool((value != reference).any()) if hasattr(value, "ndim") else value != reference

        mu = getattr(g, "_inverse_permeability", None)
        if mu is None:
            mu = getattr(g, "inverse_permeability", 1.)
        if differs(mu, 1.):
            raise ValueError("FDE requires unit relative permeability on the selected plane")
        decay = getattr(g, "_gui_decay", None)
        loss = decay is not None and differs(decay, 1.)
        normal = "xyz".index(self.axis)
        for obj in getattr(g, "_losses", ()):
            where = obj.region[normal]
            location = self.index % g.shape[normal]
            if where.start <= location < where.stop:
                values = obj.absorption_factor.take(location-where.start, axis=normal) if isinstance(
                    obj.absorption_factor, np.ndarray) else obj.absorption_factor.select(normal, location-where.start)
                loss |= bool((values != 0).any())
        if loss:
            raise ValueError("FDTD conductivity cannot be treated as lossless. Supply an explicit complex "
                             "index at the requested wavelength to philsol.eigen_build")

    @staticmethod
    def _indices(inverse_permittivity):
        if hasattr(inverse_permittivity, "detach"):
            inverse_permittivity = inverse_permittivity.detach().cpu().numpy()
        dtype = np.complex128 if np.iscomplexobj(inverse_permittivity) else np.float64
        result = np.array(inverse_permittivity, dtype=dtype, copy=True)
        np.divide(1, result, out=result)
        return np.sqrt(result, out=result)

    @property
    def geometry(self):
        """Create the full four-dimensional index volume only on demand."""
        if self._geometry is None:
            self._geometry = self._indices(self.grid.inverse_permittivity)
            plane = self._geometry[self._section]
            plane[...] = self.n
            self.n = plane
        return self._geometry

    @geometry.setter
    def geometry(self, value):
        self._geometry = value

    def plot(self):
        """Plot the refractive index of the selected section."""
        plt.imshow(self.n[:, :, 0].real.T, cmap=cm.jet, origin="lower",
                   extent=[0, self.x * self.dx, 0, self.y * self.dy])
        plt.clim([np.amin(self.n.real), np.amax(self.n.real)])
        # plt.xlim((0, self.n.shape[0] * self.grid.grid_spacing * 1e6))
        # plt.ylim((0, self.n.shape[1] * self.grid.grid_spacing * 1e6))
        if self.axis == "x":
            plt.xlabel('y/um')
            plt.ylabel('z/um')
        elif self.axis == "y":
            plt.xlabel('x/um')
            plt.ylabel('z/um')
        elif self.axis == "z":
            plt.xlabel('x/um')
            plt.ylabel('y/um')
        plt.colorbar()
        plt.title("refractive_index_real")
        # 保存图片
        image_name = f"index_{self.axis}={self.index}.png"
        os.makedirs(self.filepath, exist_ok=True)
        image_path = os.path.join(self.filepath, image_name)

        plt.savefig(fname=image_path)

        # plt.show()
        plt.clf()
        plt.close()

    def calculate_mode(self,
                       lam: float = 1550e-9,
                       neff: float = None,
                       neigs: int = 1,
                       x_boundary_low=None, y_boundary_low=None,
                       x_boundary_high=None, y_boundary_high=None,
                       x_thickness_low: int or float = None, y_thickness_low: int or float = None,
                       x_thickness_high: int or float = None, y_thickness_high: int or float = None,
                       background_index=None
                       ):
        """
        Solve in the local transverse plane with exp(iβs−iωt).
        Returned components use global XYZ, dimensionless E and Z0 H
        with unit Eu/Ev vector norm. Arrays use the visible axes in XYZ
        order. Spacing outputs are in μm, lam in m. The light-line filter
        retains lossy candidates. Check PML convergence before inferring
        a loss from 8.68589 * 2π * Im(neff) / lam in dB/m.
        @param lam: 波长（m）
        @param neff: 在neff周围计算模式
        @param neigs: 计算模式数
        @param x_boundary_low: "pml"或"zero"，分别表示pml或零值边界
        @param y_boundary_low:
        @param x_thickness_low: int表示pml边界的厚度
        @param y_thickness_low:
        @param x_boundary_high:
        @param y_boundary_high:
        @param x_thickness_high:
        @param y_thickness_high:
        @param background_index: Background refractive index, no need to set manually
        @return:
        """
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError("Wavelength must be positive in metres")
        if background_index is None:
            background_index = self.grid.background_index
        background_index = float(background_index)
        if not np.isfinite(background_index) or background_index <= 0:
            raise ValueError('Background index must be positive')
        if neff is None:
            neff = np.max(self.n)
        self.lam = lam * 1e6
        self.k = 2 * np.pi / self.lam

        # Resolve each active wall separately. An omitted wall must not
        # prevent conversion of the other widths from meters to grid cells.
        transverse = "xyz".replace(self.axis, "")

        def width(boundary, value, axis):
            if boundary != "pml":
                return 0
            return self.grid._handle_distance(lam / 4 if value is None else value, axis)

        x_thickness_low = width(x_boundary_low, x_thickness_low, transverse[0])
        x_thickness_high = width(x_boundary_high, x_thickness_high, transverse[0])
        y_thickness_low = width(y_boundary_low, y_thickness_low, transverse[1])
        y_thickness_high = width(y_boundary_high, y_thickness_high, transverse[1])

        # Keep the two visible slice axes in array order. Only the vector
        # components change basis. H is axial, so an odd permutation
        # requires a handedness sign when mapping it back to global XYZ.
        normal = "xyz".index(self.axis)
        axes = (*self.transverse, normal)
        permutation = np.argsort(axes)
        orientation = -1 if normal == 1 else 1
        local_n = np.take(self.n, axes, axis=2) if normal != 2 else self.n
        P, matrices = ps.eigen_build(self.k, local_n, self.dx, self.dy,
                                     x_boundary_low=x_boundary_low, y_boundary_low=y_boundary_low,
                                     x_thickness_low=x_thickness_low,
                                     y_thickness_low=y_thickness_low, x_boundary_high=x_boundary_high,
                                     y_boundary_high=y_boundary_high, x_thickness_high=x_thickness_high,
                                     y_thickness_high=y_thickness_high, background_index=background_index)
        beta_in = 2. * np.pi * neff / self.lam
        self.beta, Ex_field, Ey_field = ps.solve.solve(P, beta_in, neigs=neigs)

        del P
        indices = self.beta * self.lam / (2 * np.pi)
        # Do not mistake physical attenuation for a failed eigensolve.
        # This light-line test selects candidates, not a leakage-loss bound.
        guided = indices.real > background_index
        if not np.all(guided):
            self.beta = self.beta[guided]
            indices = indices[guided]
            Ex_field = Ex_field[guided]
            Ey_field = Ey_field[guided]
        self.effective_index = indices
        if np.all(self.n.imag >= 0) and np.any(indices.imag < -1e-10):
            import warnings
            warnings.warn("Negative Im(neff) for passive media. Check mesh, exterior padding and PML "
                          "convergence before interpreting attenuation", RuntimeWarning, stacklevel=2)
        print(f"{neigs - len(indices)} modes at or below the background light line were discarded")
        print("neff=", self.effective_index)

        names = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
        fields = {name: [] for name in names}
        for beta, ex, ey in zip(self.beta, Ex_field, Ey_field):
            ez, hx, hy, hz = ps.construct.extra_feilds(self.k, beta, ex, ey, matrices)
            local_e = (ex, ey, ez)
            local_h = (hx, hy, hz)
            for j, component in enumerate(permutation):
                fields[names[j]].append(local_e[component].reshape(self.x, self.y, order="F"))
                h = local_h[component] if orientation == 1 else -local_h[component]
                fields[names[3+j]].append(h.reshape(self.x, self.y, order="F"))

        return {"number_of_modes": len(indices), "axis": self.axis,
                "grid_spacing_x": self.dx, "grid_spacing_y": self.dy,
                "lam": lam, "effective_index": indices, **fields}

    @staticmethod
    def draw_mode(filepath,
                  data: dict = None,
                  content: str = "amplitude",
                  number:int=0
                  ) -> None:
        '''
        绘制模式，保存图片与相应的有效折射率
        :param filepath:
        :param data: dic returned by calculated_mode
        :param content: "real_part", "amplitude", "imaginary_part", "phase"
        :param number: number of arrows to draw, default is 0, which means no arrows
        :return: None
        '''
        axis = str(data["axis"])
        transverse = "xyz".replace(axis, "")
        dx, dy = data["grid_spacing_x"], data["grid_spacing_y"]  # μm
        choices = {"real_part":np.real,"amplitude":np.abs,"imaginary_part":np.imag,"phase":np.angle}
        if content not in choices or number < 0:
            raise ValueError("Invalid field view or arrow count")
        os.makedirs(filepath,exist_ok=True)
        for i, neff in enumerate(data["effective_index"]):
            def picture(values, title, suffix, arrows=None):
                fig, ax = plt.subplots()
                extent = (0, values.shape[0]*dx, 0, values.shape[1]*dy)
                image = ax.imshow(values.T, cmap=cm.jet, origin="lower", extent=extent)
                fig.colorbar(image, ax=ax)
                ax.set(xlabel=transverse[0]+"/μm", ylabel=transverse[1]+"/μm",
                       title=f"{title}\n neff={neff:.6f}")
                if arrows is not None and number:
                    side = max(1,int(np.sqrt(number)))
                    step = tuple(max(1,int(np.ceil(n/side))) for n in values.shape)
                    u,v = arrows
                    rows = np.arange(0,len(u),step[0])
                    cols = np.arange(0,u.shape[1],step[1])
                    pick = np.ix_(rows,cols)
                    ax.quiver((rows+.5)*dx,(cols+.5)*dy,u[pick].T,v[pick].T,
                              angles="xy", color="white",pivot="middle")
                fig.tight_layout()
                fig.savefig(path.join(filepath, f"mode{i+1}_{suffix}.png"))
                plt.close(fig)
            for key in ("Ex","Ey","Ez","Hx","Hy","Hz"):
                picture(choices[content](data[key][i]), f"{content} of {key}", content+"_"+key)
            for family in "EH":
                intensity = sum(np.abs(data[family+a][i])**2 for a in "xyz")
                arrows = None
                label = "|Z0 H|²"
                if family == "E":
                    x,y = (data["E"+a][i] for a in transverse)
                    peak = max((x,y),key=lambda arr: np.max(abs(arr)))
                    phase = np.exp(-1j*np.angle(peak.flat[np.argmax(abs(peak))]))
                    arrows = (np.real(x*phase),np.real(y*phase))
                    fraction = Solve.calculate_TEfraction(*(data["E"+a][i] for a in "xyz"),axis,dx)
                    label = f"|E|² · E{transverse[0]} transverse fraction {fraction:.1%}"
                picture(intensity,label,family+"_intensity",arrows)

    @staticmethod
    def save_mode(folder, dic, index: int = None, format: str = "npz"):
        """Save the legacy keys, keeping a mode axis even for index zero."""
        data = dict(dic)
        if index is not None:
            for key in ("effective_index","Ex","Ey","Ez","Hx","Hy","Hz"):
                data[key] = np.asarray(dic[key])[[index]]
            data["number_of_modes"] = 1
        os.makedirs(folder, exist_ok=True)
        if format == "npz":
            np.savez(path.join(folder, "saved_modes"), **data)
        elif format == "txt":
            with np.printoptions(threshold=np.inf):
                with open(path.join(folder,"saved_modes.txt"),"w",encoding="utf8") as stream:
                    for key,value in data.items():
                        stream.write(f"{key} {value}\n")
        else:
            raise ValueError("Expected npz or txt")

    @staticmethod
    def read_mode(folder):
        filename = os.fspath(folder)
        if not filename.endswith("saved_modes.npz"):
            filename = path.join(filename, "saved_modes.npz")
        with np.load(filename,allow_pickle=False) as readings:
            data = dict(readings)
        # Older single-mode archives omitted the leading axis.
        if data["effective_index"].ndim == 0:
            for key in ("effective_index","Ex","Ey","Ez","Hx","Hy","Hz"):
                data[key] = data[key][None]
            data["number_of_modes"] = 1
        return data

    @staticmethod
    def calculate_TEfraction(Ex, Ey, Ez,
                             axis,
                             grid_spacing
                             ) -> float:
        """
        计算单个模式的TE polarization Fraction
        """
        # TODO:获取网格的横截面积,仅适用于均匀网格，当x,y,z方向的网格大小不一样的时候，这个网格积分得进行修改
        grid_area=grid_spacing**2
        # 计算 |E_x|^2, |E_y|^2, |E_z|^2
        Ex2 = np.abs(Ex)**2
        Ey2 = np.abs(Ey)**2
        Ez2 = np.abs(Ez)**2
        if axis == 'x':
            numerator = np.sum(Ey2) * grid_area#分子
            denominator=np.sum(Ey2 + Ez2) * grid_area#分母
        elif axis == 'y':
            numerator = np.sum(Ex2 ) * grid_area
            denominator=np.sum(Ex2 + Ez2) * grid_area
        elif axis == 'z':
            numerator = np.sum(Ex2 ) * grid_area
            denominator=np.sum(Ex2 + Ey2) * grid_area
        TE_fraction = numerator / denominator if denominator != 0 else 0
        return TE_fraction





        #pass
        #
        # f = [0] * self.neigs
        # for i in range(self.neigs):
        #     f[i] = self.Ey_fields[i].real / self.Ex_fields[i].real
        #     plt.figure()
        #     plt.pcolor(self.x, self.y, self.n[:, :, 0], cmap=cm.Blues_r)
        #     plt.clim([1, bd.amax(self.n)])
        #
        #     plot_matrix = bd.transpose(f[i].real)
        #     levels = bd.linspace(bd.min(plot_matrix), bd.max(plot_matrix), n_levels + 2)
        #     plt.pcolor(self.x, self.y, plot_matrix, cmap=cm.jet)
        #
        #     plt.savefig(fname='%s\\%s%f.png' % (self.filepath, 'EyEz', self.effective_index[i]))
        #     # plt.show()
        #     plt.close()

    def sweep(self,
              steps: int = 5,
              lams: list = []):
        # 在[lams[0], lams[1]]范围内计算steps个点, lam单位为um
        lams = np.linspace(lams[0], lams[1], steps)

        # phisol包在这里使用了一个函数来猜测扫描区间内折射率随波长的变化，但由于我们已经有材料库，所以应该用材料库的数据来估算。
        # TODO：这段代码暂时没用，有时间完成它
        # A = 2.17954368571
        # B = bd.log(2.17954368571 / 1.75292972992) / 0.7
        # self.n_guess = A * bd.exp(- B * (self.lam - 0.3))
        # 暂时用下式估算（只是测试代码是否可用，在物理上没有意义！）

        pass
        # n = bd.zeros((steps, self.n.shape[0], self.n.shape[1], self.n.shape[2]))
        # for i in range(steps):
        #     n[i] = self.n
        #     env_index = bd.zeros((self.n.shape[0], self.n.shape[1], self.n.shape[2]))
        #     env_index += bd.sqrt(bd.amax(self.grid.inverse_permittivity) * bd.amax(self.grid.inverse_permeability))
        #     # mask.shape=(self.n.shape[0], self.n.shape[1], self.n.shape[2]), 其元素为True或False
        #     mask = n[i] != env_index
        #     # 若折射率!=环境折射率，则减去波长/10（仅为测试）
        #     n[i][mask] -= lams[i] / 10
        #
        # # 有必要计算多个模式吗？
        # neigs = 5
        #
        # # 由self.Ex_fields还原calculate_mode函数中的Ex
        # Ex = bd.array([bd.ravel(E_field) for E_field in self.Ex_fields])
        # Ex = bd.reshape(Ex, (self.neigs, self.Ex_fields[0].shape[0] * self.Ex_fields[0].shape[1]))
        # Ey = bd.array([bd.ravel(E_field) for E_field in self.Ey_fields])
        # Ey = bd.reshape(Ex, (self.neigs, self.Ey_fields[0].shape[0] * self.Ey_fields[0].shape[1]))
        #
        # # E_in将作为E_trial输入到函数ps.solve.solve中，其作用是作为迭代的起始向量，它是(self.neigs, self.grid.xlength*self.grid.ylength)的ndarray
        # E_in = bd.concatenate((Ex[0], Ey[0]))
        #
        # # Now we have a go sweeping
        # beta_out = []
        # Ey_plot = []
        # Ex_plot = []
        #
        # # n_trial是一个规格为（steps)的一维矩阵，其值为材料在对应波长的折射率
        # # 这句代码仅作测试，没有物理意义！
        # n_trial = bd.amax(self.n) - lams / 10
        #
        # # TODO: Fix complex casting warning （这是phisol包原作者留下的TODO，看不懂什么意思）
        # for i in range(steps):
        #     k = 2. * bd.pi / lams[i]
        #     P, _ = ps.eigen_build(k, n[i], self.grid.grid_spacing * 1e6, self.grid.grid_spacing * 1e6)
        #
        #     # TODO: Fix complex casting warning
        #     # 为什么要计算neigs个模式
        #     beta, Ex, Ey = ps.solve.solve(P,
        #                                   2. * n_trial[i] * bd.pi / lams[i],
        #                                   E_trial=E_in,
        #                                   neigs=neigs)
        #
        #     Ey_plot.append(
        #         [bd.reshape(E_vec, (self.Ex_fields[0].shape[0], self.Ex_fields[0].shape[1])) for E_vec in Ey])
        #     Ex_plot.append(
        #         [bd.reshape(E_vec, (self.Ex_fields[0].shape[0], self.Ex_fields[0].shape[1])) for E_vec in Ex])
        #     beta_out.append(beta)
        #
        # index = 0  # Select starting mode
        #
        # # Ex_plot的形状：[5,10,200,50] 指steps, neigs, x, y
        # # Initialise sweep trace arrays
        # beta_trace = [beta_out[0][index]]
        # Eyplottrace = [Ey_plot[0][index]]
        # Explottrace = [Ex_plot[0][index]]
        #
        # E_trace = []  # New reordering method. WIP
        #
        # # Plot selected mode for testing
        # # plt.figure()
        # # xend = bd.size(x)
        # # yend = bd.size(y)
        # # plt.pcolor(x, y, bd.transpose(Eyplottrace[0].real), cmap=cm.jet)
        # # plt.title("Initial selected mode")
        # # plt.show()
        #
        # # Do sweep
        # indices = []  # Create an array to log the original position of the fundamental (just used for debugging)
        # for i in range(steps - 1):
        #     # Takes product of all modes with all next modes the largest value should be the same mode!
        #     # 使用了 numpy.einsum() 函数来计算两个电场 Ey_plot[i] 和 Ey_plot[i+1] 的张量积
        #     prod_next = abs(bd.einsum('kij, lij', Ey_plot[i], Ey_plot[i + 1]))
        #
        #     # 将当前时刻的电场矩阵（Ey_plot[i]）与下一时刻的电场矩阵的内积（prod_next）进行乘积运算（bd.einsum('kij, kl', Ey_plot[i], prod_next)），
        #     # 并将结果添加到电场轨迹列表 E_trace 中
        #     E_trace.append(bd.einsum('kij, kl', Ey_plot[i], prod_next))  # New reordering method. WIP
        #
        #     # 找到一个多维数组prod_next中指定行index中的最大值，然后返回这个最大值在该行的列索引
        #     # 我估计这是在找不同波长下的基模，假如想看其他模式的扫描图，就得更改代码
        #     # TODO:完成它
        #     index = bd.argmax(prod_next[index, :])
        #     indices.append(index)  # Append the index, for debugging
        #
        #     beta_trace.append(beta_out[i + 1][index])
        #     Eyplottrace.append(Ey_plot[i + 1][index])
        #     Explottrace.append(Ex_plot[i + 1][index])
        #
        # print(indices)  # Show indices, for debugging
        #
        # # Now we can plot the dispersion and e field
        # plt.figure()
        # plt.plot(lams, bd.real(beta_trace))
        # plt.xlabel('$/lambda / /mu m$')
        # plt.ylabel(r'$/beta [ /mu m^{-1} ]$')
        # plt.title("Structure dispersion")
        # plt.savefig(fname='%s\\%s.png' % (self.filepath, 'wavelength_beta'))
        # plt.close()
        #
        # # Finally plot the mode at some sweep position 'some_random_point', for testing
        # # plt.figure()
        # # some_random_point = -1  # Last value in sweep
        # # xend = bd.size(x)
        # # yend = bd.size(y)
        # # plt.pcolor(x, y, bd.transpose(Eyplottrace[some_random_point].real), cmap=cm.inferno)
        # # plt.title("Selected mode")
        # plt.show()
