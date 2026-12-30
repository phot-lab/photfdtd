import numpy as np
import photfdtd.fdtd.backend as bd
from .waveguide import Waveguide


class Arc(Waveguide):
    """圆弧
    outer_radius: 外环半径
    length: 波导y厚度
    x,y,z: 圆心位置
    width: 波导宽度
    refractive_index:折射率
    name: 名称
    angle_phi: 与x轴正方向夹角, 单位: rad
    angle_psi: 张角/rad
    background_index: 环境折射率
    angle_unit: bool: True if using angle unit.如果输入为角度单位为angle，选择True
    priority: the priority of the waveguide( high index indicates high priority).
    """
    def __init__(
            self,
            outer_radius: int or float = 60,
            ylength: int or float = 20,
            x: int or float = None,
            y: int or float = None,
            z: int or float = None,
            width: int or float = 20,
            refractive_index: float = 3.47,
            name: str = "arc",
            angle_phi: float = 0,
            angle_psi: float = 0,
            angle_unit: bool = True,
            grid=None,
            priority: int = 1
    ) -> None:
        g = grid._grid
        ylength, y = grid._handle_unit([ylength, y], g.grid_spacing_y)
        outer_radius, width = grid._handle_unit([outer_radius, width], g.grid_spacing_x)
        if not 0 < width <= outer_radius:
            raise ValueError("Arc width must be resolved and no greater than its outer radius")
        self.outer_radius = int(outer_radius)
        self.phi, self.psi = np.deg2rad([angle_phi, angle_psi]) if angle_unit else (angle_phi, angle_psi)
        if y is None:
            y = grid._grid_ylength // 2
        super().__init__(xlength=outer_radius, ylength=ylength, zlength=outer_radius, x=x,
                         y=y-ylength//2, z=z, width=width, name=name,
                         refractive_index=refractive_index, reset_xyz=False, grid=grid, priority=priority)

    def _compute_permittivity(self):
        # XZ distances in units of dx. For integral radii, dx defines the
        # physical radius even on grids with dz != dx.
        ratio = self.grid._grid.grid_spacing_z / self.grid._grid.grid_spacing_x
        r = self.outer_radius
        rz = int(np.floor(r/ratio+1e-10))
        x = np.arange(-r, r+1)[:, None]
        z = np.arange(-rz, rz+1)[None, :]*ratio
        radial = np.hypot(x, z)
        mask = radial <= r + 1e-10
        if r > self.width:
            mask &= radial > r-self.width + 1e-10
        angle = (np.arctan2(z, x) - self.phi) * (-1 if self.psi < 0 else 1)
        mask &= np.mod(angle+1e-12, 2*np.pi) <= abs(self.psi) + 2e-12
        i, j = np.nonzero(mask)
        if i.size == 0:
            raise ValueError("Arc is not resolved on this mesh")
        self.x += int(i.min())-r
        self.z += int(j.min())-rz
        support = mask[i.min():i.max()+1, None, j.min():j.max()+1]
        self.xlength, _, self.zlength = support.shape
        self._material_mask = bd.array(support) != 0
        self.permittivity = bd.ones((self.xlength, self.ylength, self.zlength)) * self.background_index**2
        self.permittivity += self._material_mask * (self.refractive_index**2-self.background_index**2)



