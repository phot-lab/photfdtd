# 正交非均匀 Yee 网格

## 坐标与时间

每轴长度向量 h 包含 N 个正数，单位为米。原胞边界为累积和，左端为零。第 i 个原胞中心在左边界加 hᵢ/2 处。对偶宽度 d₀ = h₀，dᵢ = (hᵢ₋₁ + hᵢ)/2。Ex 沿 X 取原胞中心，沿 Y、Z 取低侧边界。Hx 沿 X 取低侧边界，沿 Y、Z 取中心。其余分量循环置换。单格退化轴不参与空间差分，显示坐标为零。

更新 H 时用 (Eᵢ₊₁ − Eᵢ)/hᵢ，更新 E 时用 (Hᵢ − Hᵢ₋₁)/dᵢ。开放外边界补足原有的单侧差分。Ex 的积分体积是 hₓdᵧd_z，Hx 是 dₓhᵧh_z。采用各分量对应的体积加权时，正反向差分互为负伴随。无损、无源、无 PML 时可检查交错能量

$$
W = \tfrac12\sum_i\left(V^E_i\epsilon_i E_i^n E_i^{n+1}
   + V^H_i\mu_i (H_i^{n+1/2})^2\right).
$$

每轴差分范数不超过 2/min(h)。标准化 CFL 系数 C 缺省 0.99，显式传入 courant_number 时 C 为它乘有效维数的平方根。全域统一步长为

$$
\Delta t=\frac{C}{c\sqrt{\sum_{a\ \mathrm{active}}(\min h_a)^{-2}}}.
$$

各方向最小介电率与磁导率之积必须严格大于 C²，含浮点裕量。加密降低存储开销的对照是全域细网格。与全域粗网格相比，因时间步变短，总计算时间可能上升。

## Python

```python
import numpy as np
from photfdtd import fdtd
from photfdtd.fdtd.mesh import widths_nm

hx, hy, hz = widths_nm(
    (128, 72, 1), 40,
    [dict(axis="x", start_nm=1400, end_nm=2400, spacing_nm=10, growth=1.25)],
    pml=8,
)
g = fdtd.Grid((len(hx), len(hy), len(hz)), grid_spacing=40e-9,
              cell_widths=(hx*1e-9, hy*1e-9, hz*1e-9))
g[:8, :, :] = fdtd.PML()
g[-8:, :, :] = fdtd.PML()
g[:, :8, :] = fdtd.PML()
g[:, -8:, :] = fdtd.PML()
left, right = (g.index_at("x", p) for p in (1.4e-6, 2.4e-6))
g[left:right, :, :] = fdtd.Object(permittivity=2.25)
g[g.index_at("x", 800e-9, "Ez"), 36, 0] = fdtd.PointSource(
    period=1550e-9/fdtd.c, polarization="z")
g.run(200, progress_bar=False)
print(g.time_step, g.coordinates("x", "Ez")[left:right])
```

`cell_widths` 可直接传三轴数组，某轴为 `None` 时用该轴标量步长。`shape` 须指定整格数。传入数据将复制为只读 NumPy 向量。`grid_spacing_x/y/z` 在变步长时表示各轴最小值，不能用它乘索引定位。`coordinates(axis)` 返回 N+1 个边界，`coordinates(axis, component)` 返回 N 个交错坐标，`index_at` 给出最近边界或分量索引。最右边界编号 N 只能用作半开切片终点。

高层 API 也可使用 `Grid(128,72,1,grid_spacing=40e-9,subregions=[Subregion("x",10e-9,1.4e-6,2.4e-6)],set_PML=False)`，两类从 `photfdtd` 导入。先构造网格，再设置等距外带内的 PML。变步长下高层器件、源和探测器的尺寸与位置传入求解网格整数索引。物理宽度应先用两个端点求差，不能按标称步长换算。设计域坐标重映射见[工作台说明](../examples/workbench/VARIABLE_MESH.md)。

## 约束和复验

- `widths_nm` 向外扩至设计网格边界，重叠或接触的区域合并并取较小步长。加密区内用等宽整数格，过渡带按相邻格比上限生成。默认比值 1.25，允许大于 1 且不超过 2。单轴上限 1,024 格，最多 64 条加密规则。若加密区距外壁过近，需留足过渡带和 PML。
- 每个厚度 t 的 PML 面沿法向要求最外 t+1 格等距。两侧可以采用不同的局部格宽。周期面要求对应轴全程等距。镜像缩域与 XY 非对角耦合不接受变步长。平面波注入要求法向相邻格等距。
- `flux_axis` 使监测器将切向 H 沿面法向线性插值至 E 参考面。连续轴向线和面监测用 `sample_lengths` 或 `sample_areas(normal)`，按原胞长度与面积积分。长度、面积不一时禁止套用统一标量。分量同索引的采样仍有横向 Yee 交错误差。
- NumPy 分块与可选 Numba、CUDA 共享两组一维度量，额外存储随三轴长度之和增长。全轴等距会沿用原标量核。见[坐标、CFL、守恒、边界和采样回归](../tests/test_variable_grid.py)。
