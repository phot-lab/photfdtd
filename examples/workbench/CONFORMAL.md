# 工作台共形界面

在「仿真区域 → Yee 介质界面」选择算法，检查项目估算的内存与最大网格间距，再运行。配置保存在工程 JSON 中，常规 FDTD 和 S 参数任务在结果页显示算法。修改算法不会改变网格间距、总步数、源位置和时间步长，需要重新求解才会改变结果。

| 选项 | 作用 | 可用范围 |
|---|---|---|
| 关闭 | 按格点栅格分配介质 | 保留原有阶梯边界 |
| 介电常数平均 | 对各电场分量相邻的介质格做算术平均 | 无损模型，含原有镜像缩域 |
| 共形 · 对角近似 | 分量独立计算材料体积分数，投影法向与切向两种均值 | 无损二维或三维，计算全域 |
| 共形 · XY 耦合 | 另在斜界面加入对称限幅交叉项，耦合 Ex 与 Ey | 仅无损非周期 XY 全域，最多 65,536 个倾斜界面格 |

只激励 Ez 时，二维解与对角近似相同。外边界和吸收区保留对角处理，耦合仅作用于内部。常规任务结果中的「斜界面格数」为限幅前候选数。「非零耦合对」为最终非零的边配对数。「限幅对数」包含压到零的配对。若轮廓完全对齐坐标轴，耦合对数可为零。

## 建模检查

- 支持矩形层、GDS 原始多边形、居中的圆形或椭圆截面、双层光纤、采用物理端口尺寸的平面带状器件。曲面需共享挤出轴和兼容的扫描方向。不符合条件的器件在校验时拒绝，不自动改用栅格。重叠区域遵循项目原有材料覆盖顺序。
- 网格预览用于检查格点跨度，不表示每个电场分量经过积分后的系数。GDS 使用保留的轮廓与高度，原生器件使用已声明参数。细化已有 SOI 20 nm 等效层不会反推被均质化的结构。需要 90 nm 实际薄层时，独立加载 10 nm 肋波导模板。
- 二维导模线源、端口采集、微环和 S 参数需要平直均匀引线。斜界面穿过耦合模型的导模截面时，将源或端口移到直段。三维导模面源使用三个对角系数。独立模式求解只支持 PEC 截面，预览的 √ε 对应传播轴电场分量。沿横向周期的 R/T 工作流不可选择 XY 耦合。
- 保持物理尺寸、波长、源和观察时窗不变，对每项关注量重复细化。斜面和弯曲轮廓的误差不会保证随每次细化单调下降。避免用单次网格的弱信号峰值估算器件损耗。

## Python 与服务接口

在同一二维 Y 分支项目上选择耦合，验证后构建计算网格。

```python
from photfdtd.gui import examples, project, worker

config = examples.example("ysplitter", dimension=2)
config.update(conformal=True, conformal_tensor=True)
info = project.validate(config)
print(info["estimated_mib"], info["conformal_mib"])
grid = worker.setup(info["config"])
grid.run(100, progress_bar=False)
```

服务端 `GET /api/config` 的 `conformal` 标志表示可用。`POST /api/validate` 和 `POST /api/run` 仍直接接收项目 JSON。`conformal=true` 优先于旧 `yee_average` 标志，不重复平均。只启用对角近似时省略 `conformal_tensor`。关闭两项共形计算时应同时删除两个字段，并按需设置 `yee_average`。估算内存 `estimated_mib` 已包含分块积分与耦合的 `conformal_mib` 预算。普通任务的 `GET /api/jobs/{id}/result` 在开启 XY 耦合后附带 `tensor_info`。

CUDA 使用 16 位编号复用精确的三分量系数。超过 65,536 种系数时转为稠密表示，不合并近似材料。XY 耦合另用稀疏更新核，复核时可设 `PHOTFDTD_CUDA_COUPLING=0` 改用同一组系数的 PyTorch 运算。详见[算法推导](../../benchmarks/CONFORMAL.md)和[复验条件](../../benchmarks/CONFORMAL_VALIDATION.md)。
