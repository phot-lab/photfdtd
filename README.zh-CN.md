# PhotFDTD / PyPhotPassive 使用指南与 Python 教程

A 3D electromagnetic FDTD simulator written in Python. Packaged a wide range of user-friendly passive optical devices, with GPU accelerated calculation.

3D电磁FDTD仿真库，使用Python编写。封装了多种用户友好的无源光学器件，并支持GPU加速计算。

Based on [fdtd](https://github.com/flaport/fdtd) and [philsol](https://github.com/philmain28/philsol).

工作台支持 [GDSII 版图导入与导出](examples/workbench/GDS.md)。可选择顶层单元、映射工艺材料并设置膜层高度与厚度。导出 XY 版图时可逐项核对原掩模、设计轮廓或网格投影。检查求解器实际使用的材料分布时，选择 Z 网格截面。

工作台可对无损二维 XY 器件进行 [2–8 端口单模 S 参数扫描](examples/workbench/SMATRIX.md)。逐端口激励后查看复数矩阵、相位与时延，导出 INTERCONNECT 光学 DAT、CSV 和 NPZ。

在「仿真区域 → Yee 介质界面」可选择[共形材料离散](examples/workbench/CONFORMAL.md)。二维与三维无损全域支持对角近似，非周期 XY 模型还可用 Ex/Ey 限幅耦合。选项按项目保存，旧工程保持原有算法。见[算法与适用范围](benchmarks/CONFORMAL.md)及[独立数值验收](benchmarks/CONFORMAL_VALIDATION.md)。

局部加密支持[正交非均匀 Yee 网格](benchmarks/VARIABLE_MESH.md)。Python 可按米指定每格宽度或加密区间，工作台按纳米指定[局部网格与求解范围](examples/workbench/VARIABLE_MESH.md)。所有区域共用由最细格决定的时间步长。

## Installation 安装
**推荐** 直接使用git获取整个库或下载压缩包。  

**Recommended** Directly cloning the repository or downloading the .zip file.:

```
git clone https://github.com/phot-lab/photfdtd.git
```

Download the .zip file of this repository:  
下载.zip压缩包：

```
https://github.com/phot-lab/photfdtd/archive/refs/heads/main.zip
```

Install requirements：  
安装需求：
```
pip install -r requirements.txt
```

## Browser workbench 本地仿真工作台

从仓库根目录安装带内存监控的工作台，使用同一 Python 环境启动服务。

```shell
python -m pip install ".[gui]"
python -m photfdtd.gui
```

在浏览器中打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。服务只监听本机回环地址，不自动打开窗口。在启动终端按 Ctrl+C 停止。可通过 `python -m photfdtd.gui --port 8766 --data-dir ./fdtd-runs` 更换端口和数据目录。每个服务实例使用独立的数据目录。

### 结果目录与本地 Python 入口

GUI 和 Python API 默认使用同一结果根目录。在有本地 D 盘的 Windows 上，初始目录为 `D:/photfdtd/gui`。其余环境使用 `~/.photfdtd/gui`。在工作台设置中浏览文件夹或输入新的本机绝对路径，保存后将选择写入 `~/.photfdtd/gui-settings.json`。切换目录只改变后续输出，已有任务保留原处，可从历史记录查看。

| 输出 | 相对于结果根目录的位置 |
| --- | --- |
| GUI 时域仿真 | `<任务编号>/` |
| GUI 截面模式 | `modes/<编号>/` |
| Python 高层 Grid、探测器与关联 Solve | `python/grid_<时间>_<随机标识>/` |
| Python 独立低层网格、材料曲线及 AWG | `python/` 下各自的运行目录 |

环境变量 `PHOTFDTD_DATA_DIR` 可覆盖该进程及子进程的结果根目录。GUI 参数 `--data-dir` 优先于环境变量，仅用于本次服务。使用任一覆盖方式时，GUI 当前目录设置只读，不改写用户偏好。

Python 中，显式传入的 `Grid(folder=...)` 优先于 `foldername`。相对 `foldername` 仍以当前工作目录为基准。未指定两者时，每个高层网格各用一个新目录，用 `grid.folder` 获取。网格创建后保持该路径。关联的 `Solve` 默认沿用它，也可传 `filepath`，静态导出用 `Solve.save_mode(solve.filepath, data)`。独立低层 `photfdtd.fdtd.Grid` 默认在内存中保留探测器数据，调用 `save_simulation()` 时才分配目录。

在 Windows 仓库根目录可直接调用以下入口。它只对当前子进程优先加载该仓库源码，保留调用方的工作目录、已安装版本和系统环境。解释器优先使用 `PHOTFDTD_PYTHON` 指定的可执行文件，其次为 `%USERPROFILE%\anaconda3\python.exe`，最后为 PATH 中的 `python`。

```powershell
.\photfdtd-python.cmd -c "import photfdtd; print(photfdtd.__file__); print(photfdtd.Grid(8, 8, 1).folder)"
.\photfdtd-python.cmd -m photfdtd.gui
```

- 默认算例为三维硅条形波导，128 × 72 × 40 格，间距 40 nm，六面各 240 nm PML。1550 nm 连续波通过 Ey 主偏振的全矢量导模面源双向激励。运行 900 步后可查看场截面、探测器时序与频谱。
- 在「结果 → 场分布」中选择 XY、XZ 或 YZ 截面，沿对应的 Z、Y 或 X 轴移动滑条，也可输入格点编号。滑条支持方向键逐格移动，Home 和 End 跳至首末格。格点范围为 0 至 N−1，图中位置为编号乘以该任务的网格步长，单位为 µm。切换截面时从新轴的中间格开始。图片和 CSV 导出当前切片，NPZ 保留完整数据。
- **仿真时长**按完成的更新次数计算。运行 S 步的总时长为 S Δt，电场末帧时刻为 (S − 1) Δt，磁场末帧时刻为 (S − ½) Δt。默认算例总时长 68.636695 fs，电场末帧 68.560432 fs，磁场末帧 68.598564 fs。均匀网格下 Δt = 0.99 Δx / (c √D)，D 为有效维数，Δx 用米表示，c 为真空光速。时长以 fs 输入，程序取整到可执行的步数，报告目标时长、实际时长和末帧时刻。
- **修改网格间距**时保留物理尺寸、单侧 PML 厚度和仿真时长的目标值。每轴范围包含 PML，长度为 N Δx。器件边界和线面采样范围从网格边界量起，单点样本按 (i + ½) Δx 定位，退化轴的物理跨度为零。间距不能整除目标长度时，检查报告中的实际尺寸、最大量化误差和端口位置。导出的 JSON 用 `_physical` 保存物理基准，保留此字段可避免往返调整积累误差。旧项目第一次调整时采用原格点和步数换算的目标值。见[重分网格与时长验收](benchmarks/REMESH.md)。
- 可编辑二维或三维均匀网格和背景介质。格点从 0 开始，长度为 1 的轴只使用坐标 0，不设 PML。同一位置后添加的介质优先，空白格点保留原有材料。每个有效轴有 N 格、PML 厚度为 p 时，源和探测器的完整跨度 L 要求起点位于闭区间 [p, N−p−L]。软源与电流探测器还要用前一格，起点至少为 p+1。单向模式线源、三维导模面源法向两侧各留一格，起点范围为 [p+1, N−p−2]。设 p=0 可关闭 PML，启用时至少 2 格。普通面源的上游需留一格，关闭 PML 时仍须保留相邻采样格。界面支持中英文切换。
- 普通连续波源按设定波长激励。导入旧配置重新运行时也保留分数周期。重分网格报告列出旧版整步周期对应的波长。软源电压按原时间轴线性插值，窗外补零。缩短时长或粗化网格后应检查波形和采样率。
- 场值使用仿真单位。第 q 次采样从 q = 0 开始，E 的时刻为 q Δt，H 的时刻为 (q + ½) Δt，未进行 Yee 网格分量插值。频谱为单边幅度谱，直流取均值的绝对值，交流分量去均值后加窗。短记录不能分辨接近的频率。
- 模型可导出为 JSON，之后导入复算。任务保存在结果根目录下的 `<任务编号>/`，包括配置、结果清单、工作日志和完整 NPZ。NPZ 可用 `numpy.load(path, allow_pickle=False)` 读取，包含 `E`、`H`（x、y、z、分量）、`traces`（探测器、步数）、`dt_s` 和 JSON 字符串 `config`。导出当前图支持 PNG、SVG、PDF 和 CSV。数据保留在本机，删除旧任务前先停止服务并备份所需文件。
- 默认后端为 NumPy。Torch CPU 和 CUDA 需要另行安装匹配的 PyTorch，CUDA 还需要兼容的 NVIDIA 驱动和足够的显存。系统内存预估含求解进程开销，不能代表显存需求。每个实例只运行一个任务，运行时可取消。
- 单轴 1–1024 格，最多 3200 万格点，2–100000 步，最多 256 个器件、32 个源和 64 个探测器，时序采样数合计最多 50 万。不要将本地服务代理到公共网络。

### 内存预检与运行保护

工作台启动 FDTD 或截面模式求解前，会比较当前可用物理内存与建议值。建议值为预计求解用量再加 550 MiB。达到启动底线 890 MiB 但低于建议值时，可在提示中核对数值，选择继续或取消。继续只放宽本次估算检查。可用内存低于 890 MiB、项目参数无效、已有求解或绘图占用资源，或 FDTD 输出及临时磁盘空间不足时，确认也不能启动。预览、分析和导出的资源检查保持独立。

启动前再次检查内存。若 FDTD 已入队但内存下降，任务会等待，可随时取消。运行中低于 760 MiB 即暂停求解进程，达到 890 MiB 后恢复。该保护为 500 MiB 的最低余量预留缓冲。其他进程仍可能突发占用内存，继续运行也可能因系统分配失败而中止。

本地 API 的 `POST /api/run`、`/api/modes` 和 `/api/pcf` 首次提交仍使用原有请求体。仅当 HTTP 409 返回 `code="memory_confirmation"` 时，读取 `confirmation` 中的可用值、估算值、建议值和有效期。用户确认后，向原接口提交 `{"config": 原完整请求体, "memory_confirmation": 返回的 token}`。确认只对当前求解类型、项目、估算值和目录有效，60 秒后失效。新确认会替换旧确认。令牌只能使用一次，不写入项目或存档。若收到 `memory_confirmation_invalid`，请从原始请求重新预检。

### 一次仿真，多项分析

在「结果」选择已完成的任务，点击「新增分析」。可在同一任务内保存、复制、编辑、切换或删除多项分析，分别导出 CSV、SVG、PNG、PDF。服务将设置写到任务目录中的 `analyses.json`，原始项目、场和采样保持不变。探测器时域、幅度谱、相位谱支持选择时间段，频谱另可选择频率范围。末帧场剖面可沿任一有效轴提取。二维和三维任务都支持这些操作，旧任务能用的分量取决于原档案。

[物理量、功率与时窗复核](benchmarks/PHYSICS_FIXES.md)说明不同接口的单位、采样时刻和适用范围。

如需定量光学测量，运行前在「采集设置」选一种额外采集方式。按探测器和参考结构采集一次，运行后再选分析参数。使用无损介质、非零 PML 和单个 Ey 源。二维 XY 模型支持以下三类测量，沿 y 伸展线源。三维模型支持横向均匀层的反射率和透射率测量。

- **反射率与透射率**适用于法向入射的均匀层状样品。沿 +x 依次放置源、反射面、样品、透射面。二维使用沿 y 全宽的均匀线源，y 方向周期。三维使用覆盖整个 yz 截面的均匀面源，各层覆盖全截面，y、z 两方向均为周期边界。两种模型仅在 x 两端设置 PML。需要保留基底时，在参考结构中勾选基底。结果提供实测功率、按实际网格厚度计算的理论谱和能量闭合误差。
- **焦点与剖面**使用超高斯空间分布。系统保存样品及参考的单频复场，运行后可改变观察面、光轴及设计焦距标记。轴向图标出强度峰位，横向图线性插值主瓣两侧半高交点。零峰或缺少交点时不报告半高全宽。归一化量为 |Ey|²，不能直接当作透射功率。
- **导模端口功率**使用沿 +x 发射的单向 Ey 基模，在同一输入直段放置输入监测线。为 1–8 个独立输出指定 ±x 方向，每条线须覆盖独立波导芯层及两侧包层。检查两时间窗之间的变化，未稳定时延长仿真。

反射透射与聚焦作业各含一次样品求解和一次参考求解。新增、编辑、导出分析只读已有数据。若更换参考、需要未采集的端口或改动激励，在「设置补采」检查模型后手动运行，旧任务仍保留。详见[多分析与旧档案验收](benchmarks/POSTPROCESS.md)和[自定义测量的网格收敛](benchmarks/ANALYSIS.md)。

### 截面模式与独立历史

在「建模 → 模型结构 → 截面模式」中选择法向、切片位置、两个横向范围、波长、边界与偏振。先预览截面折射率，确认芯层和两侧包层均在窗口内，再计算束缚模。二维模型得到一条横截线，三维模型得到一个横截面，均无需时域源或探测器。沿传播方向发生变化的结构只能作局部截面分析。

模式结果保存到结果根目录下的 `modes/<编号>/`，可独立重载项目和截面参数。CSV 导出当前模式与分量，NPZ 保存全部模式的复数六分量、折射率、坐标和元数据。几何坐标按原模型单元中心输出。场以峰值 |E| 归一化，磁场使用 Z0H 尺度。详见[截面模式、网格收敛与导出说明](benchmarks/MODES.md)。

### 器件和材料

工作台提供 24 类几何。在「示例」中点击器件旁的 **2D** 或 **3D** 打开独立项目。13 类器件和 W1、W0 两个对照各有两种维度，圆柱、双层光纤、椭圆波导、锥台仅有三维，共 34 个项目。未修改的示例可在主器件属性中直接切换维度。切换会加载对应的完整预设，请先导出要保留的修改。导入已有工程时使用文件中的原网格、材料和激励。

二维片上导波示例使用有效折射率近似，适合比较平面内传播与端口功率。三维硅条显式建模有限芯高，使用双向矢量基模面源，可查看 XY、XZ、YZ 场截面和探测器信号。线、块探测器输出空间平均场值，不能直接当作模态功率。不同维度的端口效率和共振位置需各自验证。参考[示例参数与用法](examples/workbench/README.md)和[三维验证结果](benchmarks/DIMENSIONS.md)。

使用 `python -m photfdtd.gui.examples dist/photfdtd-examples.zip --capture --all-dimensions` 导出 30 个常规项目。省略 `--all-dimensions` 保留原来的 17 个项目。省略 `--capture` 保留此前的普通探测设置。加 `--include-experimental` 可另含 W1/W0 缺陷通道对照和两个独立星形区实验。星形区缺少阵列延迟线，不能用于判定完整 AWG 的分波性能。光子晶体光纤可通过 [Python 接口](examples/workbench/README.md#光子晶体光纤截面模式) 或 `POST /api/pcf` 独立求解截面模式。

片上渐变波导沿平面加宽，锥台改变三维横截面。观察光子晶体导引请选择 W1，W0 补齐了中心孔列，用作阻挡对照。二维模型使用 1550 nm 连续波与 30 nm 网格时，两个项目的输出基模透射率分别为 92.63% 与 2.92%。

**三维跑道环**采用 1552 nm 高斯脉冲。结果页优先显示首个环内点的时域信号。依次选择右侧 Ex、顶部 Ey、左侧 Ex 查看绕行，选择 Through 和 Drop 查看输出线的 Ey。脉冲离开后末帧可能只剩弱残场。归一化四端口测谱请选二维跑道环。

**二维跑道环**默认用高斯脉冲测量 **1502–1602 nm 四端口光谱**。在环属性或「采集设置」选择「单波长」可切换为连续波。打开旧工程时保留原波形。需要用旧连续波模型测谱时，在结果页选择「设为宽带测谱并载入」，核对预计内存、结果文件和临时磁盘用量后重新运行。原任务保留。请在「端口光谱」中查看归一化功率，「幅度谱」显示探测器的场振幅。

二维模型使用 30 nm 网格、1552 nm 连续波时，下载基模功率为入射功率的 95.81%，直通为 0.042%。保持几何尺寸细化到 15 nm 后，同一波长下载降至 82.16%，改用 1549 nm 时为 97.30%。共振波长对网格敏感，修改间距后需重新扫谱。

减反膜和布拉格反射器示例只在 x 两端设置 PML，沿 y 周期延拓。默认高斯脉冲测量多波长反射率和透射率。菲涅耳光栅提供含空白对照的轴向和横向场强曲线。连续波只对应一个频点，脉冲离开后的末帧无法反映峰值或透射功率。参阅[光学测量与网格敏感性](benchmarks/OPTICS.md)和[上一版功能验收](benchmarks/QUALIFICATION.md)。

参数模板在局部格点上生成，按最近邻缩放到指定包围盒内。轴向指定模板的 z 轴，平面器件沿局部 y 轴拉伸。圆形截面使用等长的横向尺寸可避免形变。单层器件和不超过 150 万格的器件使用完整掩模预览，其余预览从求解掩模中每轴最多抽取 128 格。窄缝、薄层和光栅应留足网格分辨率，并通过细化网格核验。

新项目硅芯取自材料库 `Si`，1550 nm 处 n 为 3.4757，k 为 0。原有只指定 n 的项目仍使用手动值。可为背景和各器件的主材料指定库名，或手动输入 n 和 k。次材料 `n2` 为无损常数。库内 28 组表按波长插值，禁止外推。查表和有损模型要求所有源使用相同的中心波长。项目同时保存库名和计算值，重新提交时按当前材料表刷新。固定数值复现时应保留原表或切回手动值。

损耗采用单波长的实数等效介电常数 εᵣ = n² − k² 和电导率 σ = 2ωε₀nk（S/m）。当前时间步要求 εᵣ ≥ 1，低于此值的材料组合（包括部分金属）会被拒绝。宽带色散不在该近似范围内。

所有后端统一使用匹配 PML。E、H 辅助修正分别使用有效逆介电率、逆磁导率，与各自的旋度更新一致。有损介质接触 PML 时应增加缓冲区和吸收层厚度，检查反射及结果收敛。

项目格式 `schema_version=2` 取消边界模型选择。旧项目使用旧版 PML 或未标明边界模型时，工作台会提示迁移，重新计算时反射和场分布可能改变。导入不改写原始文件和历史结果。明确使用匹配 PML 的既有检查点可以正常续算。旧版或未知算法的 PML 检查点只允许读取，请根据几何参数重新建模并从零开始计算。

在工作台「示例 → 波导与弯曲」（Examples → Waveguides & bends）中打开 SOI 条形或脊形波导，选择 20 nm 或 10 nm 网格。两者采用 500 × 220 nm 硅芯、2 µm SiO₂ 埋氧层和空气上包层，省略底部硅衬底。材料菜单提供无损定值 Si、SiO₂、空气，折射率分别为 3.476、1.444、1。导模面源在 1550 nm 双向激励，D1 记录输出侧横向电场的空间均值。端口功率与截面验证见 [SOI 复验](benchmarks/SOI.md)。

脊形波导的 90 nm 残余硅层在 20 nm 网格中由 80 nm 硅及 20 nm 半填充界面表示。直接细化会保留该等效层。复验精确截面时，独立加载 10 nm 示例，使用 9 层纯硅。可执行 `python -m photfdtd.gui.examples dist/gui-soi/photfdtd-examples.zip --include-soi --all-dimensions --capture` 导出含 34 份工程的项目包，目标文件应尚不存在。

二维模型的横截面线源可选 `profile="mode"`。电场可沿横截线或垂直于二维仿真平面。以在 XY 面内沿 x 传播的 S 弯为例，Ey 激励产生 Ex、Ey、Hz，Ez 激励产生 Ez、Hx、Hy。其他三个分量保持为零是该理想二维模型的物理结果。线段应覆盖两侧包层，源面置于无损均匀直段。二维导模线源的 `direction=1` 和 `-1` 通过交错的 E、H 源面分别向正、负方向发射。旧配置缺少该字段或设置为 0 时保留双向电场激励。S 弯示例默认沿 +x 连续激励 Ey 基模。端口功率、直通参考、分臂平衡及测试限制见[示例测量报告](benchmarks/PORTS.md)。

三维导模面源要求两个横向尺寸各至少 3 格、总面积不超过 16384 格，主偏振沿截面内的一个坐标轴。截面必须覆盖芯层及四周包层，法向前后各留一格非 PML 均匀直段。程序求解无损介质截面的全矢量导模并施加两个切向电场，形成双向激励。不存在指定主偏振的束缚模时会明确报错。热图提供线性和 asinh 两种全幅刻度。asinh 的过渡值为最大绝对值的 0.1%，不会改变原始场、CSV 或 NPZ。

### 光源和探测器

点源指定单个电场分量，线源叠加电场，普通面源沿正法向配对注入切向 E 和 H，补偿半格、半步相位与局部导纳。线源沿一个坐标轴，面源沿两个坐标轴，均可选择均匀或高斯空间分布。时间波形可选连续波与高斯脉冲。高斯包络宽度取两个载波周期与总时长五分之一的较小值，中心在两个包络宽度处。任意波形软源沿 z 向注入电压序列乘以振幅倍率，逐步采样，序列结束后补零，采用零内阻模型。

点、线、块和电流探测器都记录六个场分量。时域、频谱及当前图导出可在求解后选择 Ex、Ey、Ez、Hx、Hy、Hz、|E| 或 |H|。线与块对所选量做空间算术平均，模长先逐格计算再平均，使用相同格点索引的 Yee 分量，无空间插值。电流探测器额外记录 I，由磁场环量计算 z 向电流，沿 z 对相邻两个平面取平均，时间与 H 对齐，使用仿真单位，未经安培标定。初始显示分量可用 `component` 指定。旧项目重新求解可得到全部分量，旧存档只能查看当时实际采集的分量。

NPZ 中 `probe_traces` 的维度为（探测器、分量、步），分量顺序见 `probe_components`。电流单独保存为 `probe_current_i`，i 从 0 开始。`traces` 保留初始显示分量。线与块还保留六分量逐格值，维度为（x、y、z、步），具体数组名见结果清单 `detectors[i].raw_keys`。初始显示分量对应 `probe_i`，其余分量如 `probe_i_Hz`。线与块采样的格点数乘步数合计最多 1600 万，提交前另按六分量估算内存与磁盘需求。

## Dependencies 依赖项
matplotlib  
numpy  
scipy  
tqdm  
pathlib  
tabulate  
pandas  
pytorch  
h5py  
ffmpeg (optional, for video generation；可选，视频生成)  
cuda (optional, for GPU acceleration；可选，GPU加速)  


To install torch with CUDA support, please refer to [PyTorch official website](https://pytorch.org/get-started/locally/).  
要安装支持CUDA的torch，请参考[PyTorch官网](https://pytorch.org/get-started/locally/)。

## Contributing
All improvements or additions are welcome. Please make a pull-request 😊.   
所有的改进或添加都欢迎。请提交pull-request 😊。

## Components/Examples 结构/示例 

1. Waveguide - 直波导
2. Arc - 圆弧
3. Sbend - S型波导
4. Ysplitter - Y分支波导
5. Cone (fiber) - 圆锥光纤
6. Ellipsoid fiber - 椭圆形光纤
7. (Single mode) fiber - 单模光纤
8. Fan-shaped waveguide grating (fwg) - 扇形波导光栅
9. Directional coupler - 方向耦合器
10. MMI (Multimode-interferometer) - 多模耦合干涉器
11. Ring (resonator) - 环形谐振腔
12. Photonic Crystal (PC) - 光子晶体
13. Thin film filter (TFF) - 薄膜滤波器
14. Mach–Zehnder interferometer (MZI) - 马赫曾德干涉仪
15. Photonic Lanterns - 光子晶体
16. Arrayed waveguide grating (AWG) - 阵列波导光栅
17. Lantern - 光子灯笼

## FDTD example 1: a microring resonator 微环谐振腔
Here is an example of ring_ex.py in folder "./examples".
This example shows a 3D simulation of a microring resonator.  
这是一个在文件夹"./examples"中的[ring_ex.py](examples/ring_ex.py)示例。
### Set backend
Import required classes
```
from photfdtd import Grid, Index, Ring, Waveguide, fdtd
```
Photfdtd has 3 backends: numpy, torch and torch.cuda. The last one requires a GPU with CUDA support that can greatly accelerate the simulation.
It is always recommended to use the torch.cuda backend to simulate a ring resonator.
Photfdtd有3个后端：numpy、torch和torch.cuda。其中torch.cuda需要支持CUDA的GPU，可以大大加速仿真。
```
fdtd.set_backend("torch.cuda")
# fdtd.set_backend("numpy")
# fdtd.set_backend("torch")

# One can also specify the data type of torch backend:
# float32 requires less memory and is faster, while float64 is more accurate.
# fdtd.set_backend("torch.float32")
# fdtd.set_backend("torch.float64")
# fdtd.set_backend("torch.cuda.float32")
# fdtd.set_backend("torch.cuda.float64")
```

### Comparation between different backeends
Comparation between different backeends for a grid with a scale of [200, 200, 200]. Tested on a NVIDIA RTX 4060 GPU.

|         | numpy | torch | torch.cuda |
|-----------------|-------|-------|------------|
| Simulation time | 2h10m | 1h27m | __5m24s__  |


### Simulation set up  

Set material and background index. We set the material of the ring to be silicon, the substrate to be SiO2, and the background index to be air.  
设置材料与背景折射率，设置环形谐振腔的材料为硅，基底为二氧化硅，背景折射率为空气。
```
index_Si = Index(material="Si")
index_Re_Si, index_Im_Si = index_Si.get_refractive_index(wavelength=1.55e-6)
index_SiO2 = Index(material="SiO2")
index_Re_SiO2, index_Im_SiO2 = index_SiO2.get_refractive_index(wavelength=1.55e-6)
```
Create a 3D simulation region of 15um x 2.5um x 20um, with a grid spacing of 40nm, a background index of 1. 
Basically, grid is the most important class in photfdtd, it is used to define the simulation region, 
add objects (including waveguides, sources and detectors) and visualize results.  
By setting the `foldername` parameter, the simulation results will be saved in a folder with the same name in the path.  
创建 11um x 2.5um x 10um 的三维模拟区域，网格间距为 40nm，背景折射率为 1。
grid是 photfdtd 中最重要的类，它用于定义模拟区域、
添加对象（包括波导、光源和探测器）以及可视化结果。 
通过设置`foldername`参数，仿真结果将保存在路径中同名的文件夹中。
```
grid = Grid(grid_xlength=11e-6, grid_ylength=2.5e-6, grid_zlength=10e-6, grid_spacing=40e-9, permittivity=1 ** 2,
                foldername="test_ring")
```
Pml will be automatically set to wavelength/2 in all directions when set source. One can also set PML manually:  
当设置光源时，PML会自动设置为所有方向上的波长的一半。也可以手动设置PML:
```
# PML will be automatically set to wavelength/2 in all directions when set source.
# It can also be set manually:
# grid.set_PML(pml_width_y=0.6e-6, pml_width_x=0.8e-6, pml_width_z=0.8e-6)
```
Set a ring and a substrate. This is an all-pass ring with an outer radius of 3.3µm, a thickness of 0.2µm, 
a straight waveguide width of 400nm, a ring width of 400nm, and a gap of 100nm. The refractive index is set to the real part of Si at 1550nm.   
Parameters x, y, z are default to simply put the ring in the center of the grid.  
Plz refer to [Ring](photfdtd/ring.py) for more details about the Ring class.  
设置一个环形谐振腔和基底并添加到grid中。
这是一个全通环，外半径为3.3µm，厚度为0.2µm，直波导宽度为400nm，环宽为400nm，间隙为100nm。折射率设置为1550nm时Si的实部。
参数x、y、z默认为将环形谐振腔放置在网格中心。
查看[Ring](photfdtd/ring.py)了解更多关于Ring类的细节。
```
ring = Ring(outer_radius=3.3e-6, ylength=0.20e-6, width_s=400e-9, width_r=400e-9, length=0e-6, length_s=10e-6,
                gap=100e-9, name="ring", refractive_index=index_Re_Si, grid=grid)
substrate = Waveguide(xlength=11e-6, ylength=1.15e-6, zlength=10e-6, y=1.15e-6 / 2, refractive_index=index_Re_SiO2,
                      grid=grid)
grid.add_object(ring)
grid.add_object(substrate)
```
Set a line source with center wavelength at 1550nm, the profile and pulse type of it are both gaussian.
Refer to [grid.set_source()](photfdtd/grid.py) for more details about the source class.
设置一个中心波长为1550nm的高斯脉冲光源。查看[grid.set_source()](photfdtd/grid.py)了解更多关于光源类的细节。

```
grid.set_source(source_type="linesource", wavelength=1550e-9, pulse_type="gaussian",waveform="gaussian",
                    x_start=1.7e-6,x_end=2.1e-6, z=1.0e-6,
                    xlength=0.4e-6,ylength=0, zlength=0, polarization="x")
```
Set a line detector at each of the four ports. Refer to [grid.set_detector()](photfdtd/grid.py) for more details about the detector class.  
在每一个端口上设置一个线监视器。查看[grid.set_detector()](photfdtd/grid.py)了解更多关于监视器类的细节。
```
    grid.set_detector(detector_type='linedetector',
                      x_start=1.7e-6, x_end=2.1e-6, z=1.0e-6,
                      ylength=1, zlength=1,
                      name='detector1')
    grid.set_detector(detector_type='linedetector',
                      x_start=1.7e-6, x_end=2.1e-6, z=9e-6,
                      ylength=1, zlength=1,
                      name='detector2')
    grid.set_detector(detector_type='linedetector',
                      x_start=8.9e-6, x_end=9.3e-6, z=1e-6,
                      ylength=1, zlength=1,
                      name='detector3')
    grid.set_detector(detector_type='linedetector',
                      x_start=8.9e-6, x_end=9.3e-6, z=9e-6,
                      ylength=1, zlength=1,
                      name='detector4')
```
Now we can plot the geometry and the index map.  
现在可以绘制结构与折射率分布
```
grid.save_fig()
grid.plot_n()

# plot the refractive index map of the center xy plane.
# 绘制中心xy平面的折射率分布
grid.plot_n(axis="z", axis_index=int(grid._grid.Nz / 2))
```
![Refractive index map](./docs/figures/ring_index_y=0.png)
![Structure Profile](./docs/figures/ring_file_y=0_total_time=0.png)
### Running and result
Run the FDTD simulation. Set animate=True to generate a video. 
Set time to 4000e-15 to run the simulation for 4000 fs in this simulation).
When save=True, the simulation results will be saved in .h5 files in the folder defined before.  
运行仿真。设置animate=True以生成视频。
设置time为4000e-15以在本次仿真中运行4000 fs。
当save=True时，仿真结果将保存在之前定义的文件夹中的.h5文件中。
```
grid.run(animate=True, time=20000, save=True, interval=20)
```
Save result of simulation. The result will be saved in .h5 files in the folder defined before. 
It can be read by using grid.read_simulation method, refer to [read_FDTD_simulation.py](examples/read_FDTD_simulation.py) for further details.   
保存仿真结果。结果将保存在之前定义的文件夹中的.h5文件中。
其可以通过使用grid.read_simulation方法来读取，更多细节请参考[read_FDTD_simulation.py](examples/read_FDTD_simulation.py)。
```
# grid = grid.read_simulation(folder=grid.folder)
```
visualize the result by simply running grid.visualize() method. Results will be saved in the folder defined before.
Plz refer to [visualization_ex.py](examples/visualization_ex.py) for more details about all visualization functions.  
可视化结果，只需运行grid.visualize()方法即可。结果将保存在之前定义的文件夹中。
请参考[visualization_ex.py](examples/visualization_ex.py)了解更多关于所有可视化函数的细节。
```
grid.visualize() 
```
![Field distribution](./docs/figures/ring_Ex_y=0.png)
![Spectrum of detectors](./docs/figures/Spectrum_of_detectors.png)


visualize result of each detector, and get the spectrums.  
可视化每一个监视器的结果，并获取其频谱。

```
freqs, spectrum1 = grid.visualize_single_detector(name_det="detector1")
freqs, spectrum2 = grid.visualize_single_detector(name_det="detector2")
freqs, spectrum3 = grid.visualize_single_detector(name_det="detector3")
freqs, spectrum4 = grid.visualize_single_detector(name_det="detector4")
```
Here are results of the detectors while simulation time = 10000 fs.  
以下是仿真时间为10000 fs时监视器的结果。
![detector1 profile](./docs/figures/detector1_profile.png)
![detector2 profile](./docs/figures/detector2_profile.png)
![detector3 profile](./docs/figures/detector3_profile.png)
![detector4 profile](./docs/figures/detector4_profile.png)

Draw the transmission spectrums. The rersults will still be saved in the folder defined before.  
绘制传输谱线，结果仍然会保存在之前定义的文件夹中。
```
import matplotlib.pyplot as plt

plt.plot(freqs, abs(spectrum2 / spectrum1) ** 2)
plt.ylabel("Ex")
plt.xlabel("frequency (THz)")
plt.title("Transmission calculated by Ex^2")
plt.legend()
file_name = "Transmission_detector_2"
plt.savefig(f"{grid.folder}/{file_name}.png")
plt.close()

plt.plot(freqs, abs(spectrum3 / spectrum1) ** 2)
plt.ylabel("Ex")
plt.xlabel("frequency (THz)")
plt.title("Transmission calculated by Ex^2")
plt.legend()
file_name = "Transmission_detector_3"
plt.savefig(f"{grid.folder}/{file_name}.png")
plt.close()

plt.plot(freqs, abs(spectrum4 / spectrum1) ** 2)
plt.ylabel("Ex")
plt.xlabel("frequency (THz)")
plt.title("Transmission calculated by Ex^2")
plt.legend()
file_name = "Transmission_detector_4"
plt.savefig(f"{grid.folder}/{file_name}.png")
plt.close()
```
Great! Now you have completed the simulation of a ring!  
However, the input spectrum you got have been influenced by scatterings, so the transmission spectrum is not accurate.  
To obtain accurate transmission spectrum or S-parameter spectum, run [ring_ex_input.py](examples/ring_ex_input.py), place the resulting detector_input.h5 file into the results folder of this script,
and then run [S parameters.py](examples/S%20parameters.py).  
恭喜！现在你已经完成了一个环形谐振腔的仿真！然而，你得到的输入谱线受到了散射的影响，因此传输谱线并不准确。
要获得准确的透射谱或S参数谱线，运行[ring_ex_input.py](examples/ring_ex_input.py)，将得到的detector_input的.h5文件放入本脚本的结果文件夹，
然后运行[S parameters.py](examples/S%20parameters.py)。

### Results 运行结果
Here are what we got at last.  
最后我们得到了以下谱线。
![Transmission through](./docs/figures/Transmission_detector_2.png)
![Transmission drop](./docs/figures/Transmission_detector_3.png)

## Mirror symmetry in FDTD 对称与反对称缩域

### 工作台项目

在「仿真区域 → 镜像对称 · FDTD」选择一个或多个镜像轴。项目的 `shape`、器件、源和探测器始终使用**完整区域**。符号指切向 E、法向 H 的奇偶性，法向 E、切向 H 取相反符号。`+1` 对应镜面 PMC，`−1` 对应镜面 PEC。例如以 Ey 为主分量的对称直波导，沿 Y 选择 −，沿 Z 选择 +。

- 三维硅条默认项目可在开启 Yee 界面平均后设置 `"symmetry":{"y":-1,"z":1}`。二维 Y 分支在「采集设置」切换为普通场和探测器记录后可设置 `"symmetry":{"y":-1}`。没有该字段或值为 `{}` 的项目沿用原始全域求解。
- 材料必须无损，按优先级覆盖后的实际折射率网格必须镜像对称。非均匀介质需启用 Yee 界面平均，非均匀二维模型仅支持面内电偏振。支持主电场偶对称的居中点源、线源和矢量导模面源，导模传播轴不能折叠。矢量面源在完整截面求解，只在成对的内部切向电场节点施加约束。电流探测、软源、周期面及专用光学采集暂不支持镜像。
- 镜像轴有 N 个物理单元，区域跨度仍为 NΔ，镜面在 NΔ/2。切向 E、法向 H 的交错镜像索引为 N−i，法向 E、切向 H 为 N−1−i。两端的 PEC 节点共需 N+1 个整数位置，低侧分配 ceil(N/2)+1 个位置，含保护层。每个镜像轴至少 4 格，两侧 PML 间至少 2 格。低侧 PML 经镜像还原到另一侧。普通全域项目采用不同的外端闭合，尤其在 PML 为零时，核对应使用相同双端 PEC 的全域参考。
- 点、线、块探测器可以跨越镜面或位于高坐标侧。NPZ、场图、剖面和 CSV 保留原始全域形状和索引。末帧按片还原，磁、电分量分别应用交错符号。缩域节省求解场内存，完整结果文件仍需全域磁盘空间。重划网格后会重新核验源位置和材料对称性。

独立核验可运行 `python benchmarks/gui_symmetry.py 2d_Ey 2d_Ez 3d_half 3d_quarter 3d_mode ysplitter --archive`。该脚本比较相同外端条件下的全域场、探测记录、净通量和归档。

### Python Grid 接口

Pass the **full** dimensions to `Grid`. Each key in `symmetry` retains the low
half of that axis. The sign is the parity of tangential E and normal H.
Normal E and tangential H have the opposite parity. Use one axis for a
half-domain or two for a quarter-domain.

输入完整网格尺寸。下例关于 x 中心面对称、关于 y 中心面反对称，保留低坐标侧四分之一区域。
仅保留 `{"x": 1}` 即为半域。符号 +1 表示切向 E 和法向 H 同相，法向 E 和切向 H 反相。−1 则相反。

```python
from photfdtd import Grid

grid = Grid(101, 80, 1, grid_spacing=25e-9, folder="mirror_run",
            set_PML=False, symmetry={"x": 1, "y": -1})
assert grid.full_shape == (101, 80, 1)
assert grid.stored_shape == (51, 41, 1)
grid.set_PML(pml_width=6)
grid.set_source(source_type="pointsource", wavelength=1550e-9,
                pulse_type="cw", polarization="z", x=35, y=28, z=0)
grid.set_detector(name="probe", x_start=10, x_end=91, y=52, z=0)
grid.run(time=100, save=False)
electric, magnetic = grid.read_detector(name_det="probe")
point = grid.sample_field(65, 51, 0, field="E")
```

- 每个对称轴至少 4 格，存储区间为 `0..N//2`，包含 Yee 交错分量所需的镜像层。切向 E、法向 H 的镜像索引为 `N-1-i`，法向 E、切向 H 为 `N-2-i`。后者最末格在物理域外，取零。
- 在保留侧定义材料和源。只放置一个独立源，镜像由分量奇偶性确定。上例的 Ez 源在全域等效为正号 (35,28)、(65,28) 和负号 (35,51)、(65,51)。中心面上奇分量必须为零。材料需按各分量的 Yee 位置镜像，跨面结构只建立保留部分。
- 线、块探测器及 `sample_field` 使用全域坐标。探测器文件保存 SI 单位，`sample_field` 和 `full_field("E")` 返回仿真单位。仅在需要完整场快照时调用 `full_field`，它会分配全域数组。
- 对称轴外端采用 PEC 截断，可在其内侧叠加匹配 PML。全域对照需改用 `pec_axes=("x", "y")`、相同 PML 和全部镜像源。每个轴的网格间距需恒定。此接口用于 FDTD，模式求解及几何绘制使用实际存储区。Python `Grid` 的输入数量按整数节点计，工作台按物理单元计，两种索引约定相差一个端点。

## Other examples 各种光器件使用示例
In the [examples](examples) directory, you can see examples of various optical devices, e.g. [basic_ex.py](examples/basic_ex.py) represents an example of a straight waveguide.

## Mode solver example
Here is an example of solving modes of a single mode fiber from "[fiber_ex.py](examples/mode_solver/fiber_ex.py)" to analyze a single mode fiber using photfdtd. This example demonstrates the setup and usage of photfdtd mode solver.

Parameters of the single mode fiber are as follows:
```
# Single mode fiber 单模光纤模式分析
# clad refractive index：1.4437 包层折射率
# core refractive index：1.4555 纤芯折射率
# core radius：4um
# Pml thickness：0.8um
# wavelength：1.55um 
```
Import required classes:
```
from photfdtd import Fiber, Grid, Solve
```
Set background index:
```
background_index = 1.4437
```
Create simulation region (grid) 

新建一个 grid 对象
```
grid = Grid(grid_xlength=15e-6, grid_ylength=15e-6, grid_zlength=1, grid_spacing=200e-9,
                permittivity=background_index ** 2, foldername="test_fiber")
```
Set fiber parameters and add it to the grid
```
fiber = Fiber(length=1, radius=[4e-6], refractive_index=[1.4555],
                  name='fiber', axis='z', grid=grid)
grid.set_PML(pml_width=3e-6)
grid.add_object(fiber)
```
Create a Solve variant, which is essential for solving mode 

创建solve类变量
```
solve = Solve(grid=grid,
              axis="z",
              filepath=grid.folder,
              index=0
              )
```
Refractive index plot and geometry plot 

绘制折射率分布
```
solve.plot()
# We can plot the geometry now
```
绘制x=0截面结构图
```
grid.save_fig(axis="z", axis_number=0)
```
Caculate 2 modes around 1.4504 at 1.55um, the boundaries are PML

计算这个截面处，波长1.55um，折射率1.4504附近的2个模式，边界条件选择在四个方向上都是pml
```
data = solve.calculate_mode(lam=1550e-9, neff=1.4555, neigs=20,
                            x_boundary_low="pml", y_boundary_low="pml",
                            x_boundary_high="pml",
                            y_boundary_high="pml",
                            background_index=background_index)
```
Save results
```
Solve.save_mode(solve.filepath, data)
```
Draw results
```
Solve.draw_mode(filepath=solve.filepath, data=data, content="amplitude")
# Solve.draw_mode(filepath=solve.filepath, data=data, content="real_part")
# Solve.draw_mode(filepath=solve.filepath, data=data, content="imaginary_part")
# Solve.draw_mode(filepath=solve.filepath, data=data, content="phase")
```
![Calculated Mode 0](./docs/figures/mode1_amplitude_Ex.png)
## Developer documents 开发者文档

[开发者文档](docs/developer-guide.md) 提供了对于开发者的指导。
