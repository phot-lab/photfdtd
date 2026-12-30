# 工作台器件项目

从仓库根目录默认生成 17 个经过对应功能验证的 FDTD 项目，含 9 个平面光路、4 个平面照明与 4 个三维实芯导波项目。目录名可替换为新的 `.zip` 文件名。导出会验证每份项目，遇到同名文件会停止，已有文件保留。

```console
python -m photfdtd.gui.examples dist/photfdtd-examples
python -m photfdtd.gui.examples --include-experimental dist/photfdtd-with-controls.zip
python -m photfdtd.gui.examples --capture --all-dimensions --include-experimental dist/photfdtd-dimensions.zip
python -m photfdtd.gui
```

`--include-experimental` 额外导出 W1/W0 对照和两种独立星形耦合器，共 21 项。光子晶体光纤可通过 Python 或本地 API 求解截面模式，无 FDTD 传输项目。

## 同一器件的二维与三维项目

在工作台示例目录选择维度。二维项目沿 z 不变，三维项目显式求解 z 方向场和边界。切换会载入独立项目。原项目如有修改，请先导出 JSON。维度之间不能直接沿用损耗、分束比或共振波长。

```python
from photfdtd.gui.examples import control, dimensions, example
from photfdtd.gui.project import validate

for dim in dimensions("ysplitter"):
    cfg = example("ysplitter", dimension=dim, capture=True)
    report = validate(cfg)
    print(dim, cfg["shape"], cfg["steps"], report["estimated_mib"])

guide = control("phc_w1", dimension=3)
blocked = control("phc_w0", dimension=3)
```

省略 `dimension` 仍生成原维度。选用 `--all-dimensions` 后，原 17 个示例保留文件名，新增 13 个 `*_3d.json`，合计 30 个。再加 `--include-experimental` 后，含两组 W1/W0 对照与两个独立二维星形区，共 36 项。圆柱、双层光纤、椭圆波导与锥台的二维纵剖面无法保持横向约束和模式，保留三维。打开已有 JSON 时沿用文件中的参数。

| 结构 | 三维物理模型 | 观察与适用范围 |
| --- | --- | --- |
| 直波导、S 弯、片上渐变、Y、MMI、圆弧、方向耦合器、MZI | 40 nm 网格，硅芯折射率 3.476，二氧化硅包层 1.444，输入芯宽 440 nm、高 240 nm。实介电率在 Yee 边上平均 | 在均匀输入直段求解 Ey 主偏振矢量导模，面源同时向两侧激励。圆弧沿 −y 输出，首选 Ex。MZI 可编辑单臂的 Phase section。方向耦合器和 MZI 采用芯层中面上的 y 向探测线，其余采用输出截面块 |
| 跑道环 | 同一硅条平台，中心线半径 2 μm，单侧直段 4 μm，耦合间隙 80 nm。1552 nm 高斯脉冲，双总线及两个直耦合区 | 在结果页查看 Through 与 Drop 两条探测线的 Ey 时序，再依次查看右侧 Ex、顶部 Ey、左侧 Ex 三个芯内采样点。脉冲末帧可能仅剩残场。环内回转不能单独证明稳态共振，有限窗端口信号不直接换算 Q 值 |
| W1 与 W0 | 240 nm 厚硅片，三角晶格，节距 440 nm、名义孔半径 132 nm。二氧化硅填孔贯穿硅层。馈入与输出均为硅条 | 仅改变中心孔列，在相同网格、激励、探测面和时窗下对比缺陷导引与阻挡。连续波与脉冲均能区分两者，W0 反射尚未收敛，不能据此推算稳态反射率或损耗 |
| 长方体、菲涅耳聚焦光栅 | 50 nm 网格，有限孔径高斯光束照射空气中的玻璃片，或照射二氧化硅中的折射率 2.40 浮雕。浮雕以一个完整相位周期定深，设计焦距 1.5 μm | 同一观察面上沿 y、z 取正交线，另沿 x 记录光轴。柱面浮雕设计为沿 y 会聚，沿 z 仍发生有限孔径衍射。删除器件并保持激励、边界和采样不变即可建立空白对照 |
| 薄膜、布拉格反射栅 | 保持各层材料和厚度，沿 y、z 双周期，法向入射均匀 Ey 面波，沿 x 吸收 | 使用参考场、交错 E/H 的能流和归一化反射透射率。该模型代表横向无限膜系，不含有限样片边缘衍射 |

三维硅条和有限孔径照明项目输出原始时空场。工作台中的块均值、线均值、单点幅度、幅度谱均不能直接解释为传输功率。定量导模功率需在足够大的截面上分离前、后向模式，并核对时间窗与网格。独立验证所用的完整端口、功率定义和时窗见[维度对照验证](../../benchmarks/DIMENSIONS.md)。

在 50 nm 网格的三维浮雕项目上，设计观察面位于出口后 1.5 μm，中心轴上的 |Ey|² 最大值在出口后 0.6 μm。设计面 y 向 |Ey|² 半高全宽约 0.689 μm，空白约 2.913 μm。z 向对应约 2.089 与 1.953 μm。这组结果验证一维会聚，不表示设计距离就是实测峰位。

在工作台导入单个 FDTD 项目的 JSON 即可运行。每份项目自带网格、材料、器件、直段、激励、探测器和步数。计算后端默认 NumPy，可切换为本机可用的 CUDA 后端。跑道环源波长 1552 nm，其余源波长 1550 nm，所有样例使用匹配 PML。器件坐标与尺寸以格点数保存，乘以 `spacing_nm` 得到 nm。在工作台修改网格间距会按物理尺寸重采样。直接改 JSON 的 `spacing_nm` 只会缩放项目，建议使用以下接口。

```python
from pathlib import Path
from photfdtd.gui.examples import example
from photfdtd.gui.project import save, validate

project = example("mmi", spacing_nm=20, length_nm=5100, taper_nm=1800,
                  flare_nm=960, pitch_nm=1200)
save(Path("mmi-20nm.json"), validate(project)["config"])
```

## 在当前仿真区域求导模

在工作台的模式求解页选择传播法向、截面位置和两个横向范围，核对折射率预览后选择真空波长、模式数、偏振和边界。可直接使用已有项目或仅含网格、背景和器件的场景。求解器忽略 FDTD 激励、探测器、时间步和吸收层，按所选波长重新查询库材料。手动指定的折射率保持常数。叠加时后放置的非空材料覆盖先前材料。

- `position` 是从零计数的法向格点编号，物理位置为 `(position + 0.5) × spacing_nm`。沿 x、y、z 传播时，`start` 和 `size` 分别按 yz、xz、xy 顺序填写。二维退化轴的起点与格数固定为 0 和 1。活动轴至少 5 格，窗口至多 16,384 格，介质内波长至少 4 格。此下限只用于检查分辨率，定量结果仍需细化网格和扩大窗口复验。
- `boundary="pec"` 在有限截面外边界令切向电场为零。`periodic` 将相对边界以零 Bloch 相位连接，适合检验周期复制的影响。两者都不能计算开放边界的辐射或泄漏损耗。截面含非零消光系数时拒绝求解。
- 计算沿正法向传播的实数受导模，按有效折射率递减返回最多 1–6 个请求模式。筛选要求有效折射率高于截面最外圈的最大折射率并低于截面峰值。请让窗口覆盖芯层及四周包层。偏振选项筛选主横向电场，`any` 同时保留两种偏振。未找到的模式不会补零。若相邻材料切片不一致，或法向位置位于网格端点，`uniform=false` 表示结果仅描述这一局部截面沿法向均匀延伸后的模式。
- 场按单元中心插值，横向和纵向分量分别给出实部和虚部，采用 `exp(iωt−iβs)` 约定。电场和 `Z0 H` 按峰值 `|E|=1` 统一归一化。偏振占比为主横向分量的平方和除以横向电场平方和。边缘占比为截面最外一圈的 `|E|²` 占比，不能直接换算为损耗。结果矩阵形状为 `[nv, nu]`，`axes` 依次给出列方向和行方向。二维线截面的活动方向始终排第一。

以下示例求默认硅条波导和二维直波导的模式。工作台通过 `POST /api/modes/preview` 预览，通过 `POST /api/modes` 在受内存监控的独立进程中求解，结果页可导出场图、CSV 和 NPZ。

```python
from threading import Event
from photfdtd.gui import examples, mode_runner, mode_solver, project

for config, start, size in [
    (project.DEFAULT, [6, 6], [60, 28]),
    (examples.example("waveguide"), [42, 0], [97, 1]),
]:
    params = dict(axis="x", position=16, start=start, size=size,
                  wavelength_nm=1550, count=3, polarization="any", boundary="pec")
    request = dict(config=config, params=params)
    preview = mode_solver.preview(request)
    print(preview["axes"], preview["extent_um"])
    result = mode_runner.run(request, Event())
    for mode in result["modes"]:
        print(mode["neff"], mode["polarization"], mode["residual"])
```

独立模式求解采用连续频率和传播常数，横向采用交错网格及介电率界面平均。FDTD 模式源使用离散时空色散关系，粗网格下两者可能存在差异。网格和方向验证见[模式求解基准](../../benchmarks/MODES.md)。

## 保持物理尺寸和仿真时间

```python
from photfdtd.gui.examples import example
from photfdtd.gui.remesh import remesh, report

original = example("ysplitter")
fine = remesh(original, spacing_nm=15)
print(fine["report"])
restored = remesh(fine["config"], spacing_nm=30)
custom = remesh(fine["config"], spacing_nm=15, pml_nm=360, duration_fs=200)
print(report(custom["config"]))
```

工作台调用 `POST /api/remesh`，请求体含 `config`、`spacing_nm`，可选 `pml_nm`、`duration_fs`。返回新 `config` 及 `report`。导出和导入时保留 `_physical`，其中分开记录目标尺寸和上次落网尺寸，避免多次取整累积偏差。手动编辑某一边界或参数只更新对应基准。旧项目在首次重采样时以现有网格为基准。分辨率不足导致器件间隙消失、源或探测区域越入 PML、轴退化或超出资源上限时，变更会被拒绝。

- 以低侧网格边界为模型零点，实际长度为格数乘网格间距。二维退化轴保留一格，物理跨度记 0。器件和延展采样区边界取半开区间 `[i, i+n) × Δx`，源和探测器单格轴取单元中心 `(i+0.5) × Δx`。两中心等距时取较高格。结果图与 CSV 用首格索引作零点，坐标为 `i × Δx`，保留原始 Yee 分量的空间交错，不作插值。
- 时步为 `Δt = 0.99 × Δx / (299.792458 × √D)`，间距用 nm，时间用 fs，D 是有效轴数。总时长为 `steps × Δt`，末帧电场与磁场分别在 `(steps−1) × Δt`、`(steps−0.5) × Δt`。报告列出目标和实际域长、PML 单侧厚度、总时长及量化误差。
- 重跑旧项目时普通连续波点源、线源、面源均按设定波长使用分数周期，`notes` 显示整步周期导致的波长偏差。单向模式线和矢量模式面原本就使用设定波长。软源电压按原时间轴线性插值，窗外补零，降采样前应核对信号带宽。
- Y 分支从 30 nm 改到 15 nm，网格由 370×209 细化到 740×418，保留 11,100×6,270 nm 计算域、450 nm 端口宽和单侧 360 nm PML。含端口采集的工作台默认步数从 3892 增至 7784，总时长约 272.64252 fs。未附采集的 Python 旧例保持 2415 步，重采样为 4830 步。源和探测器单格轴最大偏差 7.5 nm。直接调用 `example(..., spacing_nm=15)` 会从设计参数重新生成奇数格端口，两种操作的实际几何可能不同。

## 平面光路

默认三个坐标轴依次为 x、y、z，z 只有一层。输入端沿 +x 传播。9 个导波项目使用沿 +x 的 Ey 横向基模。这里的 T1 表示首个 TE-like 导模，对应无横向节点的基模。导波预设默认使用连续波，便于在终帧观察传播。可切换到高斯时间脉冲观察宽带响应。波导使用二维有效折射率 2.80 和背景折射率 1.444。该模型省略垂直方向的模式结构及辐射。默认网格 30 nm，端口宽 450 nm。调用预设生成器时芯宽就近取奇数格以将轴线落在采样点上，指定 20 和 15 nm 时实际宽度分别为 460 和 465 nm。细网格结果同时受几何取整影响。

| 项目文件名 | 设计与观测 |
|---|---|
| `waveguide.json` | 8.40 µm 直波导，作为直通对照 |
| `sbend.json` | 8.40 µm 的升余弦偏移段，横向偏移 1.80 µm，沿切向斜率修正横截面宽度 |
| `taper.json` | 片上平面渐变波导，3.60 µm 升余弦过渡，450 nm 平滑展宽至 870 nm。30 nm 网格、1550 nm 连续波下，输出基模归一化透射率 99.75%，输入基模反射率 0.012%。物理重网格至 15 nm 时，透射率 99.96%，反射率 0.0075% |
| `ysplitter.json` | 7.50 µm 对称分叉，前 1.80 µm 展宽至 510 nm，输出中心相距 2.40 µm。理想分叉尖端存在单格开缝，流片前需按工艺最小间隙及尖角圆化重设计 |
| `mmi.json` | 1×2 干涉区长 5.10 µm、宽 2.43 µm。两侧各 1.80 µm 过渡，宽端 960 nm，输出间距 1.20 µm，喇叭口间距 240 nm |
| `arc.json` | 90° 转弯，外半径 4.20 µm，输出沿 −y，接收横向分量 Ex |
| `directional_coupler.json` | 两臂平滑接近，150 nm 间隙、3 µm 平行耦合段。分别记录直通与交叉端口。间隙分别离散为 5、7、9 格时，两端分配约 49.73/48.98%、50.46/48.64%、50.93/48.24%。作为耦合演示，未承诺等分精度 |
| `mzi.json` | 两段方向耦合器间的下臂有 2.01 µm 可编辑 `Phase section`。有效折射率 2.80 时两口透射 0.006%/98.019%，修改为 3.17 后为 96.299%/0.064%。这项静态相位扰动只用于验证干涉功能，不代表已验证有源调制材料 |

| `ring.json` | 双总线下载型跑道环，输入在左下，右下为直通端，左上为下载端 |

### 跑道环与端口功率

弯段中心线半径 2.55 µm，上下各一段 2.40 µm 的平行耦合区，两侧间隙均为 90 nm。30 nm 网格上每个间隙分为 3 格，芯宽为 15 格。两侧等距格统一归入环内弧，避免上下边界分别向不同方向取整。

- 选择连续波可读取当前波长的稳态基模功率。程序每步记录切向 Ey 和 Hz，沿传播方向居中磁场并校正 Yee 半步，分别拟合末尾两个互不重叠的 10 周期窗口。两个窗口差异大时应延长时长。
- 默认高斯脉冲沿 +X 注入 Ey 基模。程序对 1502–1602 nm 的 201 个波长分别求解截面导模并分解四端口。相邻点间隔 0.5 nm，约合 58.43–66.42 GHz。默认时窗约 1.646 ps，1/T 在载波附近约合 4.88 nm。增加求值点数只会细化曲线。收敛检查比较全时窗和前 80% 时窗，窄峰需延长运行并追加连续波核实。
- `T` 是右下直通基模功率，`D` 是左上反向下载基模功率，`R` 是左下反射基模功率，`add` 是右上端的出射基模功率。均除以左下入射基模功率。导模功率相加可能小于一，余量包含辐射和其他模式，不能直接解释为吸收。图上单帧场强和探测器空间平均值不能替代端口功率。
- 更改网格后应重新确认共振波长。该二维有效折射率模型忽略垂直辐射和材料色散，只验证面内加载和下载功能。

下表使用工作台实际求解路径。30 nm 网格为 426×341，23,500 步，15 nm 网格从同一项目按物理尺寸重采样为 852×682，47,000 步。两者保持相同时长。

| 网格 | 激励 | 波长 | 直通 T | 下载 D | 反射 R |
|---|---|---|---:|---:|---:|
| 30 nm | 连续波 | 1552 nm | 0.0415% | 95.8110% | 0.0166% |
| 30 nm | 高斯脉冲 | 1552 nm | 0.0433% | 95.8097% | 0.0166% |
| 30 nm | 连续波 | 1534 nm | 74.0384% | 23.9210% | 0.0061% |
| 30 nm | 高斯脉冲 | 1534 nm | 74.1408% | 23.9173% | 0.0061% |
| 15 nm | 连续波 | 1552 nm | 14.9480% | 82.1611% | 0.0032% |
| 15 nm | 连续波 | 1549 nm | 0.0088% | 97.2950% | 0.0025% |
| 15 nm | 高斯脉冲，CUDA FP32 | 1552 nm | 14.9985% | 82.1610% | 0.0033% |
| 15 nm | 高斯脉冲，CUDA FP32 | 1549 nm | 0.0107% | 97.2952% | 0.0024% |

15 nm 连续波复测表明高下载区向短波侧移动。在 1549 nm 恢复高下载，最后两个窗口最大变化 0.0134 个百分点。15 nm 高斯脉冲实测的全带最大时窗差为 2.395 个百分点。两个连续波复核点与脉冲结果接近，但全带精度仍需延长时窗验证。

30 nm 高斯脉冲窗口内的下载峰位于 1516、1552、1589 nm，相邻峰距分别约 36、37 nm。中心波长处连续波两窗口的端口功率最大差 0.0415 个百分点。全谱脉冲时窗对比最大差 1.04 个百分点。固定波长处的消光对网格敏感，不能据 30 nm 的深谷宣称器件已达到同等制造精度。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from photfdtd.gui.examples import example
from photfdtd.gui.project import load, save
from photfdtd.gui.remesh import remesh
from photfdtd.gui.worker import solve

cfg = example("ring")  # 显式指定 waveform="continuous" 改测单波长
cfg["sources"][0]["wavelength_nm"] = 1552
cfg = remesh(cfg, spacing_nm=30)["config"]
with TemporaryDirectory() as folder:
    run = Path(folder)
    save(run / "config.json", cfg)
    solve(run)
    print(load(run / "result.json")["optics"])
```

在工作台打开旧工程会保留原波形。要改测宽带，在微环属性或「采集设置」选择「宽带光谱」。从旧单频结果可直接选择「设为宽带测谱并载入」，这会保留网格、时长和探测面。重新运行后在「端口光谱」查看归一化结果。

宽带测量记录全部时间步。以原项目重分网格到 15 nm 为例，4 个截面各 122 格，记录 Ey、Hz 两个分量，共 47,000 × 4 × 122 × 2 = 45,872,000 个标量。端口记录在 FP32 下约占 175 MiB，在 FP64 下约占 350 MiB，均低于 512 MiB 的端口数据上限。结果文件另含逐格探测数据和末帧场。运行前检查「采集资源」和「求解设置」。工作台启动时要求可用内存至少为估计值加 550 MiB，结果目录可用空间至少为结果文件与临时磁盘估计值之和再加 256 MiB。

### 导模的方向与偏振

在任意二维计算面内，线源沿横截面，传播轴为另一活动轴。仿真面法向记为 b。以 XY 面沿 +x 传播为例，选择 Ey 激励面内横向电场，对应 TE_z（Ez 为零，Hz 非零）。选择 Ez 则对应 TM_z（Hz 为零，Ez 非零）。这套命名参照二维计算面法向，和按实际三维芯片平面定义的准 TE、准 TM 不宜混用。沿传播轴的 Ex 不可作为独立横向主偏振。

- 新导波线源使用 `profile="mode"` 和整数 `direction=1`，同步注入匹配的切向 E、H 等效源。反向传播用 `direction=-1`。旧项目省略此字段或设置为 0 时继续双向激励。正反向离散注入补偿半格与半时间步相移，匹配频率取源的中心波长。宽带脉冲的其他频率可能仍有残余辐射。
- 模式线应穿过芯层和两侧包层，至少 3 格。单向激励还要求沿传播方向的相邻两格均在 PML 外，三个截面材料一致且无损。提高精度时应增加包层余量，检查截断误差。
- S 弯默认显示全域线性色标。以 1550 nm、30 nm 网格，工作台端口采集配置运行 4038 步，末帧 E 约为 282.80 fs。要观察脉冲，把时间波形切换为高斯，或用 `example("sbend", waveform="gaussian")` 构建。短脉冲通过后终帧只剩残余场，建议同时检查探测器时域信号。
- `profile="gaussian"` 指空间高斯分布，可直接照亮包层。`waveform="gaussian"` 指时间脉冲包络，两者独立。旧项目名称可能仍为 “Mode 0”，请以实际 `profile` 和 `direction` 判断。S 弯旧版双向 Ez 对照可用下列配置。

```python
from photfdtd.gui.examples import example

legacy = example("sbend", polarization="z", waveform="gaussian")
legacy["sources"][0]["direction"] = 0
```

## 平面照明

这四个项目的入射端均为均匀介质，没有横向折射率边界约束。玻璃块和聚焦光栅使用 Ey 空间高斯线源。减反膜与布拉格光栅使用横向均匀的 Ey 线源，沿 y 周期延拓，只有 x 两端设 PML。后两项默认时间波形为高斯脉冲，可测多波长光谱；改用连续波时只给出一个频点的功率。

| 项目文件名 | 设计与观测 |
|---|---|
| `box.json` | 空气中的 900 nm 厚玻璃块，观察入射、反射和透射 |
| `tff.json` | 空气入射，依次穿过 n=1.38、厚 280 nm 和 n=1.63、厚 240 nm 的双层减反膜，进入 n=1.50 玻璃。1550 nm 反射率约 0.131%，裸界面为 4% |
| `grating.json` | 7 对分布式布拉格反射层，每对高折射率层 n=2.15、厚 180 nm，低折射率层 n=1.45、厚 270 nm。两侧背景均为 1.45，1550 nm 反射率约 98.41%。该模型不评价面外耦合 |
| `fwg.json` | 面内菲涅耳相位光栅，起伏深度约产生一个 2π 相移。按同网格空白的轴上峰值归一化 Ey 场强平方。设计焦面距出射面 1.50 µm，实测轴上峰值位置 1.23 µm，设计焦面主瓣半高交点插值宽度 582.36 nm |

以上三项均先跑同网格空白，再跑器件。薄膜和布拉格的反射通量由入射侧电磁场减去空白复场后计算，透射通量直接取出射侧场；两者都除以空白入射功率。聚焦图显示场强平方及空白对照，不代表透射功率。详细参数及数值限制见[光谱验收](../../benchmarks/OPTICS.md)。

## 三维传播

三维预设在 yz 面激励，沿 x 轴查看传播，输出探测器初始显示 Ey。四个实芯波导项目使用以 Ey 为主偏振的矢量模式面，网格间距为 60 nm。输出全截面的净脉冲能量与单一模式的转换效率是不同指标。

| 项目文件名 | 设计与观测 |
|---|---|
| `circle.json` | 直径 3.42 µm、长 4.80 µm 的实芯圆柱，折射率 1.65，背景 1.444。仅验证所选模式传播，可存在高阶模 |
| `fiber.json` | 阶跃型芯包双层截面，外径 3.42 µm、芯径 1.71 µm。芯折射率 1.57，包层 1.444，外界 1.40 |
| `ellipsoid.json` | 椭圆截面沿 x 挤出，长轴 3.42 µm、短长轴比 0.65，折射率 1.65，背景 1.444 |
| `cone.json` | 首尾各 1.20 µm 等截面直段，中部 9.60 µm 线性锥段将半径减至原尺寸的 0.48 倍。输入与输出探测截面均在直段 |


### Yee 网格上的界面平均

Y 分支、MMI、跑道环、两种星形耦合器、平面缺陷对照及四个三维实芯器件默认启用 `yee_average=true`。无损介质中，共享同一电场边的相邻单元按相对介电常数取算术平均。二维面内分量取两格，三维取四格，外边缘采用常值延拓。二维面外电场仍使用原始单元值。该处理使镜像器件的材料与电场采样位置一致，不能取代精细网格收敛验证。省略此项或设为 `false` 时沿用旧材料采样。有损模型须关闭该选项。

圆柱、阶跃光纤、椭圆光纤及锥台的 `params.centered=1` 表示在目标网格上以截面几何中心为圆心直接栅格化。省略此参数的旧项目保留原有模板重采样。

### 三维矢量模式面

三维无损、各向同性、均匀直波导可在面源上选 `profile="mode"`。面法向由唯一长度为 1 的轴确定。电偏振指定期望的主切向分量，求解器在接近高折射率侧的八个候选本征模内选择该主偏振的最高传播常数束缚模。启用界面平均时，求解器分别读取三个方向的交错介电常数。仅在传播特征值相对差不超过 10⁻¹⁰ 的简并空间内旋转本征矢量以最大化所选横向偏振占比，并检查三分量安培方程残差。两个切向电场均按矢量本征解施加，法向电场及磁场由 Yee 方程演化。三维模式面采用双向切向电场边界，不使用二维的单向参数。连续波保留实际波长对应的实数周期，避免把每周期步数取整引入频偏。

每条横边至少 3 格，总面积不超过 16,384 格。截面须包含芯层及四侧包层，法向前后各保留至少一格非 PML 区域，前中后三截面介质一致。无导模或无法提取所选主偏振时，求解会报错。不要把普通高斯面源当作矢量模式面。

以下项目使用均匀矩形硅芯，实际宽度 520 nm、高度 280 nm。沿 x 传播，源横截面覆盖 49 × 37 格。

```python
from pathlib import Path
from photfdtd.gui.project import DEFAULT, save, validate

guide = dict(DEFAULT, name="3D vector port", shape=[61, 61, 49], spacing_nm=40,
             pml=6, schema_version=2, steps=720, background_n=1.444,
             objects=[dict(type="waveguide", name="Silicon", start=[0, 24, 21],
                           size=[61, 13, 7], n=3.4757)],
             sources=[dict(type="plane", name="Input", position=[12, 6, 6],
                           size=[1, 49, 37], polarization="y", profile="mode",
                           waveform="gaussian", amplitude=1., wavelength_nm=1550)],
             detectors=[dict(type="point", name="Output", position=[38, 30, 24],
                             component="Ey")])
save(Path("vector-guide.json"), validate(guide)["config"])
```

## 专项验证和实验模型

### 平面光子晶体线缺陷

`phc_w1.json` 与 `phc_w0.json` 使用相同的 XY 平面、输入输出直条、材料、端口和仿真时窗。18 周期三角晶格中，节距 450 nm、孔半径 135 nm，每侧 4 排，低折射率孔内为 1.444，板层有效折射率 2.80。W1 去掉中心一排孔，形成约 510 nm 的通道。W0 在相同位置填回晶格。两端均有 450 nm 宽的直条和 420 nm 端面间隔。

- 默认 30 nm 网格、6632 步，1550 nm 连续波前向基模直通归一功率比，W1 为 92.63%，W0 为 2.92%。重网格至 15 nm 后为 92.48% 和 1.28%。30 nm 网格上 W0 的输入基模反射率为 47.28%，其余能量还可散射到其他方向或模式。若要观察导引光路，请选 W1。W0 保留中心孔列，D1 信号偏弱符合阻挡对照的预期。
- 此对照验证线缺陷的导引作用，尚未达到低损耗设计门槛。有限晶格的透射无法确定无限周期结构的完整带隙。旧 `hexagonal_pc` 只有有限晶柱阵列，缺少缺陷通道，已从默认案例和实验批量导出中移除。

### 独立星形耦合器

`experimental_awg_input.json` 与 `experimental_awg_output.json` 分别为独立的 1×5 和 5×3 星形区。折射率 1.70/1.444，端口宽 750 nm，间距 2.10 µm，自由传播区长 7.20 µm。4.20 µm 长的扇出段从 1.38 µm 喇叭口平滑收窄，内端轴线指向对侧中央，外端与直条相切。全部直段和星形区接面逐格吻合。仅激励中央输入端时，各接收口前向基模功率和分别为 77.05% 与 83.23%，均未通过 90% 的验收门槛。历史类型标识中保留 `awg` 以兼容旧项目。两个独立区之间没有加入递增光程的阵列波导，不能报告 AWG 解复用、信道串扰或自由光谱范围。

### 暂不发布的传输项目

旧圆环的短时记录未验证线宽与稳态下载，旧模型不再作为示例。当前导出的 `ring.json` 使用带直耦合段的跑道环。三芯和六芯灯笼仅测试了一个超模，缺少各独立输入至全输出模组的转换和串扰验证。空芯反谐振光纤 `hc_arf` 的几何采用熔接至外套的玻璃毛细管。应用检查壁连通和空气腔数，禁止模式面或模式线直接穿过该对象。已有历史记录可以读取，重建旧模型时管壁几何将采用新的直接栅格化算法。旧圆环、灯笼与空芯光纤均未列入批量导出。

## 光子晶体光纤截面模式

单独的 `photfdtd.gui.pcf` 只处理三角孔阵列的实芯缺孔截面。FDTD 器件目录没有 PCF 类型，FDTD 导入不接受光纤截面参数。场随时间和传播坐标按 exp(iωt−iβx) 变化。网格与输出矩阵分别按 y、z 两个物理轴定义，数组按行 z、列 y 存放。Ey、Ez 为实部，Ex 为虚部，主分量峰值归一为 1。

默认设置在折射率 1.444 的圆形玻璃中布置 3 环、36 个空气孔，孔径 1.10 µm、节距 2.30 µm、玻璃外半径 8.05 µm，外部为空气。玻璃内中心缺陷区域按半径 1.75 µm 统计。求解三分量交错介电率的矢量横截面本征问题，候选通过三分量安培方程残差、芯区和边缘电场占比筛选。有限窗口采用 PEC 截断，仅给实数相位有效折射率，无法估计泄漏损耗或求解空芯反谐振模。

| 网格 | Ey 主偏振有效折射率 | 芯区纵向功率占比 |
|---|---:|---:|
| 170 nm | 1.419300 | 90.76% |
| 160 nm | 1.419236 | 90.67% |
| 140 nm | 1.419380 | 90.62% |

`core_fraction`、`edge_fraction` 分别统计指定圆内和窗口最外两格的 |E|² 占比。`polarization_fraction` 仅统计所选切向分量在横向电场平方和中的占比。`power_core_fraction` 统计芯区轴向坡印廷通量占比。

```python
from photfdtd.gui import pcf

for spacing in (170, 160, 140):
    result = pcf.solve(dict(spacing_nm=spacing))
    print(spacing, result["neff"], result["power_core_fraction"], result["residual"])
```

## 复测

```console
python benchmarks/port_power.py sbend taper ysplitter mmi
python benchmarks/port_power.py --dx 20 sbend taper ysplitter mmi
python benchmarks/port_power.py --lengths 5100 --pitch mmi
python benchmarks/port_power.py fwg
python benchmarks/port_power.py --launch default circle fiber ellipsoid cone
python benchmarks/port_power.py --arm-index 3.17 mzi
python benchmarks/port_power.py --dx 16.666666666666668 directional_coupler
python benchmarks/port_power.py phc_waveguide
python benchmarks/port_power.py --options '{"defect":false}' phc_waveguide
```

对照基准采用显式高斯时间脉冲。默认连续波的端口功率和脉冲直通归一化透射率分别报告。

线、块探测器时域曲线显示所选分量的空间算术平均。评估分光与透射应使用带时间和位置错位修正的 E、H 端口投影，详见[基准说明](../../benchmarks/README.md)。在仿真前检查可用内存，三维长器件和更细网格需要显著增加计算资源。
