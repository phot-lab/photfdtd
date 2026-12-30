# PhotFDTD / PyPhotPassive

用 PhotFDTD 可以观察光如何沿波导传播，测量分束器把多少光送入每条支路，或求出光纤的导模和有效折射率。它提供二维和三维时域仿真（FDTD）及截面模式求解（FDE），可在本地工作台或 Python 脚本中使用。

[English](README.md) · [器件示例](examples/workbench/README.md) · [工作台详解与 Python 教程](docs/guide.zh-CN.md)

[![工作台中的三维硅跑道形谐振腔及两侧耦合波导](docs/images/workbench-model.png)](docs/images/workbench-model.png)

## 安装与启动

下载本仓库，在包含 `pyproject.toml` 的目录运行以下命令。项目基准测试使用 Python 3.11。

```sh
python -m pip install ".[gui]"
python -m photfdtd.gui
```

打开[本地工作台](http://127.0.0.1:8765/)。工作台默认用 NumPy 在 CPU 上计算，安装时已包含读写 GDSII 所需的 KLayout 库。只用 Python 脚本时可安装基础包 `python -m pip install .`。使用 NVIDIA GPU 加速时，另行安装支持 CUDA 的 [PyTorch](https://pytorch.org/get-started/locally/)。

## 用 Y 分支测量分光比

1. 在「示例」中打开二维 **Y 分支**。保留 30 nm 网格和 1550 nm 中心波长。
2. 打开「采集设置」→「配置多端口 S 矩阵」，选择「高斯脉冲」。波段设为 1500–1600 nm，取 101 个频率采样点，将每个输入端口的模拟时长设为 272.64 fs（3892 步）。
3. 检查三个端口的位置。端口 1 在输入直波导上，端口 2、3 各在一条输出直波导上。每个采样窗口只覆盖一根波导及其两侧包层。点击「检查设置」，再点「运行端口扫描」。
4. 在「结果」中选择本次扫描，查看 `S21` 和 `S31` 的功率比。以端口 1 的入射基模功率为基准，参考算例在 1550.39 nm 处的两路输出各占 **49.615%**。若出现时窗警告，延长每个端口的模拟时长，再比较两次结果。[端口设置](examples/workbench/SMATRIX.md) · [参考结果](benchmarks/INTERCONNECT_VALIDATION.md)

[![二维 Y 分支在 169.14 fs 时的电场 Ey，两条支路均可见传播的波](docs/images/workbench-field.png)](docs/images/workbench-field.png)

图中颜色表示瞬时电场。上面的分光比来自端口处的模式投影。

## GDSII 版图与 INTERCONNECT

**从版图建模。** 在工作台导入 GDSII，选定顶层单元，逐一指定各图层和数据类型对应的材料，跳过标记层。二维模型填写有效折射率，三维模型填写材料折射率、底面高度和厚度。检查预览后添加光源。导出 XY 版图可交换掩模轮廓，导出指定 Z 处的材料截面可核对求解网格。[GDSII 操作与 Python 接口](examples/workbench/GDS.md) · [几何校验](benchmarks/GDS_INTEROP.md)

[![一分二多模干涉仪的 GDSII 导入预览，显示波导轮廓和图层映射](docs/images/workbench-gds.png)](docs/images/workbench-gds.png)

**将器件接入光路。** 端口扫描支持无损、均匀网格、沿 X 方向引出直波导的二维或三维模型，可设置 2–8 个端口，每个端口计算一个导模。下载扫描结果中的 `.dat`，在 Lumerical INTERCONNECT 的 **Optical N Port S-Parameter** 元件中载入，按端口名连线。也可导出 CSV 或 NPZ 供 Python 分析。[端口扫描与导出](examples/workbench/SMATRIX.md)

[![PhotFDTD 导出值与 INTERCONNECT 读回值在 Y 分支两路输出功率谱上的对照](docs/images/interconnect-readback.png)](docs/images/interconnect-readback.png)

INTERCONNECT 2026 R1 的光网络分析仪读回 Y 分支的两个传输通道，每路 101 个频点，与导出数据的复振幅最大差为 4.54 × 10⁻¹³。[读回方法与数据](benchmarks/INTERCONNECT_VALIDATION.md)

## GPU 性能实测

两套 Python 求解器在同一块 RTX 4060 Laptop GPU 上运行相同的 96 × 80 × 64 真空模型。各预热 3 步后测量 256 步，取三次运行的中位数。

| 测量项 | FP32 | FP64 |
| --- | ---: | ---: |
| `fdtd` 0.3.5（ms/步） | 8.395 | 8.859 |
| PhotFDTD（ms/步） | 0.191 | 0.479 |
| `fdtd` 从导入到末步（s） | 5.51 | 6.01 |
| PhotFDTD 从导入到末步（s） | 4.22 | 4.05 |
| 末步电场相对 `fdtd` 的 L₂ 误差 | 8.69 × 10⁻⁶ | 2.27 × 10⁻¹⁴ |

同一显卡与网格下，PhotFDTD 与 Lumerical FDTD 2026 R1 的 GPU 求解耗时如下。

| GPU 求解器 | 100 × 84 × 68，1024 步 | 132³，512 步 |
| --- | ---: | ---: |
| PhotFDTD FP32（s） | 0.683 | 0.508 |
| PhotFDTD FP64（s） | 0.518 | 1.084 |
| Lumerical FDTD（s） | 0.245 | 0.599–1.238 |

Lumerical 的 132³ 算例列出两次计时，其余取三次中位数。[性能测试方法与完整数据](benchmarks/README.md)

## Python 示例

[微环时域仿真](docs/guide.zh-CN.md#微环时域仿真) 从材料与网格设置讲到探测器频谱，[光纤截面模式](docs/guide.zh-CN.md#光纤截面模式) 演示如何求解并绘制导模。项目基于 [fdtd](https://github.com/flaport/fdtd) 和 [philsol](https://github.com/philmain28/philsol)，采用 [MIT 许可证](LICENSE)。
