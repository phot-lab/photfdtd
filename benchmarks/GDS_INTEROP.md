# GDSII 互操作验证

工作台通过 KLayout 的 Python 数据库接口读取和写入 GDSII，不启动版图编辑器。Python 用户可以安装 `photfdtd[gds]`，工作台用户可以安装 `photfdtd[gui]`。验证使用 KLayout 0.30.5、NumPy 1.26.4，以及仅用于独立生成和复读的 gdstk 0.9.61。gdstk 不属于运行依赖。

## 工艺选择

工程坐标的长度单位为 nm，GDS 有独立的数据库单位 DBU。层号和数据类型必须合并判断。三个可编辑预设使用 1550 nm 附近的示意实折射率，硅取 3.476，氮化硅取 2.0，垂直位置相对材料底面 z = 0。应按实际工艺修订折射率、包层、层高和刻蚀方向。

| 层号 / 数据类型 | SiEPIC EBeam SOI | SiEPIC openEBL SiN | gdsfactory gpdk |
|---|---|---|---|
| 1/0 | Si 220 nm | 需明确选择 | WG 220 nm |
| 2/0 | 90 nm 残余硅层 | 需明确选择 | SLAB150，150 nm 残余硅层 |
| 3/0 | 需明确选择 | 需明确选择 | SLAB90，90 nm 残余硅层 |
| 4/0 | 需明确选择 | SiN 400 nm | DEEPTRENCH，需单独建模 |
| 2/6，3/6 | 需明确选择 | 需明确选择 | 浅刻蚀、深刻蚀，需计算对应实体 |

EBeam 层表取自本机 `siepic_ebeam_pdk` 0.4.53 的 EBeam.lyp、FDTD.xml、WAVEGUIDES.xml，参照 [SiEPIC EBeam 层定义](https://github.com/SiEPIC/SiEPIC_EBeam_PDK/blob/master/klayout/EBeam/EBeam.lyp)及[独立 400 nm SiN 工艺](https://github.com/SiEPIC/openEBL-2024-10-SiN)。EBeam 的 1/99 是引导路径，1/10、1/11 与 68/0 用于端口和器件识别，10/0 及 99/0 用于文字和版图边界。这些层在 EBeam 预设中跳过。gdsfactory 分别定义了 [gpdk 层号](https://github.com/gdsfactory/gdsfactory/blob/main/gdsfactory/gpdk/layer_map.py)和[叠层及布尔关系](https://github.com/gdsfactory/gdsfactory/blob/main/gdsfactory/gpdk/layer_stack.py)。选择上述预设时仅直接填入正实体和已识别的虚拟层，刻蚀、金属、掺杂及未知层仍需显式处理。一个简单的负掩模只在选取的框内取补集，不能替代任意多步光刻工艺。

## 独立对照

在仓库根目录运行，第二条命令中的目录须包含 EBeam 和 EBeam_SiN 两个子目录。原始 PDK 文件不随项目分发。

```shell
python benchmarks/gds_interop.py
python benchmarks/gds_interop.py --ebeam /path/to/siepic_ebeam_pdk/gds
```

- 用 gdstk 构造 2 nm DBU、2 µm 用户单位的多级引用、旋转、镜像、1.5 倍缩放、2×2 阵列、路径、多边形孔洞、文字、多个顶层单元及非零 datatype。经 PhotFDTD 载入选定单元并以 1 nm DBU 导出，再由 gdstk 展开各层。对照 1/0、3/0、7/11、12/42 的平面图形，几何异或面积均为 0 µm²。
- 对 SiEPIC EBeam 自带的 ebeam_y_adiabatic_500pin、taper_si_simm_1550、taper_SiN_750_800 重复上述比较。识别层明确跳过，1/0 或 4/0 实体层的异或面积均为 0 µm²。比较的是填充平面区域，未要求保留原始单元树、标签、路径参数或文件字节。
- 另用 40 nm 网格将一个 2.4 × 0.4 µm 的条形掩模载入二维 FDTD。检查全网格的逆介电常数，600 个芯区格点与手建矩形一致。使用相同高斯脉冲和探针运行 450 步，末帧 E、H 和完整探针历史最大绝对差均为 0。探针有非零响应。此校验确认掩模传入求解器，不用单点场估算传输效率。
- 将同一条形掩模设为负图形，在 2.4 × 1.2 µm 矩形内取补集，得到 4800 个材料网格。版图导出与原始条形比对，截面导出与材料补集比对，两者几何异或面积均为 0 µm²。
- 将三维脊形波导裁切到 x = ±400 nm、y = ±650 nm，步长 10 nm，四周及上下留白 40 nm。生成网格 88 × 138 × 30，原点为 (−440, −690, −40) nm。为辨别重叠区域的覆盖顺序，独立测试将 90 nm 底层折射率设置为 2.3，将 220 nm 芯层设置为 3.476，背景为 1.444。逐格检查求解器使用的 1,092,960 个逆介电率分量，均与解析矩形一致。索引 8 处的切片中，芯层与两侧翼区各自的几何异或面积均为零。此处仅核验三维结构与材料映射。

## 本机实件与在线验收

| 文件 | 所选单元 | 1/0 层往返几何异或面积 |
| --- | --- | --- |
| compact.gds | BTO_DC_COMPACT | 0 µm² |
| BTO_SB_nominal.gds | SB_D5_L16，六个顶层之一 | 0 µm² |
| microring_validation.gds | MICRORING_VALIDATION | 0 µm² |

上述 BTO 文件只检验版图几何，未根据层号推断实际工艺和光学常数。交付样例仅含独立合成图形。本机服务实测能够列出两个顶层单元，不自行选择；映射遗漏图层时返回 HTTP 400。使用 EBeam 预设导入三维裁剪样例、校验无源项目、按原版图导出后，gdstk 复读 1/0 和 2/0 两层的几何异或面积均为 0 µm²。

交付包 `gds-fixtures.zip` 含 4 个合成 GDS 和两个可重载的 JSON。可直接运行 `strip_2d.json` 复核 450 步点源示例。`rib_3d.json` 采用 EBeam 示例中的硅折射率与硅氧包层，用于核对层高及裁切，需添加激励后才能运行。该样例的两个硅层都用 3.476，与上述区分材料优先级的独立测试设置不同。
