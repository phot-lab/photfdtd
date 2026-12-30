# GDSII 与仿真网格

工作台使用 KLayout 的 Python 库读取和写入 GDSII。全流程无需打开版图软件。工作台安装包含此依赖，单独使用 Python 接口可在仓库根目录运行 `python -m pip install -e ".[gds]"`。工程 JSON 内保存原始数据库单位、裁剪后的轮廓、孔洞和材料参数，后续求解无需读取原 GDS 文件。

## 从版图到模型

1. 导入 GDSII 并选择顶层单元。预览按层和数据类型列出已展开的图元，使用文件自身的数据库单位。多顶层文件须选择其中一个。阵列、旋转、反射、平移、缩放和有宽度的路径会在顶层坐标系展开。
2. 选择工艺表或逐层填写材料。每个 `layer/datatype` 都须明确保留或跳过。文字标签不生成介质，纯文字层只能跳过。对于刻蚀层、标记层和未识别层，先核对实际工艺再决定处理方式。
3. 在二维 XY 模型中输入有效折射率。在三维模型中设置材料折射率、底面 Z 与正厚度。所有长度使用 nm。Z 可为负值，后映射的材料在重叠处优先。材料库采用指定波长查表，后续添加光源时按光源波长重新解析。
4. 正掩模填充多边形内部，负掩模填充裁剪框减去多边形后的区域。未指定裁剪框时采用所有启用层的联合包围盒，排除仿真留白。负掩模的实体取决于裁剪范围，重新导入时需保留相同边界。复杂工艺中的多步刻蚀、沉积及布尔组合需先转为明确的材料区。
5. 确认预览后以导入项目替换当前项目。源和探测器初始为空，可直接检查截面模式。运行 FDTD 前需添加光源并核实传播方向、包层、器件是否延伸至吸收层及采样位置。

### 工艺表

GDS 只携带图形及图层编码，不携带光学材料。内置映射在 [gds_presets.py](../../photfdtd/gds_presets.py)，须明确选择。标称厚度和常数折射率仅为可编辑起点。

| 工艺表 | 正掩模示例 | 需核实的差异 |
| --- | --- | --- |
| [SiEPIC EBeam](https://github.com/SiEPIC/SiEPIC_EBeam_PDK/blob/master/klayout/EBeam/EBeam.lyp) | 1/0 硅 220 nm，2/0 硅 90 nm | 1/99 为绘制波导时的路径，1/10 与 68/0 为识别图层 |
| [SiEPIC openEBL SiN](https://github.com/SiEPIC/openEBL-2024-10-SiN) | 4/0 氮化硅 400 nm | 按工艺核实薄膜与包层 |
| [gdsfactory gpdk](https://github.com/gdsfactory/gdsfactory/blob/main/gdsfactory/gpdk/layer_map.py) | 1/0 硅 220 nm，2/0 硅 150 nm，3/0 硅 90 nm | 2/6 和 3/6 为刻蚀层，未自动映射为薄膜 |

## 导出版图与检查网格

以 MMI 为例，选择 **GDS → 导出 → XY 版图**，确认表中 MMI 的几何来源为“设计轮廓”。按工艺设置 MMI 和外接波导的层号与数据类型。若它们属于同一掩模，指定相同的编号对。点“预览导出”，查看重新读取的 GDS 文件。点击过渡段放大检查边缘，点“复位”恢复全图。复杂图形的虚线框仅表示包围盒。

| 导出模式 | 几何来源 | 核对内容 |
| --- | --- | --- |
| XY 版图 | 原掩模 | 导入时裁剪范围内的多边形、孔洞与掩模极性。默认沿用原层号与数据类型。 |
| XY 版图 | 设计轮廓 | 按当前器件参数构造边界。沿 X 或 Y 的 MMI、锥形波导、S 弯和 Y 分支等使用这一路径，斜边与曲边无需绕行 FDTD 单元。 |
| XY 版图 | 网格投影 | 缺少连续俯视轮廓的器件沿 Z 投影材料网格，可能出现阶梯边缘。界面会标出这些器件。 |
| Z 网格截面 | 网格截面 | 查看指定 Z 格点的材料占用，核对窄缝、接口与重叠。截面保留栅格台阶，按正形输出。 |

**坐标精度 DBU** 决定 GDS 整数坐标的物理间距。设计轮廓要求 `precision_nm ≤ spacing_nm`。曲线以多边形表达，平滑段按弦中点偏差目标 0.25 DBU 细分，圆弧按弦高细分，最后在全局坐标中取整。这个目标仅用于曲线采样。原始尺寸以格数给定时，缩小 DBU 无法恢复参数在网格化时丢失的细节，也不会改变求解精度。

**导入后**，工程保留裁剪后的轮廓和数据库单位。网格按这些轮廓采样，改变网格间距时重新采样。导出 XY 版图可保留原掩模边界，导出 Z 网格截面则会看到当前网格的台阶。二维模型的 Z 格点固定为 0。

## Python 接口

以下示例假定 `strip.gds` 只有一个顶层，1/0 是硅芯，其他层已确认为不参与仿真的辅助图形。实际使用须先检查 `info["layers"]`。多顶层文件可通过 `inspect_gds(path, cell="TOP")` 选择。

```python
import json
from pathlib import Path

from photfdtd.gds import inspect_gds, import_gds, export_gds, layout_source

path = Path("strip.gds")
info = inspect_gds(path)
print(info["cells"], info["dbu_nm"], info["bbox_nm"])
if info["cell"] is None:
    raise ValueError("请选择顶层单元")

mapping = []
for layer in info["layers"]:
    pair = layer["layer"], layer["datatype"]
    print(pair, layer["count"], layer["bbox_nm"])
    row = dict(layer=pair[0], datatype=pair[1])
    if pair == (1, 0):
        row.update(material="Si", z_nm=0, thickness_nm=220, polarity="positive")
    else:
        row.update(skip=True)
    mapping.append(row)

model = import_gds(path, cell=info["cell"], dimension=3, spacing_nm=20,
                   padding_nm=400, background_n=1.444, wavelength_nm=1550,
                   mapping=mapping)
config = model["config"]
print(model["report"])
for obj in config["objects"]:
    print(obj["name"], layout_source(obj))  # mask / design / grid
with open("strip.json", "x", encoding="utf-8") as project:
    json.dump(config, project, ensure_ascii=False, separators=(",", ":"))

targets = [dict(index=0, tag=1, layer=1, datatype=0)]
export_gds(config, "mask.gds", mapping=targets, precision_nm=1, mode="layout")
z_index = config["objects"][0]["start"][2]
export_gds(config, "grid.gds", mapping=targets, precision_nm=1,
           mode="slice", z_index=z_index)
```

两种读取函数也接受原始 `bytes`。导出函数返回 `bytes`，可省略路径。指定文件路径时仅新建文件，不覆盖现有文件。

## 坐标、导出与精度

- `report.origin_nm` 是网格低侧外边界在版图绝对坐标系中的位置，单元中心为 `origin_nm + (i + 0.5) × spacing_nm`。二维 Z 固定为零。XY 按单元中心奇偶填充，Z 按同一全局网格量化上下界。报告列出原始和实际厚度及面积。
- 网格只近似表示连续边界。小于网格的孤岛、孔洞和量化后完全消失的膜层将被拒绝。局部窄缝、尖端及耦合间距需检查实际网格并以更细网格复验。重划时从原始整数轮廓重新采样。
- `mode="layout"` 按 `layout_source(obj)` 指示的几何来源写入单顶层平面多边形。原始引用层级、文本和 PATH 类型不会保留。独立工艺映射 JSON 保存材料语义。
- `mode="slice"` 导出给定 `z_index` 的正向材料截面，扣除被更高优先级器件遮挡的部分。每个对象的主材 `tag=1` 和可选次材 `tag=2` 都须映射或显式跳过。同一输出层内图形合并，具有不同材料、极性或高度的图形应分配不同层号。
- 输入输出各限 8 MiB，128 层，最多 1024 个顶层和 64 级引用，展开上限 5 万实例、5 万图元、25 万顶点。单层裁剪后最多 2 万顶点和 25 万占用 XY 列。网格每轴至多 1024 格，合计至多 3200 万格。新导入的紧凑工程 JSON 限 216 KiB，完整工程 256 KiB。超限时缩小裁剪区域或先提取独立器件。
