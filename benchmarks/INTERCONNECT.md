# 从二维端口到 INTERCONNECT 光学 S 参数

工作台按端口逐一重新激励，得到每个输入至每个输出的复数响应。仅有功率曲线、单端激励或末帧场快照的旧任务不能补齐矩阵。复验证据见[本机验收](INTERCONNECT_VALIDATION.md)。

## 适用范围

- 适用于无损、非磁、均匀网格的 XY 工程，X 两端设有平直引线。开启 PML，关闭镜像。每个端口投影一个 Ey 主偏振基模，Hz 垂直于平面。电磁场仍在二维全域求解。
- 2–8 个端口，左右两侧各至少一个。每条线窗覆盖单独芯层及两侧包层，向外延伸至边界的介质不变。同侧线窗不重叠。自动识别依赖边缘截面的折射率，需按实际引线检查窗口、名称和顺序。窄包层、并行近耦合引线或截面上明显的辐射场会引入投影误差。
- 该矩阵只描述选定的基模通道。高阶模、偏振转换、出平面辐射及材料频散不包括在导模功率中。二维有效折射率不能直接替代三维晶圆模型。介质折射率在中心波长取值并固定。该方法不应用于斜端口、三维模式面或需要多模端口的结构。
- 采样使用原工程第一光源的中心波长和时间波形，每列单独设置单位幅度、零相位、指向器件的导模线源。原探测器、其他源和采集计划不参与矩阵计算，用户工程保持原样。连续波测一个频点。高斯脉冲在中心波长 ±5% 内选 3–401 个等频率间隔样点，波长列表按降序返回。加密频率轴不会延长观测时窗。

## 例程与数据

以下例程将波导导出的矩阵转换为光学 N 端口文本文档。脚本内直接调用 `run` 不经过工作台的后台任务守护，实际大规模求解应通过工作台启动。

```python
from pathlib import Path
from photfdtd.gui import examples, smatrix
from photfdtd.interconnect import from_dat, to_dat

c = examples.example("waveguide", dimension=2, waveform="gaussian", capture=True)
spec = smatrix.suggest(c)
print(smatrix.validate(c, spec)["estimated_mib"])
data = smatrix.run(c, spec)
print(data["warnings"])
with Path("guide.dat").open("x", encoding="utf-8") as out:
    out.write(to_dat(data, spec))
loaded = from_dat(Path("guide.dat").read_text(encoding="utf-8"))
```

端口定义由 `name`、`side`（`left` 或 `right`）、`x`、`y0`、`y1` 组成，位置均为从零开始的整数格。参考平面经过 Ey 采样点 xΔ，横向采样格为 [y0,y1)，Ey 位于 (j+½)Δ。左侧入波向 +X 传播，右侧入波向 −X 传播。每个源在其参考面外侧两格，取 E、H 匹配的等效电流和磁流激励。输出的相位包括两侧引线至参考面的传播相位。比较不同模型前应统一参考面、端口方向和模式相位，必要时另行去嵌。

返回矩阵维度为 `[频率, 输出端口, 输入端口]`。频率以 Hz 升序保存。NPZ 的 `S` 为复数组，JSON 用 `real`、`imag` 分开表示。按列表顺序，S₂₁ 对应 `S[:,1,0]`，功率比为 |S₂₁|²。CSV 中端口序号从 1 开始，相位取主值。缺失群延迟在 JSON 为 null、CSV 为空、NPZ 为 NaN。

## 数值约定

采用 [Lumerical 的相位约定](https://optics.synopsys.com/hc/en-us/articles/1500006150981-Circular-polarization-and-phase-convention)，时间因子为 exp(−iωt)，沿 +X 的前向场因子为 exp(+iβx)。同一直波导的两个方向均应得到 exp(+iβL)。每个频点在各端口求离散导模，选择正向 Ey 主峰为正实数，正负方向使用同一个横向电场基准。

以 Δ 表示格距，Δt 表示时间步。令 k = 2Δ sin(ωΔt/2)/(cΔt)，b = 2 sin(βΔ/2)。Hz 先在参考面两侧半格取均值，时间上补偿半步。空间平均系数 cos(βΔ/2) 已含在中心导纳 Y = k cos(βΔ/2)/b 中。归一化模式 m 满足 Σ εⱼ mⱼ² = 1。复功率波按下式计算。

```text
e = Σ εⱼ mⱼ Eyⱼ
h = Σ mⱼ Hzⱼ / Y
a± = √(Y Δ/8) (e ± h)
```

每列分别记录全部参考面的入波 A 与出波 B，通过线性求解 S A = B 获得复数矩阵。对每个激励按对应入波缩放列，减小源幅度差对矩阵条件数的影响。未施加对称化、强制无源化或功率截断。

| 诊断字段 | 含义与判据 |
|---|---|
| `condition_number` | 列归一化后的入波矩阵二范数条件数。达到 10⁵ 拒绝求解 |
| `incident_leakage` | 其他端口入射功率之和相对激励端入射功率的最坏比例。超过 0.001 提示 |
| `sigma_max` | 每频点最大奇异值。超过 1.001 提示检查被动性 |
| `reciprocity_error` | S 与转置矩阵逐元素之差的最大绝对值。超过 0.01 提示检查互易性 |
| `window_error` | 两窗复幅差的全矩阵最大绝对值。超过 0.01 提示延长仿真 |

连续波比较最后两段各约五个周期的谐波加直流最小二乘拟合。脉冲比较整体与前 80% 时间样本，若同一激励在所选频带内的最小入射功率不超过最大值的 10⁻⁴，则拒绝输出。群延迟为展开相位对 ω 的数值导数。连续波、弱通道、相位跳变、时窗不稳定或最大频率间隔与总时长之积达到 0.5 时不报相应时延。阈值仅作筛查，窄线宽器件需另行延长时窗并检查相位收敛。

## 与 INTERCONNECT 互通

根据[光学 S 参数格式](https://optics.synopsys.com/hc/en-us/articles/360036618513-S-parameter-file-formats-and-usage)写出完整的 transmission 块。每个端口有位置头，每个输出输入组合有一块，保留线性幅值及弧度制展开总相位。模式编号固定为 1。没有另写群延迟头，以免重复计入传播相位。读取器接受有无位置头和频率升降序，拒绝缺项、各块频率不一致、多模、参数扫描及单列群延迟头。逆向读取通过名称匹配端口，复数往返允许相位相差整周。

在 INTERCONNECT 的 Optical N Port S-Parameter 元件启用文件加载，指定导出的宽带 DAT。将 Optical Network Analyzer 的输出连接到待激励端口，其余端口分别连接分析仪输入。核对 ONA 实际输出的频率数组后再比较复传输及功率。本机 2026 R1 测试的 ONA 采样区间为 [start,stop)，对 N 个等间距样本，设置 start = f₀、stop = fₙ₋₁ + Δf、点数 = N。若 stop 直接取文件最后一个频点，采样错位会产生明显相位差。复验步骤见 [ONA 对照脚本](interconnect_ona.py)。

记录元件使用的无源性修正或插值选项。单频值不含频率斜率，不能恢复宽带响应。商用求解器中的对应导出接口为 [FDTD exportsweep](https://optics.synopsys.com/hc/en-us/articles/360034930553-exportsweep-Script-command) 和 [MODE exportemesweep](https://optics.synopsys.com/hc/en-us/articles/360037198114-exportemesweep-Script-command)。LDF 保存工作区或 D-card，不能直接用本读取器处理。
