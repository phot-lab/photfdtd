# FDTD 性能与数值复测

在仓库根目录运行 `benchmarks/fdtd_step.py`。每条命令独立启动一个 Python 进程，Windows 需安装 `psutil` 以读取峰值工作集。比较前后版本时，两次运行使用同一 Python、GPU、网格与步数。下面的 PowerShell 示例把基线代码和场数据保存在临时目录。

```powershell
$env:MPLBACKEND = 'Agg'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$reference = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
git archive --format=zip --output="$reference/source.zip" 95fbf2e photfdtd
Expand-Archive -LiteralPath "$reference/source.zip" -DestinationPath $reference
python benchmarks/fdtd_step.py --checkout $reference --case pml-3d --backend torch.cuda.float64 --save "$reference/fields.npz"
python benchmarks/fdtd_step.py --case pml-3d --backend torch.cuda.float64 --compare "$reference/fields.npz"
python benchmarks/fdtd_step.py --case pml-3d --backend torch.cuda.float32 --compare "$reference/fields.npz"
```

- `--case 2d` 与 `3d` 使用 384 × 256 × 1 和 96 × 80 × 64 网格。三个轴的间距分别为 50、60、70 nm。随机初值使用 NumPy 种子 42，覆盖边界和角点。
- `pml-2d` 与 `pml-3d` 在每个有效轴两侧添加厚度为 6 个网格的 PML，并加入两块重叠介质。
- `pml-source-2d --steps 200` 从零场开始，用中心连续点光源激励 1003 步，波长 1550 nm，偏振沿 z 轴。`pml-line-2d` 使用 200 个采样点的高斯分布线源，周期 15 步。两例均包含 PML 和重叠介质。
- `--backend numpy` 用于独立 CPU 基准。原版 `torch.cuda.float32` 实际创建双精度场，单精度误差以原版 `torch.cuda.float64` 为参考。输出 `dtype` 记录实际状态。
- 默认先预热 3 步，再连续测 5 组，每组 12 步。CUDA 在每组之前和之后同步。中位时间仅含步进，`import_setup_run_ms` 另计从导入 NumPy 和 photfdtd 起到最后一次同步的总耗时，包含初始化和首次编译。两项均不含参考场读写与数值比对。
- `peak_rss_mib` 为进程峰值驻留内存。`peak_allocated_mib` 和 `peak_reserved_mib` 分别为 PyTorch CUDA 分配器的峰值分配量和峰值保留量。采集截止于求解结束。
- `--compare` 对最终 E、H 全场分别计算最大绝对误差和相对 L2 误差。检查 `cuda_kernel_cache_hits` 以及标准错误中的回退警告，以确定实际执行路径。设置环境变量 `PHOTFDTD_CUDA=0` 可复测 PyTorch 回退路径。

## 第一轮实测（CUDA 和加载内存）

Windows，NVIDIA GeForce RTX 4060 Laptop GPU，驱动 616.56，PyTorch 2.4.0+cu118。基线为 `95fbf2e`。各例独立采样，剔除发生内存保护暂停的计时。

| NumPy FP64 | 原版 ms/步 | 优化版 ms/步 | 原版峰值 RSS MiB | 优化版峰值 RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| 2d | 8.338 | 7.673 | 432.48 | 123.95 |
| 3d | 82.277 | 66.594 | 493.44 | 167.98 |
| pml-2d | 9.260 | 6.913 | 433.47 | 125.40 |
| pml-3d | 109.887 | 84.445 | 573.56 | 180.88 |

| CUDA FP64 | 步数 | 原版 → 优化版 ms/步 | 步进加速 | 峰值分配显存 MiB | 峰值 RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2d | 63 | 1.525 → 0.0755 | 20.19× | 16.50 → 7.50 | 536.75 → 551.30 |
| 3d | 63 | 1.565 → 0.3203 | 4.89× | 87.75 → 39.75 | 537.70 → 551.10 |
| pml-2d | 63 | 6.015 → 0.1343 | 44.80× | 19.02 → 7.86 | 587.72 → 608.20 |
| pml-3d | 63 | 11.006 → 0.4995 | 22.03× | 163.96 → 53.77 | 600.10 → 609.02 |
| pml-source-2d | 1003 | 7.775 → 0.2103 | 36.96× | 19.02 → 7.86 | 588.98 → 608.11 |
| pml-line-2d | 1003 | 13.247 → 0.2875 | 46.08× | 19.03 → 7.86 | 613.78 → 637.01 |

前后两版的 CPU 和 CUDA 双精度结果均与各自基线的 E、H 逐值相等。两项 1003 步测试使用 `--steps 200`。200 点线源从导入至最后一次同步的实测总耗时为 18.503 → 6.030 秒，约 3.07 倍。相同线源仅运行 63 步时，总耗时为 5.711 → 5.207 秒。首次编译和依赖加载在短仿真中占比较大。CUDA 进程主机内存峰值增加约 9 至 23 MiB。

| 优化版 CUDA FP32 | ms/步 | 峰值分配显存 MiB | 相对原版 CUDA FP64 的 E / H 相对 L2 误差 |
| --- | ---: | ---: | ---: |
| 2d | 0.0455 | 3.75 | 9.53e-6 / 9.60e-6 |
| 3d | 0.0831 | 18.75 | 7.84e-6 / 7.87e-6 |
| pml-2d | 0.1822 | 3.95 | 9.71e-6 / 9.75e-6 |
| pml-3d | 0.2693 | 26.56 | 7.85e-6 / 7.13e-6 |
| pml-source-2d | 0.2068 | 3.95 | 1.14e-6 / 1.17e-6 |

## 第二轮实测（CPU FDTD 和 FDE）

基线冻结于第一轮完成后，包括未提交的 CUDA、材料和存档相关源码。以下比较使用同一台 i7-14650HX，Python 3.11、NumPy 1.26.4、SciPy 1.11.4、Numba 0.59.0。沿用上面的单线程 BLAS、OpenMP 与 Agg 设置。每个配置独立启动进程，RSS 包含解释器与依赖。复测时将 `$previous` 指向含 `photfdtd` 目录的第一轮源码快照，`$reference` 为独立的输出目录。

```powershell
$previous = Join-Path $env:TEMP 'photfdtd_95fbf2e_bench_cpu_fde'
$reference = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
python benchmarks/fdtd_step.py --checkout $previous --case pml-3d --save "$reference/cpu.npz"
$env:PHOTFDTD_CPU = 'numpy'
python benchmarks/fdtd_step.py --case pml-3d --compare "$reference/cpu.npz"
$env:PHOTFDTD_CPU = 'numba'
$env:NUMBA_NUM_THREADS = '8'
$env:NUMBA_CACHE_DIR = "$reference/jit"
python benchmarks/fdtd_step.py --case pml-3d --compare "$reference/cpu.npz"
python benchmarks/fdtd_step.py --case pml-3d --compare "$reference/cpu.npz"
```

### CPU FDTD

每格依次给出第一轮基线、默认 NumPy 分块、8 线程 Numba 的测量值。四例均为双精度，63 步后 E、H 全场与各自基线逐值相等。三维 PML 为首次编译，其他 Numba 算例复用磁盘缓存。

| 算例 | 中位 ms/步 | 含导入总时间 s | 峰值 RSS MiB |
| --- | ---: | ---: | ---: |
| 2d | 4.237 / 3.668 / 0.867 | 3.292 / 1.667 / 1.972 | 125.62 / 119.91 / 168.20 |
| 3d | 63.128 / 22.659 / 3.164 | 5.501 / 2.928 / 2.251 | 169.09 / 145.94 / 194.40 |
| pml-2d | 7.801 / 3.108 / 1.634 | 1.937 / 1.498 / 2.194 | 123.89 / 120.21 / 169.89 |
| pml-3d | 65.398 / 32.898 / 5.540 | 6.166 / 3.545 / 3.680 | 181.23 / 155.92 / 218.44 |

三维 PML 的 Numba 首次预热三步共 1.915 秒。新进程复用磁盘缓存后，预热三步共 0.706 秒，稳态 6.445 ms/步，含导入共 2.474 秒，峰值 RSS 204.66 MiB。显式选择 Numba 会增加进程内存。可检查 JSON 中的 `numba` 和 `numba_threads` 确认编译内核及线程数。

### FDE 本征求解

```powershell
python benchmarks/fde_modes.py --checkout $previous --save "$reference/real"
python benchmarks/fde_modes.py --compare "$reference/real"
python benchmarks/fde_modes.py --checkout $previous --pml --save "$reference/pml"
python benchmarks/fde_modes.py --pml --compare "$reference/pml"
python benchmarks/fde_modes.py --checkout $previous --depth 240 --plot --save "$reference/volume"
python benchmarks/fde_modes.py --depth 240 --plot --compare "$reference/volume"
python benchmarks/fde_modes.py --depth 240 --compare "$reference/volume"
```

默认横截面为 96 × 80，使用 `--shape 128 112` 可复测大截面。500 × 220 nm 矩形波导芯层折射率为 3.48，包层为 1.44。波长 1550 nm，横向网格间距 25、22 nm。底层 `philsol` 取最靠近目标有效折射率 2.4 的两个本征对，初始向量由种子 42 生成。PML 的 x 低端、高端、y 低端、高端分别厚 6、7、8、9 格。第二个 PML 本征对包含高损耗模式，保留用于数值对照。总时间覆盖算子组装、稀疏求解与六个场分量的重建。96 × 80 为三次独立进程的中位数，128 × 112 为单次。

| 截面、边界 | 组装 ms | 总时间 ms | 峰值 RSS MiB |
| --- | ---: | ---: | ---: |
| 96 × 80，零边界 | 24.4 → 15.1 | 765.7 → 251.5 | 217.78 → 164.89 |
| 96 × 80，PML | 249.9 → 22.4 | 1850.6 → 1714.4 | 224.88 → 224.71 |
| 128 × 112，零边界 | 42.0 → 24.1 | 1951.5 → 526.8 | 341.26 → 215.34 |
| 128 × 112，PML | 544.5 → 33.0 | 4457.2 → 3928.1 | 341.54 → 341.36 |

四组主算子及七个辅助矩阵逐元素相等。优化版归一化残差最大 8.20e-14，有效折射率最大绝对差 1.17e-14。每个模式的六个分量共用一个相位校正后，最大单分量相对 L2 误差为 2.94e-13。

### 从三维波导取截面

`--depth 240` 通过 `Grid.add_object` 在 96 × 80 × 240 网格中叠放氧化物包层和硅芯，使用 `Solve` 在 z 索引 120 处求解。记录从建网到得到两模六场的时长。基线需要先调用 `plot()`。以下为三轮独立进程的中位数。

| 路径 | 建网至求解完成 ms | 含导入总时间 ms | 峰值 RSS MiB |
| --- | ---: | ---: | ---: |
| 基线，先绘图 | 978.5 | 2413.3 | 342.88 |
| 优化版，先绘图 | 468.7 | 1938.1 | 255.87 |
| 优化版，直接求解 | 287.0 | 1617.7 | 266.05 |

两种优化路径相对基线的最大有效折射率绝对差为 5.33e-15，六分量相位对齐后最大相对 L2 误差为 1.96e-13。

## 第三轮实测（CUDA 材料、FDE 与镜像缩域）

本轮比较第二轮结束时的冻结源码与 `23b5fcf` 所采用的执行路径。硬件、Python 和库版本与前两轮相同。FDE 在 CPU 上运行。镜像缩域以同版本完整网格为参考。

外部监控串行调度，系统可用内存低于 1000 MiB 时暂停。独立进程分别在高于 1450、1250 MiB 时启动和恢复，CUDA 缩域预加载进程使用 1250、1150 MiB。每个算例从建网到校验期间若发生暂停，剔除该次计时。FP64 线源采用完整重测数据。以下命令仅复现基准负载。

复测使用仓库根目录下的当前脚本。第二轮源码快照独立保存在本机临时目录，目录下应有 `photfdtd`。若快照缺失，可单独运行当前版本并省略 `--compare`。第一轮使用的 `95fbf2e` 与本轮基线之间还包含两轮优化。

```powershell
$env:MPLBACKEND = 'Agg'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PHOTFDTD_CUDA = '1'
$env:PHOTFDTD_CUDA_LAYOUT = 'aos'
$env:PHOTFDTD_CUDA_MATERIALS = '1'
$env:PHOTFDTD_CUDA_GRAPH = '1'
$previous = Join-Path $env:TEMP 'photfdtd_95fbf2e_bench_layout'
$reference = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
```

### CUDA 布局、材料索引和图重放

`cuda_layout.py` 在同一进程内先后测试空网格、两块重叠介质、六面 PML、介质与 PML 组合。每项重新建网，随机种子 42，PML 宽度 6 格。每项预热 8 步，随后同步测量 5 组、每组 40 步，报告**单进程内 5 组中位数**。计时范围为 `fdtd.Grid.run` 步进，初始化与编译单列在 `setup_warmup_ms`。下表取第四项 `both`，峰值与存量均为 PyTorch 分配器读数，存量取第 208 步后、导出场之前。

| 网格 | 精度 | 基线 → 默认 ms/步 | 加速 | 峰值分配显存 MiB | 步进结束存量 MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 96 × 80 × 64 | FP32 | 0.2245 → 0.1191 | 1.88× | 29.86 → 23.68 | 24.24 → 18.05 |
| 96 × 80 × 64 | FP64 | 0.3934 → 0.3376 | 1.17× | 62.46 → 47.90 | 50.71 → 36.65 |
| 160 × 144 × 128 | FP32 | 1.4395 → 1.2686 | 1.13× | 163.36 → 131.24 | 129.36 → 97.24 |
| 160 × 144 × 128 | FP64 | 2.9023 → 2.5313 | 1.15× | 325.21 → 256.96 | 257.21 → 188.96 |

同一版本逐项切换配置，以下仍为 `both` 的中位 ms/步。AoS 将同一格的三个分量相邻存放，SoA 将同一分量的所有格点相邻存放。默认使用 AoS、16 位材料索引及符合条件时的 CUDA Graph。

| 网格 | 精度 | AoS 密集材料 | AoS 密集材料 + Graph | AoS 索引 | AoS 索引 + Graph | SoA 索引 + Graph |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 96 × 80 × 64 | FP32 | 0.2109 | 0.1223 | 0.2417 | 0.1191 | 0.1476 |
| 96 × 80 × 64 | FP64 | 0.4479 | 0.3902 | 0.3336 | 0.3376 | 0.3460 |
| 160 × 144 × 128 | FP32 | 1.4641 | 1.4337 | 1.2455 | 1.2686 | 1.2150 |
| 160 × 144 × 128 | FP64 | 2.9085 | 2.9007 | 2.5039 | 2.5313 | 2.5386 |

- 两种网格、两种精度、四类模型、七种候选组合共 112 次全场对照，E、H 最大绝对差均为零。对照双方使用相同精度。小网格 FP32 的图重放收益较大，大网格的主要收益来自材料索引。
- `PHOTFDTD_CUDA_LAYOUT=soa` 选择 SoA。`PHOTFDTD_CUDA_GRAPH=0` 关闭图重放。默认图重放适用于融合内核可用、至少有一面边界且边界全为 PML 的情形，源和探测器仍在每个半步执行。脚本的 `--manual-replay` 用于无源诊断，本表取普通 `ms` 字段。
- `PHOTFDTD_CUDA_MATERIALS=0` 使用密集材料。索引表最多容纳 65,536 种逆介电率三元组，超过容量会转为密集存储。直接访问可写属性 `inverse_permittivity` 也会展开整张表。只读截面可用 `inverse_permittivity_region(index)`。

```powershell
python benchmarks/cuda_layout.py --checkout $previous --precision float32 --shape 96 80 64 --save "$reference/layout32"
python benchmarks/cuda_layout.py --precision float32 --shape 96 80 64 --compare "$reference/layout32"
```

切换精度或网格尺寸时，使用新的参考目录，并对基线和当前版本传入相同参数。只切换布局、材料或图重放开关时可重复使用同一参考场。

`python tests/test_cuda.py` 的两项 CUDA 回归测试通过。材料覆盖 65,536 和 65,537 条记录。图重放覆盖场指针、时间步长、介质、CUDA 流、PML 历史和边界顺序变更，两种精度下各 135 帧探测器记录均与密集材料直接执行逐值一致，保存、读取和修改材料后可继续步进。

### CUDA 默认路径与连续材料

`fdtd_step.py` 每项独立进程，预热 3 步后取 5 组中位数，每组步数由 `--steps` 给出。`graded-3d` 的介电率从 1.1 到 3.5 逐格线性变化，会触发密集存储。FP32 连续材料步进时间增约 3.9%，峰值显存持平。六例最终 E、H 全场最大绝对差均为零。

| 算例 | 精度 | 总步数 | 基线 → 默认 ms/步 | 峰值分配显存 MiB | 峰值 RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 3d | FP32 | 203 | 0.0774 → 0.0763 | 18.75 → 14.06 | 552.29 → 558.47 |
| 3d | FP64 | 203 | 0.3434 → 0.3232 | 39.75 → 28.69 | 551.29 → 557.68 |
| graded-3d | FP32 | 203 | 0.0776 → 0.0806 | 22.50 → 22.50 | 565.08 → 568.47 |
| graded-3d | FP64 | 203 | 0.3452 → 0.3337 | 46.50 → 45.75 | 562.37 → 566.73 |
| pml-line-2d | FP32 | 1003 | 0.2914 → 0.2672 | 3.95 → 2.96 | 643.18 → 647.18 |
| pml-line-2d | FP64 | 1003 | 0.2597 → 0.2069 | 7.86 → 5.71 | 643.21 → 647.09 |

```powershell
python benchmarks/fdtd_step.py --checkout $previous --backend torch.cuda.float64 --case graded-3d --steps 40 --save "$reference/graded.npz"
python benchmarks/fdtd_step.py --backend torch.cuda.float64 --case graded-3d --steps 40 --compare "$reference/graded.npz"
```

将 `--case` 改为 `3d` 可复测均匀介质。线源使用 `--case pml-line-2d --steps 200`。每个算例和精度各保存一份参考场。

### FDE 算子化简与嵌套剖分

以下为**每配置单次独立进程**。沿用第二轮矩形波导、目标有效折射率和初始向量，总时间覆盖组装、两个本征对求解与六场重建。标准步长 25、22 nm，细网格两个方向均为 10 nm。两侧 PML 仅在 x 低端、y 高端设置，厚度各为 6、9 格。有损芯层折射率为 `3.48 + 1e-5j`，采用零边界。总时间与峰值内存来自同次运行，原算子残差取两模中较大值。

| 截面与边界 | 基线 → 优化 ms | 加速 | 峰值 RSS MiB | 主算子非零元数 | 原算子相对残差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 96 × 80，零边界 | 273.3 → 134.6 | 2.03× | 165.31 → 138.63 | 226480 → 137468 | 7.00e-13 |
| 96 × 80，四侧 PML | 1783.6 → 727.1 | 2.45× | 225.95 → 172.52 | 226887 → 129732 | 1.64e-13 |
| 128 × 112，零边界 | 584.4 → 219.6 | 2.66× | 215.77 → 162.52 | 425456 → 257020 | 6.96e-13 |
| 128 × 112，四侧 PML | 4129.2 → 1721.8 | 2.40× | 342.25 → 232.64 | 425991 → 246020 | 1.62e-13 |
| 96 × 80，两侧 PML | 1916.1 → 857.3 | 2.24× | 219.28 → 171.55 | 227921 → 132607 | 2.55e-13 |
| 96 × 80，有损芯层 | 810.7 → 390.5 | 2.08× | 220.49 → 179.70 | 229038 → 137468 | 6.95e-13 |
| 192 × 160，10 nm 零边界 | 452.3 → 302.3 | 1.50× | 185.43 → 184.16 | 307004 → 306720 | 9.22e-12 |
| 192 × 160，10 nm 四侧 PML | 5987.3 → 3887.7 | 1.54× | 435.45 → 352.21 | 406541 → 326648 | 4.38e-12 |

化简保留 `Cx @ Cy - Cy @ Cx` 在 PML 内产生的修正。以 128 × 112 为例，化简后四侧 PML 的默认列排序耗时 1905.1 ms，嵌套剖分为 1721.8 ms，SuperLU 的 `lu.nnz` 从 581 万降至 475 万。实数零边界采用最小度排序为 219.6 ms，改用嵌套剖分为 361.1 ms。因此本版对 PML 采用长边递归剖分与双分量交错，对实数零边界保留 `MMD_AT_PLUS_A`，无 PML 的复数材料沿用 SciPy 默认排序。[Lightsim 模式求解器](https://github.com/su3co/lightsim/blob/main/docs/modules/mode-solver.md)

八组测试的七个辅助矩阵均逐值相等，主算子最大绝对差 1.83e-9。优化解代入基线矩阵后，`||P_ref E − β²E||₂ / ||β²E||₂` 最大 9.22e-12。有效折射率最大绝对差 3.72e-12，六场归一化重叠最小 0.9999999999999971。每模统一校正相位后，最大单分量相对 L2 误差 3.78e-7，来自 10 nm 四侧 PML 的高损耗次模。该算例主模有效折射率虚部从 6.324210962895e-6 变为 6.324210962628e-6。

```powershell
python benchmarks/fde_modes.py --checkout $previous --fine --shape 192 160 --pml --save "$reference/fine-pml"
python benchmarks/fde_modes.py --fine --shape 192 160 --pml --compare "$reference/fine-pml"
```

标准网格省略 `--fine`，指定 `--shape 96 80` 或 `--shape 128 112`。四侧 PML 使用 `--pml`，两侧使用 `--asymmetric`，有损芯层使用 `--lossy`，实数零边界省略这三项。每组参数使用独立参考目录。

### 镜像缩域的完整网格对照

`mirror_domain.py` 使用 129 × 96 × 32 网格，间距 50 nm，外侧 PML 宽 4 格。x、y 轴采用 PEC 外端，PML 两侧内界面的 E 点电导率均为零。完整模型包含四个 z 偏振点源，关于 x 中心面同相、关于 y 中心面反相。半域仅保留低 x 侧，四分之一域再保留低 y 侧。线探测器在全域 y=57、z=15，覆盖 x=10…119，包含被镜像的区域。[对称模型用法及限制](../README.md#mirror-symmetry-in-fdtd-对称与反对称缩域)

每个进程先运行 4 步，再将连续 96 步总时间除以 96。计入源注入、对称面处理、探测器采样及 HDF5 写入，测量结束后才读回探测器、重建完整场并比对。E/H 占用仅统计两组场数组，峰值 RSS 与峰值分配显存包括步进所需的其他开销。

| 计算域 | 存储网格 | NumPy FP64 ms/步 | 峰值 RSS MiB | E/H 占用 MiB |
| --- | --- | ---: | ---: | ---: |
| 完整 | 129 × 96 × 32 | 29.746 | 146.88 | 18.141 |
| 半域 | 65 × 96 × 32 | 19.268 | 131.25 | 9.141 |
| 四分之一域 | 65 × 49 × 32 | 7.167 | 124.17 | 4.666 |

NumPy FP64 为每配置单次测量。四分之一域的 E/H 存储减少 74.3%，步进加速 4.15 倍。

CUDA 时间与峰值分配显存采用**同一预加载进程内三次独立建网的中位数**，共 18 次有效测量。每次均重置显存峰值，确认场位于 CUDA 设备、两个半步图和材料索引生效。RSS 取另一次独立进程单测，避免预加载进程累计峰值混入各组。

| 精度 | 计算域 | ms/步 | 峰值分配显存 MiB | 峰值 RSS MiB | E/H 占用 MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 | 完整 | 0.5875 | 14.27 | 610.12 | 9.070 |
| FP32 | 半域 | 0.7448 | 7.48 | 610.31 | 4.570 |
| FP32 | 四分之一域 | 0.9402 | 4.09 | 610.46 | 2.333 |
| FP64 | 完整 | 0.7608 | 27.77 | 610.07 | 18.141 |
| FP64 | 半域 | 0.7782 | 14.53 | 610.50 | 9.141 |
| FP64 | 四分之一域 | 0.9957 | 7.95 | 610.63 | 4.666 |

CUDA 四分之一域的峰值分配显存下降约 71%，步进时间在 FP32 下增加 60.0%，FP64 下增加 30.9%。缩域仍需逐半步处理中心面和外端，线探测器还要按分量映射全域坐标。三种后端的半域与四分之一域均重建了与各自完整模型逐值一致的 E、H 和探测器历史。

```powershell
$backend = 'numpy'
$mirrorReference = Join-Path $reference "$backend-mirror.npz"
python benchmarks/mirror_domain.py --backend $backend --domain full --reference $mirrorReference
python benchmarks/mirror_domain.py --backend $backend --domain half --reference $mirrorReference
python benchmarks/mirror_domain.py --backend $backend --domain quarter --reference $mirrorReference
```

按同样顺序分别使用 `torch.cuda.float32` 和 `torch.cuda.float64`，每种精度生成自己的完整模型参考文件。脚本逐值核对第 100 步的 E、H 全场和线探测器两组 100 × 110 × 3 历史数据。

在 PowerShell 中按以下方式复测 CUDA 预加载计时。脚本先导入依赖，每轮新建网格并清理缓存。每次输出 JSON 的 `ms_per_step` 与 `peak_allocated_mib` 按后端和计算域各取三次中位数。独立进程峰值 RSS 使用上面的单进程命令，避免预加载进程的累计峰值影响比较。

```powershell
@'
import gc
from pathlib import Path
import runpy
import sys

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "benchmarks")]
import photfdtd
import torch

output = Path(sys.argv[1])
torch.cuda.init()
for repeat in range(3):
    for backend in ("torch.cuda.float64", "torch.cuda.float32"):
        for domain in ("full", "half", "quarter"):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            sys.argv = [
                "benchmarks/mirror_domain.py", "--backend", backend,
                "--domain", domain, "--reference", str(output / f"{backend}.npz"),
            ]
            runpy.run_path(sys.argv[0], run_name="__main__")
'@ | python - "$reference"
```

另对 33 × 32 × 1、32 × 33 × 1、33 × 32 × 15、32 × 33 × 14 四种网格，各取 x 对称、y 反对称及两种相反符号的双轴镜像，在 NumPy FP64 和 CUDA FP32、FP64 下共验证 48 组。第 10、32、65、95 步的完整场及 95 步线探测器历史相对参考模型的最大绝对差均为零。

### CUDA 镜像缩域的分项诊断

沿用 129 × 96 × 32 模型，在同一进程内交错改变精度、计算域和测量顺序。每个配置独立建网 7 次，每次用完整配置预热 4 步，再按下表保留相应功能。每列是 **96 步同步计时的 7 次中位数**，单位为 ms/步。共 210 次有效测量，计时区间内若触发保护暂停则重测。

| 精度 | 计算域 | Yee + PML | 加 PEC / 镜像 | 再加点源 | 再加线探测器，内存采样 | 全部功能，含 HDF5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 完整 | 0.15878 | 0.37734 | 0.50587 | 0.57015 | 0.62894 |
| FP32 | 半域 | 0.11291 | 0.39800 | 0.50687 | 0.70923 | 0.73747 |
| FP32 | 四分之一域 | 0.12483 | 0.52753 | 0.54512 | 0.78721 | 0.88951 |
| FP64 | 完整 | 0.35616 | 0.48175 | 0.72403 | 0.80165 | 0.82621 |
| FP64 | 半域 | 0.20429 | 0.42675 | 0.57712 | 0.75610 | 0.93291 |
| FP64 | 四分之一域 | 0.11195 | 0.55023 | 0.62460 | 0.89660 | 0.92726 |

FP64 四分之一域将 Yee 与 PML 更新从 0.3562 降至 0.1120 ms/步。加入 PEC 和镜像更新后，完整模型为 0.4818 ms/步，四分之一域为 0.5502 ms/步。线探测器的全域坐标映射也增加了缩域开销。首列移除了 PEC 和镜像约束，只用于诊断。各列为独立配置的累计耗时，中位数之差只能估算额外开销。

<details>
<summary>在仓库根目录用 PowerShell 复测 7 轮诊断</summary>

沿用第三轮环境变量，外部监控记录的暂停区间与计时区间重叠时，丢弃该次结果并补测。

```powershell
@'
import gc
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from photfdtd import Grid, fdtd

domains = [{}, {"x": 1}, {"x": 1, "y": -1}]
stages = ["yee", "boundary", "source", "sample", "h5"]


def measure(axes, stage):
    with TemporaryDirectory() as folder:
        model = Grid(
            129, 96, 32, grid_spacing=50e-9, folder=folder, set_PML=False,
            symmetry=axes, pec_axes=tuple(a for a in "xy" if a not in axes),
        )
        model.set_PML(pml_width=4)
        grid = model._grid
        grid.animate = False
        for x in ([53] if "x" in axes else [53, 75]):
            for y in ([39] if "y" in axes else [39, 56]):
                grid[x, y, 15] = fdtd.PointSource(
                    period=13, polarization="z", amplitude=1 if y == 39 else -1,
                    real_EH_unit=False,
                )
        model.set_detector(name="probe", x_start=10, x_end=120, y=57, z=15)
        grid.run(4, progress_bar=False)
        if stage not in ("sample", "h5"):
            grid.detectors.clear()
        if stage in ("yee", "boundary"):
            grid.sources.clear()
        if stage == "yee":
            del grid._symmetry

        torch.cuda.synchronize()
        start = perf_counter()
        if stage == "sample":
            for _ in range(96):
                grid.step()
        else:
            grid.run(96, progress_bar=False)
        torch.cuda.synchronize()
        return (perf_counter() - start) * 1000 / 96


samples = {}
for repeat in range(7):
    precisions = ("float64", "float32")
    for precision in (precisions if repeat % 2 == 0 else precisions[::-1]):
        fdtd.set_backend("torch.cuda." + precision)
        for i in range(3):
            domain = (repeat + i) % 3
            first = (repeat + i) % 5
            for stage in stages[first:] + stages[:first]:
                gc.collect()
                value = measure(domains[domain], stage)
                samples.setdefault((precision, domain, stage), []).append(value)

for key, values in sorted(samples.items()):
    print(key, median(values), values)
'@ | python -
```

</details>

## 第四轮实测（镜像边界、探测器和模式求解）

本轮以本地提交 `23b5fcf` 的源码快照为基线，使用与第三轮相同的硬件、精度和线程设置。所有测试串行执行。外部守护记录 Windows 可用物理内存，低于 1000 MiB 时暂停，超过 1150 MiB 后恢复。计时区间内若触发暂停则丢弃该次测量并补测。以下命令复现计算负载，运行时需另行监控资源。

### CUDA 镜像与全域坐标采样

沿用第三轮的 129 × 96 × 32 网格、点源、PEC 和 4 格 PML。完整、半域和四分之一域分别放置 4、2、1 个独立点源。线探测器横穿镜像面。每次建网后预热 4 步，测量随后 96 步，含探测器采样和 HDF5 写入。每个版本在独立进程预载 PyTorch，执行 3 轮，表中为中位数。显存使用 PyTorch 峰值分配量，统计至步进结束，在重建完整场之前取值。

| 精度 | 计算域 | 基线 → 本轮 ms/步 | 同域加速 | 峰值显存 MiB |
| --- | --- | ---: | ---: | ---: |
| FP32 | 完整 | 0.60006 → 0.35563 | 1.69× | 14.273 → 14.273 |
| FP32 | 半域 | 0.76862 → 0.35897 | 2.14× | 7.479 → 7.458 |
| FP32 | 四分之一域 | 0.93537 → 0.33969 | 2.75× | 4.093 → 4.069 |
| FP64 | 完整 | 0.75722 → 0.43379 | 1.75× | 27.767 → 27.767 |
| FP64 | 半域 | 0.91448 → 0.36045 | 2.54× | 14.535 → 14.514 |
| FP64 | 四分之一域 | 0.94380 → 0.34204 | 2.76× | 7.947 → 7.923 |

第 100 步的 E、H 完整场及两份 100 × 110 × 3 的探测器记录，在每种精度下均与基线完整模型逐值相等。本轮四分之一域与本轮完整模型相比，FP32、FP64 分别加速 1.05×、1.27×，峰值分配显存均降低约 71.5%。这两项缩域收益要求材料分布、源和端面满足对应镜像条件。

按第三轮分项诊断方法再次交错测量 7 轮，单位为 ms/步。第一列删除了镜像与 PEC，仅作性能诊断。各列是不同配置下的累计耗时。

| 精度 | 计算域 | Yee + PML | 加 PEC / 镜像 | 再加点源 | 再加线探测器，内存采样 | 全部功能，含 HDF5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 完整 | 0.13518 | 0.20078 | 0.27558 | 0.32570 | 0.43482 |
| FP32 | 半域 | 0.11986 | 0.18276 | 0.25095 | 0.33124 | 0.41384 |
| FP32 | 四分之一域 | 0.14752 | 0.21052 | 0.22582 | 0.34050 | 0.36834 |
| FP64 | 完整 | 0.36134 | 0.36401 | 0.37425 | 0.42683 | 0.44633 |
| FP64 | 半域 | 0.16769 | 0.18958 | 0.21228 | 0.29791 | 0.35119 |
| FP64 | 四分之一域 | 0.11480 | 0.20540 | 0.19217 | 0.29416 | 0.35386 |

FP64 四分之一域中，包含 PEC 与镜像的无源步进由第三轮的 0.55023 降至 0.20540 ms/步。带点源与内存采样的累计耗时从 0.89660 降至 0.29416 ms/步。不同精度下的同步、派发和写盘开销会随系统负载波动。

复测时先沿用第三轮 PowerShell 环境设置，将 `$previous` 改为以下版本。将第三轮预载代码替换成下方对照代码，在仓库根目录执行。第三轮分项诊断代码可直接复用。

```powershell
$previous = Join-Path $reference 'before'
git archive --format=zip --output="$reference/before.zip" 23b5fcf
Expand-Archive -LiteralPath "$reference/before.zip" -DestinationPath $previous
$env:PHOTFDTD_CUDA_MIRROR = '1'
$env:PHOTFDTD_CUDA_PML = '0'
python tests/test_cuda.py
$series = @'
import gc, runpy, sys
from pathlib import Path
import numpy as np

root, output = map(Path, sys.argv[1:3])
root = root.resolve()
sys.path.insert(0, str(root))
sys.path.insert(1, str(root / "benchmarks"))
import photfdtd, torch
assert Path(photfdtd.__file__).resolve().is_relative_to(root)
torch.cuda.init()
tag = "current" if root == Path.cwd() else "before"
for i in range(3):
    for dtype in ("torch.cuda.float64", "torch.cuda.float32"):
        for domain in ("full", "half", "quarter"):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            target = output / f"{tag}{dtype}.npz"
            sys.argv = ["benchmarks/mirror_domain.py", "--backend", dtype,
                        "--domain", domain, "--reference", str(target)]
            runpy.run_path(sys.argv[0], run_name="__main__")
            if tag == "current" and domain == "full":
                with np.load(output / f"before{dtype}.npz") as ref, np.load(target) as data:
                    for name in ref:
                        np.testing.assert_array_equal(data[name], ref[name])
'@
$series | python - "$previous" "$reference"
$series | python - "." "$reference"
```

### 无镜像的点源和线源

384 × 256 × 1 网格带 PML 及重叠材料。每轮预热 3 步，测量 5 组各 200 步的中位数，表中再取 3 轮的中位数。1003 步后 E、H 全场与同精度基线逐值相等。

| 精度 | 激励 | 基线 → 本轮 ms/步 | 加速 | 峰值显存 MiB |
| --- | --- | ---: | ---: | ---: |
| FP32 | 线源 | 0.23419 → 0.18897 | 1.24× | 2.962 → 2.956 |
| FP32 | 点源 | 0.16213 → 0.17665 | 0.92× | 2.955 → 2.955 |
| FP64 | 线源 | 0.21261 → 0.19119 | 1.11× | 5.715 → 5.709 |
| FP64 | 点源 | 0.17041 → 0.15378 | 1.11× | 5.709 → 5.709 |

FP32 点源在独立进程的三轮中变慢约 9%。为判断源本身的影响，在同一版本的 CUDA 求解器中仅切换新旧 `sources.py` 的点源和线源类，交错改变新旧顺序，分别运行 7 轮。FP32 点源从 0.15847 变为 0.15812 ms/步，未显示稳定收益。FP64 点源从 0.16832 降至 0.14601 ms/步，FP32 和 FP64 线源分别从 0.22399、0.20970 降至 0.17917、0.18202 ms/步。56 组结果与冻结基线的 E、H 全场逐值相等。

在上面的预载脚本中，`'@` 结束标记之前追加以下片段可复现无镜像源测试。复测时保留 `PHOTFDTD_CUDA_PML=0`。

```python
import fdtd_step
for _ in range(3):
    for dtype in ("torch.cuda.float64", "torch.cuda.float32"):
        for case in ("pml-line-2d", "pml-source-2d"):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            ref = output / f"{case}{dtype}.npz"
            sys.argv = ["fdtd_step.py", "--checkout", str(root), "--backend", dtype,
                        "--case", case, "--steps", "200",
                        "--save" if tag == "before" else "--compare", str(ref)]
            fdtd_step.main()
```

### PML 派发对照

`PHOTFDTD_CUDA_MIRROR=0` 关闭 CUDA 镜像边界和镜像采样融合。默认按面更新 PML。显式指定 `PHOTFDTD_CUDA_PML=fused` 可在支持的网格上使用融合核。注册顺序需为 x、y、z 轴，每轴先低端后高端，允许省略部分面。混合周期边界、乱序或同侧重复面使用分面路径。开启融合前建议按目标网格实测。

沿用第三轮 `cuda_layout.py` 的 `both` 算例。在同一进程交错测试分面和融合，各执行 3 轮，记录每轮 5 组 40 步中位数，再对三轮取中位数。每次独立建网，预热 8 步。两次半步图签名均验证了实际派发模式。各配置第 208 步 E、H 与同精度分面参考逐值相等。

| 精度 | 网格 | 分面 → 融合 ms/步 | 加速 |
| --- | --- | ---: | ---: |
| FP32 | 96 × 80 × 64 | 0.11242 → 0.12928 | 0.87× |
| FP32 | 160 × 144 × 128 | 1.19833 → 1.07162 | 1.12× |
| FP64 | 96 × 80 × 64 | 0.32119 → 0.46652 | 0.69× |
| FP64 | 160 × 144 × 128 | 2.42495 → 2.31140 | 1.05× |

下列命令在独立进程中分别检查数值和步进速度。三轮对照的派发顺序为分面先行、融合先行、分面先行。

```powershell
foreach ($precision in 'float32', 'float64') {
    foreach ($shape in '96 80 64', '160 144 128') {
        $dims = $shape.Split(' ')
        $path = Join-Path $reference "$precision-$shape"
        $env:PHOTFDTD_CUDA_PML = '0'
        python benchmarks/cuda_layout.py --case both --precision $precision --shape @dims --save $path
        $env:PHOTFDTD_CUDA_PML = 'fused'
        python benchmarks/cuda_layout.py --case both --precision $precision --shape @dims --compare $path
    }
}
$env:PHOTFDTD_CUDA_PML = '0'
```

### FDE 材料跃变与稀疏求解

沿用第三轮截面、两个本征对与六场重建。交叉耦合按介质差值组装，避免均匀区的舍入项引入额外非零元。对适用的 PML 系统使用 SuperLU 的 `MMD_AT_PLUS_A` 排序，检查未移位算子的相对残差。检查失败时回退至嵌套剖分。每项启动 3 个独立进程，分别取总耗时与峰值 RSS 中位数。计时从算子组装至六场重建，排除导入和参考文件读写。残差取两个模、三轮测量中的最大值，在 `23b5fcf` 的算子上计算。

| 截面 | 基线 → 本轮 ms | 加速 | 峰值 RSS MiB | 基线算子相对残差 |
| --- | ---: | ---: | ---: | ---: |
| 96 × 80，实数 | 107.8 → 76.0 | 1.42× | 138.91 → 130.44 | 8.66e-14 |
| 96 × 80，PML | 775.6 → 263.6 | 2.94× | 173.27 → 140.84 | 4.63e-14 |
| 128 × 112，实数 | 229.8 → 140.5 | 1.64× | 161.02 → 144.68 | 7.32e-14 |
| 128 × 112，PML | 1901.9 → 635.6 | 2.99× | 232.72 → 164.64 | 8.06e-14 |
| 192 × 160，10 nm 实数 | 356.4 → 341.4 | 1.04× | 184.13 → 184.33 | 4.39e-13 |
| 192 × 160，10 nm PML | 3897.8 → 2026.3 | 1.92× | 353.58 → 251.20 | 1.95e-13 |
| 240 × 176，10 nm PML | 5722.9 → 2601.9 | 2.20× | 452.00 → 296.41 | 2.10e-13 |
| 96 × 80，双边 PML | 843.1 → 338.9 | 2.49× | 172.21 → 143.31 | 6.07e-14 |
| 96 × 80，有损芯层 | 358.2 → 161.3 | 2.22× | 181.31 → 151.51 | 9.15e-14 |
| 175 × 111，条形波导 20 nm | 183.9 → 185.7 | 0.99× | 156.56 → 156.44 | 1.16e-13 |
| 350 × 222，条形波导 10 nm | 1072.6 → 1058.8 | 1.01× | 301.90 → 301.89 | 4.24e-13 |

11 组算例中，最大有效折射率绝对差不超过 3.82e-14。两个版本的算子元素最大绝对差不超过 1.82e-12。每个模的六个分量共用一个相位校正，最大单分量相对 L2 误差为 1.93e-7，出现在 240 × 176 的 PML 算例。细网格实数算例和条形波导两版算子相同，其小幅计时差异不足以说明稳定加速。

条形波导的计算窗口为 3500 × 2220 nm，芯层 500 × 220 nm，芯层与包层折射率分别为 3.476、1.444。波长为 1550 nm，无 PML。20 nm 网格计算得到的两模有效折射率为 2.45068008、1.77493896，10 nm 网格为 2.44671328、1.77144350。版本间比较使用相同网格。这里的误差检验衡量实现一致性，网格离散误差另需收敛分析。

```powershell
python tests/test_fde.py
$cases = @(
    '96real --shape 96 80', '96pml --shape 96 80 --pml',
    '128real --shape 128 112', '128pml --shape 128 112 --pml',
    'finereal --shape 192 160 --fine', 'finepml --shape 192 160 --fine --pml',
    'xl --shape 240 176 --fine --pml', 'asym --asymmetric', 'lossy --lossy',
    'strip20 --strip-step-nm 20', 'strip10 --strip-step-nm 10'
)
foreach ($case in $cases) {
    $name, $settings = $case.Split(' ')
    $path = Join-Path $reference $name
    python benchmarks/fde_modes.py --checkout $previous @settings --save $path
    1..2 | ForEach-Object {
        python benchmarks/fde_modes.py --checkout $previous @settings --compare $path
    }
    1..3 | ForEach-Object {
        python benchmarks/fde_modes.py @settings --compare $path
    }
}
```
