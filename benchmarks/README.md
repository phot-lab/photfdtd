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
