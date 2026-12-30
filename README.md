# PhotFDTD / PyPhotPassive

PhotFDTD is a Python electromagnetic solver for passive photonic devices. It combines two- and three-dimensional finite-difference time-domain (FDTD) simulation with finite-difference eigenmode (FDE) analysis. The same local workbench can import a GDSII layout, compute a device scattering matrix and export it to Ansys Lumerical INTERCONNECT.

[中文使用指南与 Python 教程](README.zh-CN.md) · [Device examples](examples/workbench/README.md) · [Benchmark methods and results](benchmarks/README.md)

[![Workbench model of a 3D silicon racetrack resonator with two bus waveguides, a mode source and field detectors](docs/images/workbench-model.png)](docs/images/workbench-model.png)

*Silicon racetrack resonator with two bus waveguides on a uniform 40 nm grid.*

## Models and analysis

- Model waveguides, tapers, splitters, directional couplers, Mach–Zehnder interferometers, ring resonators, fibers and thin films. Inspect transverse eigenmodes, effective indices, time-domain fields and detector spectra. [Examples](examples/workbench/README.md) · [Mode validation](benchmarks/MODES.md)
- Run on CPU with NumPy or on a CUDA GPU with PyTorch. Local mesh refinement, dielectric-interface averaging and mirror symmetry are available for supported model classes. [Mesh options](examples/workbench/VARIABLE_MESH.md) · [Interface models](examples/workbench/CONFORMAL.md) · [Symmetry tests](benchmarks/GUI_SYMMETRY.md)
- Compute complex S-parameters by exciting each input separately. The workbench supports 2–8 ports, one guided mode per port, on lossless uniform-grid models with straight X-directed leads. Planar models use line ports and 3D models use vector modes on cross sections. [Planar port tutorial](examples/workbench/SMATRIX.md) · [3D port checks](benchmarks/smatrix3d_check.py)

## Quick start

Clone the repository, install the workbench and start the local server. The reported benchmarks used Python 3.11. The workbench includes KLayout for GDSII and psutil for memory monitoring.

```sh
git clone https://github.com/phot-lab/photfdtd.git
cd photfdtd
python -m pip install ".[gui]"
python -m photfdtd.gui
```

Open the [local workbench](http://127.0.0.1:8765/). For a CPU-only Python workflow, install the base package with `python -m pip install .`. For GPU runs, install a CUDA-enabled PyTorch build compatible with the host. [PyTorch installation](https://pytorch.org/get-started/locally/)

### Measure a Y splitter

1. In **Examples**, open the 2D **Y-splitter** at 1550 nm. Under **Recording**, select **Configure S-matrix**, then **Gaussian pulse**. Set the band to 1500–1600 nm with 101 frequency samples.
2. Inspect the suggested input and two output reference planes. Each aperture should span one straight lead and include cladding on both sides. Select **Check settings**, then **Run port sweep**. Three independent excitations supply the three columns of the matrix.
3. In **Results**, select `S21` and `S31`. Their squared magnitudes give the fractions of input-mode power delivered to the two output modes. On the 30 nm grid, the 3,892-step reference run delivered 49.615% to each arm at 1550.39 nm. Check the time-window diagnostic before interpreting phase or group delay. [Port settings and convergence](examples/workbench/SMATRIX.md)

[![XY map of the in-plane electric field Ey propagating through a planar Y splitter](docs/images/workbench-field.png)](docs/images/workbench-field.png)

*Instantaneous Eᵧ in the 2D effective-index Y splitter at 169.14 fs, shown in simulation units on an asinh color scale. Modal projections supply the output power fractions.*

## Layout and circuit exchange

**GDSII.** Select the top cell and map each layer/datatype pair to a material or mark it to skip. Set an effective index in 2D, or a refractive index, base height and thickness in 3D. Export the XY mask for layout exchange or a Z-indexed material slice to inspect the solver grid. Independent gdstk readback found a polygon XOR area of 0 µm² on each of four tested layers after a hierarchical fixture was flattened and re-exported. [GDSII workflow and Python API](examples/workbench/GDS.md) · [Geometry checks](benchmarks/GDS_INTEROP.md)

[![GDSII import dialog showing the multimode interferometer outline and layer mapping](docs/images/workbench-gds.png)](docs/images/workbench-gds.png)

*XY layout of a 1 × 2 multimode interferometer. The 12.32 × 2.44 µm outline uses layer/datatype 1/0 and a 1 nm database unit.*

**Lumerical INTERCONNECT.** Export the optical N-port `.dat` from the completed sweep, load it into an **Optical N Port S-Parameter** element and connect ports by name. In INTERCONNECT 2026 R1, an Optical Network Analyzer reproduced the two exported Y-splitter transmissions from port 1 across 101 frequencies with a maximum complex-amplitude difference of 4.54 × 10⁻¹³. This measures transfer of the computed data between tools. CSV and NPZ exports support analysis in Python. [Readback protocol and results](benchmarks/INTERCONNECT_VALIDATION.md)

[![Port-one Y-splitter power spectra from PhotFDTD and Lumerical INTERCONNECT for the two output guides](docs/images/interconnect-readback.png)](docs/images/interconnect-readback.png)

*Exported and measured modal power fractions, |S₂₁|² and |S₃₁|², at 101 frequencies per channel.*

## Measured performance

The following comparison used the same RTX 4060 Laptop GPU, a 96 × 80 × 64 vacuum grid at 50 nm spacing, six PML layers per face and the same 1550 nm point pulse. Values are medians from three independent processes per configuration. Each run used three warm-up steps and 256 measured steps.

| Measurement | FP32 | FP64 |
| --- | ---: | ---: |
| Python `fdtd` 0.3.5 (ms/step) | 8.395 | 8.859 |
| PhotFDTD (ms/step) | 0.191 | 0.479 |
| `fdtd` import to final step (s) | 5.51 | 6.01 |
| PhotFDTD import to final step (s) | 4.22 | 4.05 |
| Final E-field relative L₂ error vs. `fdtd` | 8.69 × 10⁻⁶ | 2.27 × 10⁻¹⁴ |

A 200³ FP32 test with overlapping dielectric blocks and eight PML layers per face took 2.0492 ms/step (3,904 million cell updates/s), with 232.71 MiB peak CUDA allocation. A 300³ silicon strip waveguide took 6.680 ms/step with 684.3 MiB peak allocation. [200³ measurements](benchmarks/cuda_material_evidence.json) · [Benchmark methods](benchmarks/README.md)

The same GPU also ran a vacuum point-source workload in Lumerical FDTD 2026 R1. Times below cover the GPU solve. Grid and step counts matched. Source normalization, PML coefficients and Lumerical’s internal precision were uncontrolled, so this comparison measures runtime only. [Cross-solver protocol](benchmarks/README.md) · [Python comparison script](benchmarks/fdtd_compare.py)

| GPU solver | 100 × 84 × 68, 1,024 steps | 132³, 512 steps |
| --- | ---: | ---: |
| PhotFDTD FP32 (s) | 0.683 | 0.508 |
| PhotFDTD FP64 (s) | 0.518 | 1.084 |
| Lumerical FDTD (s) | 0.245 | 0.599–1.238 |

Times are medians of three runs except for Lumerical on the 132³ grid, where the range covers two valid runs.

## Credits and license

PhotFDTD builds on Floris Laporte’s FDTD implementation and Philip Main’s eigenmode solver. PhotLab lists Tao Jia, LI yang, Chunyu Li and Zhenjie Wei as package authors. The software is distributed under the MIT License. [fdtd](https://github.com/flaport/fdtd) · [philsol](https://github.com/philmain28/philsol) · [License](LICENSE)
