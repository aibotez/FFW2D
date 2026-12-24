# 2D Fast Full-Wave Code

Based on the finite-difference time-domain method: FFW2D (v1.0.0) is a 2D full-wave FDTD code that simulates microwave propagation, reflection, absorption and reception in the poloidal (R, Z) cross-section of a tokamak plasma.

## Features

- **Two wave polarizations**: O-mode (`mode = O`) and X-mode (`mode = X`).
- **EFIT equilibrium**: reads a G-file to obtain the magnetic axis, flux surfaces, normalized flux radius `rho` and magnetic field profile; `R0`, `Bt0` and `a` can override the G-file values. Density is mapped from a 1D profile n_e(rho) onto the simulation grid, with a configurable metal wall / limiter (`R_metal`) and PML absorbing boundaries.
- **Antenna modelling**: tilted horn launcher (`antenna_launch_*`) and up to `rx_num` receiver horns (`antenna_rx_*`), with configurable position, tilt, horn length and flare angle; metal boundaries and source/receiver indices are generated automatically.
- **Turbulence modes**:
  - `turb_mode = 1` (slice mode): independent time slices with analytical density perturbations (Gaussian radial envelope, poloidal mode number m, radial wavenumber k_r, frequency, amplitude); `turb_slice` slices per period over `turb_period` periods.
  - `turb_mode = 2` (slice mode): independent time slices whose 2D density fields are read from user-supplied files (`slice_file_ne2d`, `slice_file_R`, `slice_file_Z`).
  - `turb_mode = 0` (continuous mode): a single continuous time-marching run; with `output_interval > 0` it also writes 2D field/density snapshots.
  - Optional random background turbulence (`turb_rand = 1`) added on top of the analytical components.
- **Source**: fixed frequency (`sweep = 0`) or linear frequency chirp from `f_start` to `f_end` over `T_sweep` (`sweep = 1`), with optional vacuum calibration (`VacuumCalibration = 1`) that removes the plasma during a sweep.
- **Collision frequency**: constant value (`vc_mode = 0`, `vc_constant`) or built-in `5e6 s^-1`.
- **Parallelism and precision**: Kokkos backend for CPU (OpenMP) and GPU (CUDA); MPI distributes slices across ranks (`mpirun -np N ffw2d`), one GPU per rank. Floating-point precision is selected at compile time in `PrecisionTypes.hpp` (`Real` = FP16 by default; FP32/FP64 alternatives, `Real_big` for accumulations).
- **Batch parameter sweeps**: `ffw2d_run` creates one directory per parameter value, distributes runs across a GPU list and writes an aggregated log.
- **Post-processing**: plotting tools (`plt`, `pltslice`, `plttj`) that read result files directly from the current working directory; IQ demodulation of received fields for amplitude/phase fluctuation analysis.

![697](img/Figure_1_rand_tur.png)

## Repository Layout

| Path | Description |
| --- | --- |
| `main.cpp` | Entry point: MPI init, GPU binding, Kokkos init, input parsing, slice distribution, `Basic_Par.dat` output. |
| `SliceSimulator.hpp` | Per-slice pipeline: grid, gfile/density loading, metal wall, turbulence, FDTD stepping, IQ demodulation, output files. |
| `OMode_Core.hpp`, `XMode_Core.hpp` | O-mode and X-mode FDTD update kernels. |
| `AntGeo.hpp` | Launcher/receiver horn geometry, metal masks, source/receiver indices. |
| `readGfile.hpp` | EFIT G-file parsing and rho/density mapping. |
| `utils.hpp` | `InputParameters`, input file parser, 1D/2D data loading. |
| `PrecisionTypes.hpp` | `Real` / `Real_big` precision aliases (FP16 default). |
| `data_saver.hpp`, `data_saver_real.hpp` | Text output (1D/2D) and HDF5 time-evolution output. |
| `ffw2d_input.dat` | Annotated example input configuration. |
| `doc/` | Chinese user guide (`FFW2D_User_Guide_CN.pdf` / `.html`). |
| `exe/` | Deployment binaries and helper tools (`ffw2d_run`, `runs-slice.py`). |
| `plt/` | Plotting tools (`plt`, `pltslice`, `plttj` and their `.py` scripts). |
| `test/` | Minimal test case: input file, G-file and density profile. |

## Build and Compilation

### Prerequisites

- CMake (>= 3.16)
- C++ compiler with C++20 support (GCC 13 recommended)
- Kokkos (>= 5.1)
- HDF5 (C interface)
- MPI (OpenMPI recommended; CMake links MPI unconditionally, `USE_MPI=ON` enables the `mpicxx`/`mpicc` toolchain and MPI runtime path)
- CUDA Toolkit (only for GPU builds, with an NVIDIA Kokkos build)

### Compilation steps

```bash
git clone git@github.com:aibotez/FFW2D.git
cd FFW2D
mkdir -p build && cd build

# CPU (OpenMP)
cmake .. -DUSE_GPU=OFF -DUSE_MPI=OFF -DKokkos_ROOT=/path/to/kokkos

# CPU + MPI
cmake .. -DUSE_GPU=OFF -DUSE_MPI=ON -DKokkos_ROOT=/path/to/kokkos

# GPU (CUDA)
cmake .. -DUSE_GPU=ON -DUSE_MPI=ON -DKokkos_ROOT=/path/to/kokkos-gpu

cmake --build . -j
```

The executable `ffw2d` is generated in the `build` directory. Linux/WSL and Windows are both supported in `CMakeLists.txt` (Windows uses static HDF5/OpenMP linking). The `make` script at the repository root is the build helper used on the development server (loads GCC/MPI/HDF5/Kokkos modules and builds the GPU version).

To change floating-point precision, edit `PrecisionTypes.hpp` and rebuild:
`Real = Kokkos::Experimental::half_t` (FP16, default), `float` (FP32) or `double` (FP64).

## Running

Prepare a working directory containing the input file, the G-file and the density profile (see `test/` for a minimal example), then run:

```bash
./ffw2d                      # reads ffw2d_input.dat in the current directory
./ffw2d /path/to/my_input.dat
```

The program prints grid information (`nx`, `ny`, `dx`, `dt`), slice time offsets, progress every 20000 steps and per-slice completion.

Multi-GPU / MPI (one rank per GPU, slices distributed round-robin by rank):

```bash
mpirun -np 2 ./ffw2d
CUDA_VISIBLE_DEVICES=2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID mpirun -np 2 ./ffw2d
```

The total number of slices should be at least the number of MPI ranks; continuous mode (`turb_mode = 0`) has a single slice so MPI brings no benefit.

### Batch parameter sweeps

`exe/run/ffw2d_run.py` (installed as `ffw2d_run`) uses the current input file as a template, creates one sub-directory per parameter value, copies referenced files, edits the parameter and queues runs across the given GPUs:

```bash
ffw2d_run --gpus 0,1 --param turb_m_mode --values 16:2:18
ffw2d_run --gpus 0,1 --param turb_delta_ne --values 0.005:0.02:0.005
ffw2d_run --gpus 0,1 --runs 2
```

Common options: `--param` / `--values` (lists or ranges `start:step:end`), `--runs N`, `--jobs N`, `--omp-threads N`, `--files ...` (extra files/globs to copy), `--input NAME`, `--command CMD` (e.g. `"mpirun -np 2 ffw2d"`), `--log NAME`, `--dry-run`. A summary log is appended to `ffw2d_run.log`.

## Input Parameters

All parameters are set in `ffw2d_input.dat`; each entry is documented inline. Sections:

1. Wave polarization mode (`mode = O` / `X`)
2. Equilibrium and density profile (`gfile_path`, `density_prof_path`, optional `R0`, `Bt0`, `a`)
3. Numerical grid and time stepping (`nsteps`, `R_min/max`, `Z_min/max`, `xy_div`, `dtfactor`, `R_metal`)
4. Microwave source (`freq_hz`, `sweep`, `VacuumCalibration`, `f_start`, `f_end`, `T_sweep`)
5. Collision frequency (`vc_mode`, `vc_constant`)
6. Turbulence (`turb_mode`, `turb_slice`, `turb_period`, `turb_num`, per-component lists `turb_fre`, `turb_m_mode`, `turb_rho_c`, `turb_delta_r`, `turb_delta_ne`, random background `turb_rand*`, and external slice inputs `slice_file_*`)
7. Launching antenna (`antenna_launch_*`, horn length/angle)
8. Receiving antennas (`rx_num`, `antenna_rx_R/Z/angle`, horn length/angle)
9. Output and PML boundary (`output_interval`, `pml_cells`)

## Output Files

Shared field files are written only by the slice with start time 0 (slice 0); every slice writes its own IQ files.

| File | Dimensions / Units | Meaning |
| --- | --- | --- |
| `Basic_Par.dat` | 4 values | `[freq_hz, total_slices, nsteps, rx_num]` |
| `gr.dat` | 8 values | `[Rmin, Rmaxis, Rcenter, Bcenter, (npml+3)*dx, f_start, f_end, T_sweep]` |
| `time.dat` | `nsteps`, ns | Physical time of each step (slice 0 only) |
| `time_slice.dat` | `total_slices`, s | Start time of each slice |
| `IQ_Isig_<i>.dat`, `IQ_Qsig_<i>.dat` | `rx_num x nsteps` | Unfiltered I/Q signals from mixing received E with the source phase for slice i. Written without suffix in continuous/`sweep=1` runs, and as `*_vacuum.dat` when `VacuumCalibration=1`. Low-pass filtering is needed during post-processing. |
| `receive_E.dat` | `rx_num x nsteps` | Raw received electric field time series (slice 0) |
| `Edis.dat` | `nx x ny` | 2D `E_y` field at the last step (slice 0) |
| `Exdis.dat`, `Eydis.dat`, `Hzdis.dat` | `nx x ny` | X-mode 2D fields (slice 0) |
| `Hxdis.dat`, `Hydis.dat` | `nx x ny` | O-mode 2D fields (slice 0) |
| `ne_2d.dat`, `ne_2d_0.dat` | `nx x ny`, m^-3 | Density with turbulence and background density (slice 0; omitted in vacuum-calibration sweeps) |
| `rho_2d.dat` | `nx x ny` | Normalized flux radius rho |
| `R.dat`, `Z.dat` | `nx`, `ny`, m | Grid coordinates |
| `antenna_geo.dat` | `nx x ny` | Metal mask (1 = metal/horn boundary, 0 = plasma/vacuum) |
| `ffw2d_evolution.h5` | HDF5 | Time evolution of `Edis` and `ne_2d` when `output_interval > 0` in continuous mode (`turb_mode = 0`) |
| `evo.dat` | 2 integers | `[output_interval, nsteps]` |

## Plotting

The `plt/` directory contains the current plotting scripts and bash wrappers. All scripts read data files by relative path from the current working directory, so they can be run in any result directory without copying them:

```bash
# executable wrappers (need FFW2D_ROOT pointing to this repository)
export FFW2D_ROOT=/path/to/FFW2D
$FFW2D_ROOT/plt/plt            # continuous / sweep run (IQ_Isig.dat)
$FFW2D_ROOT/plt/plt 0          # slice mode: use IQ of slice 0
$FFW2D_ROOT/plt/plt 3          # slice mode: use IQ of slice 3 (2D fields are from slice 0)
$FFW2D_ROOT/plt/plt -1         # vacuum calibration: IQ_Isig_vacuum.dat
$FFW2D_ROOT/plt/pltslice       # all slices: amplitude/phase vs time + spectra
$FFW2D_ROOT/plt/plttj          # sigma_A / sigma_phase / sigma_E vs k_theta (reads res-m=*.dat)
```

Or run the Python scripts directly: `python /path/to/FFW2D/plt/plt.py 0`.

- `plt`: overview plots (2D density / fluctuation / E field with rho and antenna contours; midplane ne(R) and E-field envelope; raw received E, IQ FFTs, IQ phase and amplitude vs time) and per-channel statistics `sigma_A`, `sigma_phase`, `sigma_E`.
- `pltslice`: reads `Basic_Par.dat`, `time_slice.dat`, `time.dat` and all slice IQ files; plots phase and amplitude vs slice time and their FFTs.
- `plttj`: plots fluctuation metrics (`sigma_A`, `sigma_phase`, `sigma_E`, `mean_A`) against `k_theta` from `res-m=<m>.dat` files (produced by `exe/ffw2d16_gpu/runs-slice.py`).
- Dependencies: `numpy`, `matplotlib`, `scipy`. On headless servers, set `MPLBACKEND=Agg` and replace `plt.show()` with `plt.savefig(...)`, or use `ssh -X`.
- The repository root still contains earlier standalone scripts (`plt.py`, `pltslice.py`, `pltani.py`, `pltsweep.py`, `plt.m`); `plt/` holds the up-to-date versions.

## Documentation

See `doc/FFW2D_User_Guide_CN.pdf` (or `.html`) for the detailed Chinese user guide: input parameter reference, output file details, plotting, MPI/sweep workflows and code structure.
