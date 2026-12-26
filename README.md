# Seven-stage adaptive grid scanning

Estimate a real or complex field from a subset of points on a two-dimensional grid. **Multi-KNN** and **Multi-RBF** use the spread of their predictions to help decide where to measure next. After stage 7, the program estimates the effective maximum spatial frequency, `f_max`, and can reuse the extra frequency measurements to refit the model.

- Open [the Jupyter notebook](scan_7stage_retrain.ipynb) to configure a scan, inspect maps and compare errors.
- Use [the Python script](scan_7stage_retrain.py) for repeatable command-line runs or import it into another program.

Both entry points can run the built-in examples without an instrument.

[Quick start](#quick-start) · [Scan settings](#choose-a-scan) · [Function IDs](#function-ids) · [Frequency and refitting](#frequency-estimation-and-refitting) · [Results](#read-the-results) · [Python API](#use-the-python-api) · [Device setup](#connect-a-measurement-device)

## Quick start

Use Python 3.10 or later. Open a terminal or Anaconda Prompt in the folder containing the program files.

```bash
python -m pip install numpy scipy matplotlib
python scan_7stage_retrain.py --shape 65 65 --no-plots --output demo
```

Open `demo/comparison.csv` for the two model results. The example also produces 14 stage records, five refit comparisons and two NPZ files. This small grid is an installation check. Use a larger grid to evaluate narrow defects.

### Run the notebook

```bash
python -m pip install jupyterlab
jupyter lab
```

Open `scan_7stage_retrain.ipynb`, edit the **first code cell**, then choose **Run All Cells**. The notebook contains its own implementation. Changes to the Python script do not automatically update notebook cells.

| Setting | Notebook example | Python script defaults |
|---|---|---|
| Function | 13 · Multiscale defects | 10 · Diagonal crack and pinholes |
| Model | Multi-KNN | Compare both models |
| Visit order | Concentric rings | Original order |
| Grid for the example above | 513 × 513 | 513 × 513 |
| Signal | Complex | Complex |

**Check `SCAN_MODE` before running.** The Windows notebook was saved in measurement-only mode (`2`). The Python script and the distributed validation example use `1`. The first code cell determines how the next notebook run behaves.

To display ground truth, predicted fields, absolute errors and RMSE for function 13, set these values in the first code cell.

```python
OPTION = 13
SCAN_MODE = 1
FUNCTION_MODES = {}
REGRESSION_MODEL = 1
VALUE_TYPE = "complex"
SCAN_ORDER = 1
PREDICT_K10 = True
SHOW_PLOTS = True
SHOW_ERROR_VS_SIGMA = True
```

**Notebook grid overrides.** Selecting the single ID `10` sets `GRID_SHAPE = (713, 713)`. Selecting `11` sets it to `(743, 743)`. Edit the corresponding conditional assignment to change that size. A list such as `[10, 11]` uses the shared grid. In the script, use `--shape NY NX` to set the grid explicitly.

## Choose a scan

| Setting | `0` | `1` | `2` |
|---|---|---|---|
| `SCAN_MODE` | Both modes where a reference exists | Validation | Measurement only |
| `REGRESSION_MODEL` | Compare both models | Multi-KNN | Multi-RBF |
| `CENTER_MODE` | Compare both methods | Batch | Adaptive |
| `THRESHOLD_POLICY` | Compare both policies | Fixed initial threshold | Dynamic threshold |
| `SCAN_ORDER` | Original order | Concentric rings | Spiral |

**Validation** uses the reference after acquisition and model selection. **Measurement only** reads selected points and produces predictions without requesting ground truth. Reference-based RMSE and error maps are unavailable in this mode. Initial cross-validation and errors at newly measured points can still guide the scan.

Use `FUNCTION_MODES = {2: 1, 10: 2}` to validate function 2 and run function 10 without a reference. These overrides take priority over `SCAN_MODE`. Clear them with `FUNCTION_MODES = {}` when switching all functions together.

### Function IDs

Set `OPTION` to one ID, a list such as `[2, 3, 4]`, or `"all"`. The legacy value `0` runs only functions 1–4. **`"all"` includes any registered instruments.**

| ID | Source | What to inspect |
|---:|---|---|
| 1 | Synthetic signal | Circular step, fringes, local defects and noise |
| 2 | Planar antenna array | Beam shape and sidelobes |
| 3 | Single dipole antenna | Spatial decay and curved phase |
| 4 | Rectangular aperture antenna | Diffraction and field minima |
| 5 | User-defined function | Linear example or a custom source |
| 6 | Two-plane-wave interference | Fringe spacing and contrast |
| 7 | Rectangular waveguide, TE₁₀ | Transverse field profile |
| 8 | Focused circular aperture | Narrow focal spot |
| 9 | Planar array with feed errors | Changes relative to function 2 |
| 10 | Diagonal crack and two pinholes | Small features missed by a coarse scan |
| 11 | Localized spatial chirp | Spatial frequency that varies across the field |
| 12 | Phase vortex pair | Phase wrapping near amplitude nulls |
| 13 | Multiscale defects | Peaks and depressions of different widths |

`VALUE_TYPE = "complex"` provides amplitude and phase. Use `"real"` for a single scalar. The electric-field examples use meters and V/m. Their real-valued output is the field magnitude.

### Command-line examples

Run Multi-RBF in measurement-only mode using a built-in source. Cubic interpolation uses the seven-stage measurements without extra frequency probes.

```bash
python scan_7stage_retrain.py --option 13 --scan-mode 2 --model 2 --shape 65 65 --fmax-mode 1 --no-compare-refit --no-plots --output pure
```

Compare both models on the same 513 × 513 input grid for function 10. Save figures and refit comparisons in a separate folder.

```bash
python scan_7stage_retrain.py --option 10 --scan-mode 1 --model 0 --shape 513 513 --fmax-mode 2 --fmax-refit 2 --compare-refit --plots --output crack
```

Run `python scan_7stage_retrain.py --help` for all flags. Choose a fresh output folder for each experiment you want to keep.

## How the scan selects points

1. **Stage 1** measures a coarse grid. With `PHASE_CORRECTION = 4`, the program selects a phase model from the initial complex readings. Options `0` through `3` select no correction, a plane wave, a spherical wave or a quadratic phase model.
2. **Stage 2** checks cell centers when `CENTER_CHECK = True`. Batch mode reads all centers. Adaptive mode starts with a pilot sample controlled by `PILOT_FRACTION` and uses the observed errors to decide which other centers to read.
3. **Stages 3–7** refine the scan using ensemble variance and local signal variation. `VAR_THRESHOLD = "auto"` calibrates the initial threshold for each model. The dynamic policy updates it using errors observed at newly measured points.

`ORDER_SCOPE = "all"` orders every batch. `"centers"` limits reordering to cell centers. `SHOW_ROUTE = True` compares paths over the same coordinates without taking new measurements. A time-varying signal can give different readings when the visit order changes.

### Reuse frequency order and final predictions in Hybrid

With `JOINT_CUBIC = "hybrid"`, the Python script and notebook enable `JOINT_REUSE = True` by default. Set it to `False` to run the original Hybrid. The two fixed cubic policies are unchanged.

Each scan sorts the radial frequencies once for its input grid. Every stage still computes the FFT, energy spectrum and frequency cutoff from its current field. Before replacing probe predictions with fresh readings for the spectrum, Hybrid saves those predictions. At termination it copies the last spectral field and restores the probe predictions if the fitted surface is unchanged. This keeps the spectral map and the uncorrected input prediction independent. The controller evaluates the target grid separately.

The [paired comparison](hybrid_reuse_report.md) covers both ensembles and both field types for cases 1–12. The [summary](hybrid_reuse_summary.csv) and [paired trials](hybrid_reuse_trials.csv) report times and errors on the input and target grids. To repeat the experiment, install `threadpoolctl` and run the following command.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python benchmark_hybrid_reuse.py --rounds 6 --csv rerun_reuse_trials.csv --summary rerun_reuse_summary.csv
```

The spline benchmarks below disable reuse for all three policies to preserve the original comparison.

### Compare all 12 cases on one OpenBLAS thread

The [full comparison](all_spline_report.md) covers real and complex data with both Multi-KNN and Multi-RBF. The [summary](all_spline_summary.csv) gives timing quartiles and NRMSE ranges. The [864 recorded scans](all_spline_trials.csv) include the stage histories. Each group of six rounds uses all six possible orders after one warm-up per policy. The [runner](benchmark_all_splines.py) uses `threadpoolctl` to check the OpenBLAS thread count for NumPy and SciPy.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python benchmark_all_splines.py --rounds 6 --csv rerun_trials.csv --summary rerun_summary.csv
```

### Compare cubic splines in Joint Scan

The Python script and the first notebook cell default to `JOINT_CUBIC = "hybrid"`. For cubic grid transfers and fits, stages 1–3 use `make_interp_spline` and stages 4–6 use `RectBivariateSpline`. Stage 2 reuses the pilot fit. A new fit at stage 7 uses `make_interp_spline`. A confirmation check always reuses the existing surface. Set `JOINT_CUBIC` to either implementation name to use it throughout the scan.

The rectangular spline fits the real and imaginary components separately and needs at least four nodes per axis. Short axes, higher degrees, mixed cubic/quintic refinement and Clough–Tocher interpolation retain their original implementations. In complex Case 5, stage 6 uses the selected cubic method to transfer values to the 321 × 321 grid. All three policies then use Clough–Tocher for prediction and final reconstruction.

#### Case 5 with Multi-RBF

Run the [comparison script](benchmark_case5_splines.py) in a fresh process for each thread count.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python benchmark_case5_splines.py --rounds 24 --csv case5_1.csv
OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 VECLIB_MAXIMUM_THREADS=16 python benchmark_case5_splines.py --rounds 24 --csv case5_16.csv
```

The [144 recorded trials](case5_hybrid_results.csv) used macOS 15.5 arm64, Python 3.12.7, NumPy 1.26.4 and SciPy 1.13.1. After two warm-up runs per method, we ran all six possible orders four times per thread setting. The table gives medians in milliseconds. Cubic time includes fitting, grid transfers and prediction. Scan time includes simulated acquisition, stage checks, spectral analysis and reconstruction through the target grid. It excludes reference evaluation, diagnostic refitting and plotting.

| OpenBLAS threads | Cubic policy | Cubic time (ms) | Scan time (ms) | Scan time Q1–Q3 (ms) |
|---:|---|---:|---:|---:|
| 1 | `make_interp_spline` | 27.59 | 313.20 | 311.88–314.72 |
| 1 | `RectBivariateSpline` | 26.32 | 310.62 | 309.86–313.13 |
| 1 | `hybrid` | 18.19 | 302.47 | 301.07–303.72 |
| 16 | `make_interp_spline` | 188.02 | 707.54 | 679.65–724.32 |
| 16 | `RectBivariateSpline` | 39.48 | 715.82 | 690.90–731.79 |
| 16 | `hybrid` | 178.85 | 731.04 | 700.00–743.97 |

With one thread the hybrid scan finished first in all 24 rounds. It reduced median cubic time by 34.1% and median scan time by 3.4% relative to `make_interp_spline`. At 16 threads the hybrid scan had a 3.3% longer median scan time than `make_interp_spline`, with overlapping interquartile ranges.

| Stage | Grid side | `make_interp_spline` (ms) | `RectBivariateSpline` (ms) | `hybrid` (ms) | Prediction NRMSE (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 0.90 | 4.23 | 0.89 | — |
| 2 | 9 | 0.93 | 4.09 | 0.93 | 14.948148 |
| 3 | 41 | 2.69 | 4.19 | 2.69 | 1.367112 |
| 4 | 81 | 5.57 | 4.79 | 4.73 | 0.015275 |
| 5 | 161 | 12.66 | 6.13 | 6.14 | 0.054497 |
| 6 | 321 | 4.73 | 2.67 | 2.71 | 0.042817 |

Stage times are medians for cubic work with one thread. All three methods gave the same prediction NRMSE to the precision shown. Every scan visited the same 3,308 positions in the same order and stopped at stage 6. The fitted surface had an NRMSE of 0.068535% on the 563 × 563 input grid and 0.062391% on the 282 × 282 target grid. The CSV also reports each stage's map error after inserting probe readings and the frequency estimate used by the controller.

The [earlier two-method results](case5_spline_results.csv) are available separately. Use `--pairs 20` to run just those two fixed policies.

## Frequency estimation and refitting

`FMAX_MODE` controls extra measurements. `FMAX_REFIT` controls how the regression model uses them. **To prevent extra instrument readings after stage 7, set `FMAX_MODE` to 0 or 1.** Turning off refitting alone still allows frequency probes.

| Value | `FMAX_MODE` | `FMAX_REFIT` |
|---:|---|---|
| 0 | Linear interpolation from existing readings | Keep the seven-stage model |
| 1 | Cubic interpolation from existing readings | Refit using all readings and the original model settings |
| 2 | Check cubic interpolation at new locations and refine if needed | Use an adaptive Multi-RBF refit when eligible, otherwise use option 1 |

With `FMAX_MODE = 2`, the program checks up to 128 new locations. A weighted relative error above 5% triggers further sampling in high-contrast regions and coverage gaps. The total number of probes per configuration, including the initial checks, cannot exceed the smallest of `FMAX_BUDGET` (2,048 by default), `ceil(0.01 × ny × nx)` and the remaining unmeasured points.

Multi-RBF uses multiple Gaussian widths when the check error exceeds 5% and the initial stride is at least 4. Multi-KNN uses the same refit for options 1 and 2. With no extra readings, the program skips refitting.

`COMPARE_REFIT = True` evaluates alternative fits on the same observations. It adds computation without additional instrument calls. Compare `fmax_refit` with `refit_kind` to see which option the program requested and which it applied. To evaluate only the selected fit, set `COMPARE_REFIT = False` and `REFIT_CSV_PATH = None`.

## Read the results

The command line writes to `results_retrain/` unless you specify `--output`. Notebook results remain in memory unless you set export paths. Use distinct filenames for the three CSV tables.

| Output | Notebook setting | Contents |
|---|---|---|
| `comparison.csv` | `CSV_PATH` | Selected result for each scan configuration |
| `stages.csv` | `STAGE_CSV_PATH` | New measurements, cumulative counts and thresholds by stage |
| `refit_comparison.csv` | `REFIT_CSV_PATH` | Paired refit results when comparisons are enabled |
| `data/*.npz` | `DATA_DIR` | Coordinates, measured mask, readings, predictions and reconstruction |
| `mode_checks.csv` | `mode_checks` in memory | Agreement between modes for the same function |
| PNG figures | `SHOW_PLOTS` | Paths, frequency diagnostics, field maps and available validation plots |

In the notebook, Section 3 contains the tables. Section 4 shows the final grid above the model's own `k=10` grid. Validation puts ground truth, prediction and absolute error side by side, with separate figures for amplitude and phase. Section 5 compares absolute error with ensemble spread at unmeasured points.

### Which numbers should I compare?

- **Across models**, use `common_*` columns. The first valid comparison grid for a function supplies the same physical coordinates to the other configurations. The `own_*` columns use each model's individual grid.
- **On the input grid**, use `final_*`. The refit table also reports `unmeasured_*` errors on locations the scan skipped. Different models may skip different points.
- **For prediction accuracy**, use `prediction`, the ensemble mean. The `reconstruction` array replaces predictions with readings at sampled locations.
- **For phase**, RMSE uses the shortest angular difference in radians and excludes zero-amplitude cases. Amplitude RMSE has the same units as the measured amplitude.
- **For runtime**, `compute_s` in the refit table includes the shared scan computation, the selected refit and the common-grid prediction. Acquisition, reference scoring and plotting are excluded. Adding all rows would count shared work more than once.

The frequency estimate uses a 2D Hann window and the radial FFT energy after mean removal. The default `ENERGY_FRACTION = 0.99` retains 99% of the non-DC energy. A constant field may have no usable `f_max`. Features missed by every probe can lead to underestimation.

For an axis of length `L`, the comparison grid has `ceil(2 × k × L × f_max) + 1` points including both endpoints. Here `k = 10` is the oversampling factor.

**Measurement avoidance (%) = 100 × (1 − measured points / reference grid points).** Include frequency probes in the measured count. Refitting alone leaves that count unchanged. Avoidance can be negative when the reference grid has fewer points than the scan measured.

### Worked example from function 13

A Multi-KNN validation run used 17,696 points from the seven stages and 128 frequency probes. The same 17,824 readings gave **93.23% avoidance** against the 513 × 513 final grid and **77.59%** against the 282 × 282 comparison grid. Only the denominator changed.

| Fit on the common k=10 grid | Training points | Amplitude RMSE | Phase RMSE (rad) |
|---|---:|---:|---:|
| Before refitting | 17,696 | 0.003851 | 0.029163 |
| After reusing the probes | 17,824 | 0.003679 | 0.027168 |

Both errors decreased in this example. Check the paired results for each signal because a refit can also increase error.

## Use the Python API

Importing the module does not start a scan. `run_configured()` uses the script's settings and accepts overrides for the current run.

```python
import scan_7stage_retrain as scan

report = scan.run_configured(
    option=10, shape=(65, 65), scan_mode=1, regression_model=0,
    fmax_mode=2, fmax_refit=2, compare_refit=True,
)
for row in report["refit_comparison"]:
    print(row["model"], row["applied"], row["common_avoidance_pct"],
          row["common_amplitude_rmse"], row["common_phase_rmse_rad"])
```

After the function 13 notebook validation example, inspect the stored results without another scan.

```python
r = get_result(13, mode=1, model=1)
print(r["n_fit"], r["n_fmax_extra"], r["n_train_final"])
print(format_fmax_stats(r))
show_error_vs_sigma(number=13, model=1)
```

## Connect a measurement device

Start with one device and one model. Set `OPTION = 101`, `SCAN_MODE = 2`, `FUNCTION_MODES = {}`, `REGRESSION_MODEL = 2`, `VALUE_TYPE = "complex"` and `FMAX_MODE = 1` in the notebook. Check the scan ranges and coordinate units before enabling hardware.

Define your instrument's `read_xy(x, y)` callback first. In the registration cell, add this line **after** `FUNCTIONS = {}`.

```python
FUNCTIONS[101] = {"name": "Probe A", "measure": read_xy}
```

The callback receives physical coordinates in `(x, y)` order and returns one finite scalar. The grid shape uses `(ny, nx)` order. For amplitude and phase in radians, return `amplitude * np.exp(1j * phase_rad)`. Convert degrees with `np.deg2rad`.

Register hardware under `"measure"`. A bare callable represents a simulation and may be evaluated over the entire grid. To validate against an independent reference, add `"truth": reference_xy` to the same dictionary. Within a run, the program reuses readings for the same function ID and coordinate. Run separate scans if the field changes over time.

## Troubleshooting

- **Missing RMSE or error plots.** Check `SCAN_MODE = 1`, the function's reference, and any `FUNCTION_MODES` override. Enable `PREDICT_K10`, `SHOW_PLOTS` and `SHOW_ERROR_VS_SIGMA`, then rerun the notebook from the top.
- **No new frequency readings.** Check `FMAX_MODE`, `FMAX_BUDGET` and the number of unmeasured locations. A low check error stops further refinement.
- **Missing packages in Jupyter.** Run `%pip install numpy scipy matplotlib` in the active kernel, restart it and rerun all cells.
- **High memory use.** Select one function and one model first. Reduce the input grid and set `SHOW_PLOTS = False` while checking the configuration.
