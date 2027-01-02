# Seven-stage adaptive grid scanning

Estimate a real or complex field from a subset of points on a two-dimensional grid. **Multi-KNN** and **Multi-RBF** use the spread of their predictions to help decide where to measure next. The joint controller estimates the effective maximum spatial frequency, `f_max`, at each stage and stops after at most seven stages.

- Open [the Jupyter notebook](scan_7stage_retrain.ipynb) to configure a scan, inspect maps and compare errors.
- Use [the Python script](scan_7stage_retrain.py) for repeatable command-line runs or import it into another program.

Both entry points can run the built-in examples without an instrument.

[Quick start](#quick-start) · [Scan settings](#choose-a-scan) · [Noise-dependent smoothing](#noise-dependent-smoothing-and-stopping) · [Grid and spline stability](#smoothing-grid-and-spline-stability) · [Stage 3 grid](#adaptive-stage-3-grid) · [Signal review](#automatic-signal-review) · [Optimized tolerances](#optimized-stage-tolerances) · [Function IDs](#function-ids) · [Benchmarks](#reproduce-the-paper-benchmarks) · [Budget control](#budget-control-over-48-scans) · [QR repeatability](#qr-repeatability-over-48-scans) · [Frequency and refitting](#frequency-estimation-and-refitting) · [Results](#read-the-results) · [Stage changes](#optional-image-changes-between-stages) · [Python API](#use-the-python-api) · [Device setup](#connect-a-measurement-device)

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
| Function | 5 · Multiscale defects | 2 · Diagonal crack and pinholes |
| Model | Multi-KNN | Compare both models |
| Visit order | Concentric rings | Original order |
| Default complex grid | 563 × 563 | 1359 × 1359 |
| Signal | Complex | Complex |
| Cumulative measurement cap (`BUDGET_CONTROL`) | `True` | `True` |
| Joint Scan stopping rule (`JOINT_STOPPING`) | `"low_noise_only"` | `"low_noise_only"` |
| Check the next grid at each stage from Stage 3 (`ADAPTIVE_STAGE3_GRID`) | `False` | `False` |
| Signal routing (`SIGNAL_MODE`) | `"legacy"` | `"legacy"` |
| Estimated noise cutoff (real / complex) | 0.40% / 0.50% | 0.40% / 0.50% |
| Image changes (`DETAIL_ANALYSIS`) | `False` | `False` |

**Check `SCAN_MODE` before running.** The notebook and the script default to validation (`1`). The first code cell determines how the next notebook run behaves.

To display ground truth, predicted fields, absolute errors and RMSE for function 5, set these values in the first code cell.

```python
OPTION = 5
SCAN_MODE = 1
FUNCTION_MODES = {}
REGRESSION_MODEL = 1
VALUE_TYPE = "complex"
SCAN_ORDER = 1
PREDICT_K10 = True
SHOW_PLOTS = True
DETAIL_ANALYSIS = False
SHOW_ERROR_VS_SIGMA = True
```

**Grid size.** Both entry points use `GRID_SHAPE = "k20"` for a case-specific grid. Use a pair of dimensions in the notebook or `--shape NY NX` in the script to override it.

### Physical coordinates and the regression grid

Set `X_RANGE` and `Y_RANGE` to increasing endpoint pairs in the same length units. The default `REGRESSION_SCALING = "isotropic"` preserves the physical aspect ratio in both models during training, inference and refitting. The CLI accepts --x-range X0 X1, --y-range Y0 Y1 and --f-prior F. For a shifted or rectangular scan in Python, the following example uses an input pitch of 0.01 m on both axes.

~~~python
import scan_7stage_retrain as scan

report = scan.run_configured(
    option=9, value_type="complex", regression_model=2, scan_mode=1,
    x_range=(-0.5, 1.5), y_range=(0.0, 1.0), f_prior=2.5,
    shape="k20", compare_refit=False, verbose=False,
)
result = next(scan.iter_scans(report["experiments"]))[-1]
print(result["grid"].shape)                 # (101, 201) in (ny, nx) order
print(result["prediction_grid_k10"].shape)
~~~

With automatic sizing, the number of **intervals** scales with each physical length. F_PRIOR is in cycles per unit length. When it is unset, the reference count for each field type supplies a rate of K20_SIDES minus one interval per reference unit. Either way the endpoints are included.

$$
n_i^{\mathrm{in}}=1+\lceil 40 f_{\mathrm{prior}} L_i \rceil,\qquad
n_i^{\mathrm{out}}=1+\lceil 20 \widehat f_{\max} L_i \rceil.
$$

The input has at least three nodes per axis. Use a fixed (ny, nx) to override automatic input sizing. Joint Scan requires at least 41 nodes per axis. With `BUDGET_CONTROL = True`, it also requires an initial allowance of at least 600 readings. If these conditions fail, the regular scan can select the earlier controller and the dedicated Joint Scan benchmark reports an error. Use `input_grid` to check the shape before a large run. If length units change, convert the prior frequency to the reciprocal units. For example, 2.5 cycles/m is 0.0025 cycles/mm. The built-in electric fields always use metres.

- Cases 1–5 define patterns relative to the scan window. Cases 6–12 and instrument callbacks use physical coordinates. Moving the observation window changes the measured antenna field. To express the same scene relative to a new origin, translate the source centres and any explicit scan centre by the same offset.
- `ScanGrid.to_unit(x, y)` and `ScanGrid.from_unit(u, v)` map between physical and fractional coordinates. `ScanGrid.unit_rc` maps indices to (v, u). Joint Scan uses these fractional coordinates for interpolation. The regressors use the transform selected below.
- The phase reference retains physical aspect ratio. Probe routing and nearest-sample coverage distances remain in physical coordinates. The 2D FFT uses the measured spacings dx and dy. Fourth-derivative scores account for both spacings before percentile normalization. The joint controller uses local differences from a smoothed field for refinement. The fourth derivative is a diagnostic in this controller.
- The rectangular pilot respects `INITIAL_LIMIT`. Local refinement starts with a grid proportional to the physical spans. With the cap enabled, it reserves at least 40% of the remaining allowance for later checks and refinement. Each axis can stop growing independently at its available resolution. The smoothing grid and Fourier basis also follow the two spans.
- Physical axes, (x, y) readings, unit-square coordinates (coords_uv), array indices (coords), and the output axes x_k10 and y_k10 are saved in the NPZ files when available. Image axes use the specified physical limits and equal length scales even when the array has a different aspect ratio. The first row is at the minimum y coordinate, at the top of the image.
- The joint, noise and comparison benchmarks inherit the configured physical ranges. Run with the default unit square and F_PRIOR unset to reproduce the paper's geometry. A successful error check on held-out measurements does not guarantee a particular full-grid NRMSE.

### Choosing a coordinate transform for Multi-KNN and Multi-RBF

Set `REGRESSION_SCALING` in the first notebook cell or at the top of the Python file. An explicit `regression_scaling` argument to `run_configured` overrides it for one run. The two models use the same rule on their respective training points.

| Setting | Regression coordinates | Distance convention |
|---|---|---|
| `"isotropic"` (default) | $((x-x_0)/L,(y-y_0)/L)$ with $L=\max(L_x,L_y)$ | Equal physical distances count equally. Use common length units. |
| `"standard"` | $((x-\mu_x)/\sigma_x,(y-\mu_y)/\sigma_y)$ | One population standard deviation of the training locations on either axis counts equally. |
| `"minmax"` | $((x-x_0)/L_x,(y-y_0)/L_y)$ | Equal fractions of each axis count equally. The bounds are known before acquisition. |

The default translates the lower corner to the origin and divides both axes by the longer side. A one-unit step in either direction has the same length in the model. Square fields retain the original Min–Max coordinates. To reproduce earlier rectangular runs with independent axis scaling, select `"minmax"`.

For a physical 16 by 9 field, isotropic scaling maps the two spans to 1 and 0.5625. For 4 by 6, they become 2/3 and 1. All three settings retain the physical scan window and image aspect ratio. Use the physical lengths in `X_RANGE` and `Y_RANGE`. A display aspect ratio alone does not specify the physical field of view.

With `standard`, each fit uses only its training positions. Each cross-validation fold and refit estimates its own transform. Prediction reuses that transform, including on the k=10 grid. A constant training axis uses a scale of 1. Uniform coverage gives standard deviations close to the axis lengths divided by $\sqrt{12}$, so the Z-score and Min-Max distances are then nearly proportional. Adaptive measurements can change that relation.

The coordinate transform leaves the readings unchanged. KNN uses Euclidean distances in feature space. Each RBF length is the member's length factor times the stride times the larger transformed grid spacing. This reproduces the original Min-Max widths. The kernel's physical footprint can change with the transform. The separate [scaling benchmark](benchmark_regression_scaling.py) also tests matching the area of each RBF kernel contour.

~~~python
import scan_7stage_retrain as scan

report = scan.run_configured(
    option=9, value_type="complex", scan_mode=1, regression_model=0,
    x_range=(0.0, 1.0), y_range=(-0.25, 1.25),
    regression_scaling="isotropic", compare_refit=False,
)
~~~

~~~bash
python scan_7stage_retrain.py --option 9 --model 0 --x-range 0 1 --y-range -0.25 1.25 --regression-scaling standard --no-plots --output scan_standard
OPENBLAS_NUM_THREADS=1 python benchmark_regression_scaling.py --output scaling_run
~~~

The comparison and stage CSVs record `regression_scaling`. In the NPZ output, `coords_uv` always holds fractions of the scan window. `coords_regression_xy` uses the final fitted transform. To reproduce it, subtract `regression_origin_xy` and `regression_shift_xy` from `coords_xy`, then divide by `regression_scale_xy`. Only the Z-score option can have a nonzero shift relative to the lower bounds. Use `result["model"].features.transform_xy(xy)` and `inverse_xy(features_xy)` to convert positions in either direction. Both use (x, y) order. Model prediction methods accept (row, column) indices and apply the fitted transform internally.

Run the [geometry checks](verify_scan_geometry.py) to compare validation and measurement-only scans on both rectangular windows. Each command runs the twelve built-in cases for real and complex fields with both ensembles. The checks use the default isotropic scaling and verify the training coordinates, refits, acquisition order, stopping decisions and estimated bandwidth.

~~~bash
OPENBLAS_NUM_THREADS=1 python verify_scan_geometry.py --window 16x9 --output rerun/16x9.csv
OPENBLAS_NUM_THREADS=1 python verify_scan_geometry.py --window 4x6 --output rerun/4x6.csv
~~~

In each CSV, `output_delta_pct` measures the relative difference between the two final k=10 maps. Only validation uses the full reference to compute `validation_target_pct`. The [coordinate tests](test_ranges.py) also check the physical plot limits, aspect ratio and saved axes.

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

### Choose the Joint Scan stopping rule

In both the notebook and the Python script, `JOINT_STOPPING` selects how Joint Scan declares convergence. Joint Scan uses up to seven stages. At an eligible stage, the estimated maximum spatial frequency must change by at most 2% from the previous stage and the prediction error must pass the applicable test. Reaching a budget or stage limit is recorded separately from convergence. The full-grid mode and the earlier controller do not use these rules.

| Value | Prediction test | Independent final check |
|---|---|---|
| `"low_noise_only"` (default) | Choose once using the Stage 2 noise estimate | Follow the selected adaptive rule until termination |
| `"baseline"` (original settings) | 0.3% for ordinary checks, 1% for confirmation, broad-spectrum local checks and noise-corrected checks | No extra batch |
| `"strict"` | 0.1% for both internal tolerances | No extra batch |
| `"stagewise"` | One shared schedule in `STAGE_TOLERANCES` | No extra batch |
| [`"continuous_noise"`](#noise-dependent-smoothing-and-stopping) | Use the shared schedule and adjust spectral smoothing and the corrected error limit from measured noise | 192 extra readings if the first 192 checks are inconclusive |
| `"stagewise_by_mode"` | Editable examples for three signal modes in `STAGE_TOLERANCES_BY_MODE` | No extra batch |
| [`"stagewise_optimized"`](#optimized-stage-tolerances) | Fitted limits for manual or automatic mode selection | No extra batch |
| `"adaptive"` | Estimate noise at stage 2 and adjust the raw prediction tolerance | 24–168 new locations after the preliminary tests pass |
| `"adaptive_spatial"` | Use the adaptive screen with regional checks and variance correction near 40 dB | 256 fresh locations at eligible stages 5–7 and in the moderate noise band |

**Default behavior.** The controller estimates relative noise RMS from fourth differences along the central row and column. At Stage 2 it selects `adaptive_spatial` when the estimate is at or below **0.40% for real data** or **0.50% for complex data**. Higher estimates select `adaptive`. A missing estimate selects `adaptive` and prevents a convergence declaration. This decision uses only measured values and stays fixed for the rest of the scan. The same settings apply to both ensembles, with and without ground truth.

```python
JOINT_STOPPING = "low_noise_only"
LOW_NOISE_THRESHOLD_BY_TYPE = {"real": .004, "complex": .005}
ADAPTIVE_TOLERANCE_BY_TYPE = {"real": .0075, "complex": .003}
ADAPTIVE_TOLERANCE = None
```

The noise cutoffs select a validation method. The separate prediction allowances remain 0.75% for real data and 0.30% for complex data. To override the selector, set `JOINT_STOPPING` in the notebook, pass `joint_stopping` to `run_configured`, or use the CLI flag `--joint-stopping`. The original stopping rule remains available with `--joint-stopping baseline`. The filtered reference in the [noise comparison](#noise-dependent-smoothing-and-stopping) uses `--joint-stopping stagewise`.

**Baseline** uses fixed thresholds for both data types. It compares predictions with new readings at the current stage’s check points. Some branches take a confirmation batch. No further independent validation batch is required to declare convergence.

**Type-specific adaptive stopping** estimates relative white noise $r$ from fourth differences along the center row and column at stage 2. In the benchmark this required 112 additional readings. With a base allowance $b$, the raw prediction threshold is $\tau = \min(0.01, \sqrt{b^2 + r^2})$ in fractional units. Spectral smoothing uses $b$ for the preliminary noise-corrected error. Once the preliminary tests pass, the controller freezes the reconstruction, predicts at fresh locations across the domain and near its edges, then measures those locations. The validation NRMSE must be at most $\tau$. If the validation fails, refinement can continue where the branch, grid and budget allow. If the noise estimate is unavailable or fewer than 24 fresh points remain, the scan cannot declare adaptive convergence.

**Regional validation** runs automatically for low estimated noise. Set `JOINT_STOPPING = "adaptive_spatial"` to enable it across noise levels. The controller freezes the fit and samples one new site in each of 256 strata. The global score and the worst of 16 regional scores must both pass. The latter is limited to 1.40%. A low-noise complex local fit with small second differences can use a 0.80% limit with automatic settings. A numeric base override disables this extension. For estimated relative noise above 0.50% and at most 1.50%, the test subtracts estimated independent noise variance from both residual and signal power, including on the Stage 4 smoothing path. It never receives the simulated SNR. All readings count even if the test fails. See [paired blind comparisons and limits](results_stage_validation/README.md) for the assumptions, measured cost and false convergence rates.

To use the standard adaptive check at all noise levels, call `run_configured(joint_stopping="adaptive")` or run the following command.

```bash
python scan_7stage_retrain.py --option 5 --model 2 --value-type complex --scan-mode 2 --joint-stopping adaptive --no-plots --output adaptive_demo
```

A numeric override such as `adaptive_tolerance=.005` or `--adaptive-tolerance 0.005` sets a 0.5% base for that run. The override leaves the noise cutoff unchanged. Stage records contain the requested setting in `requested_joint_stopping`, the fractional cutoff in `low_noise_threshold`, the selected rule from Stage 2 in `joint_stopping`, the prediction base in `adaptive_tolerance` and the adjusted threshold in `prediction_tolerance`.

Calibration and validation readings count toward the measurement total and the probe allowance. Stage records include `estimated_noise_ratio`, `prediction_tolerance`, `calibration_n`, `validation_n`, `validation_nrmse` and `validation_pass`. Errors are fractions. A missing pass flag means no validation was triggered. A false flag with zero validation points means there was insufficient room.

#### Validation of the low-noise default

The [nine-cutoff sweep](results_low_noise_sweep/tables.md) tested estimated noise cutoffs from 0.30% to 0.70% in 0.05 percentage point steps. The selection set contained 300 synthetic scenes. The ranking prioritized declared convergence with both performance criteria met on both output grids, then fewer false declarations. An additional test at 0.50% actual noise, measurement cost and the lower cutoff resolved ties. The thresholds were fixed before scanning another 300 scenes.

For each field type, the independent test combined both ensembles with no added noise and 50, 40 and 30 dB noise. That gives 2,400 scans per row. The controller saw no reference images. Each false rate is conditional on a convergence declaration and counts output NRMSE above 1% at the specified $k$. A joint pass requires avoidance of at least 50% and output NRMSE at most 1% for the same $k$. Joint rates and means use all scans, including scans that reached a limit.

| Field | Cutoff | Convergence | False at $k=5$ | False at $k=10$ | Mean readings | Mean $A_5$ | Mean $A_{10}$ | Joint at $k=5$ | Joint at $k=10$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Real | 0.40% | 1,015 / 2,400 (42.29%) | 0 / 1,015 | 0 / 1,015 | 4,642.92 | 68.46% | 91.95% | 58.04% | 66.08% |
| Complex | 0.50% | 322 / 2,400 (13.42%) | 4 / 322 (1.24%) | 5 / 322 (1.55%) | 5,928.26 | 48.03% | 86.73% | 30.25% | 39.96% |

The real cutoff reduced false declarations from five to three on the selection set compared with a common 0.50% cutoff. On the independent set, all real cutoffs from 0.35% through 0.70% gave the same convergence and false counts. Both field types retained the same joint pass rates as the common 0.50% rule. The five complex false declarations at $k=10$ came from three scenes with no added noise. Changing the cutoff within this range could not prevent them. The complex false rate rose to 3/29 in the separate test with actual noise distributed across 0.30–0.70%. Transfer to physical measurements remains unverified.

The default Python runs matched the selected measurement paths, counts, stop decisions and joint outcomes in all 13,200 conditions across both cohorts, including the extra noise tests. The notebook reproduced all 528 checks on 24 of the same scenes.

The [48 built-in scans](results_low_noise_default/cases.csv) all reached at least 50% avoidance and at most 1% output NRMSE at $k=10$. Of these, 44 declared convergence. Both regressors reached the stage limit for complex Cases 1 and 2. The largest output NRMSE was 0.914%.

[Live default checks and reproduction commands](results_low_noise_default/README.md) · [Real sweep](results_low_noise_sweep/real_thresholds.png) · [Complex sweep](results_low_noise_sweep/complex_thresholds.png) · [Boundary tests](results_low_noise_sweep/boundary_checks.png) · [Earlier common cutoff](results_low_noise_validation/README.md)

#### Measurement avoidance vs. output NRMSE

The new default, `low_noise_only`, increased the share of scans meeting both targets by **2.22 percentage points at $k=5$** and **3.48 percentage points at $k=10$** compared with `baseline`. Mean readings per scan rose from 4,706.1 to 5,287.3, and mean avoidance decreased at both oversampling factors.

This comparison uses the original `discovery` and `holdout` cohorts. The cutoff study above used separate scenes. Each rule was evaluated on the same 9,600 conditions across 600 synthetic fields, real and complex data, Multi-KNN and Multi-RBF, and four noise levels (no added noise, 50, 40 and 30 dB). The new default selected the regional rule when the Stage 2 noise estimate was at most 0.40% for real data or 0.50% for complex data.

A scan meets both targets when $A_k$ is at least 50% and output NRMSE is at most 1% on the same grid. Avoidance is $A_k = 100(1-M/N_k)$, where $M$ counts all readings and $N_k$ is the uniform output grid size at the scan's final estimated bandwidth. The reference field is used only after acquisition. The rates include scans with negative avoidance and scans that reached a limit.

| Metric | Previous default (`baseline`) | New default (`low_noise_only`) | Change in percentage points (95% CI) |
|---|---:|---:|---:|
| Mean $A_5$ | 62.72% | 58.43% | −4.29 [−4.75, −3.90] |
| Mean $A_{10}$ | 90.48% | 89.38% | −1.09 [−1.21, −0.99] |
| Both targets at $k=5$ | 3,964 (41.29%) | 4,177 (43.51%) | +2.22 [+1.71, +2.73] |
| Both targets at $k=10$ | 4,609 (48.01%) | 4,943 (51.49%) | +3.48 [+3.06, +3.89] |

Complex fields accounted for most of the gain. At $k=5$, 237 more complex scans and 24 fewer real scans met both targets. At $k=10$, the increases were 332 complex scans and two real scans.

Blue circles and orange diamonds show the previous and new means in each **observed output NRMSE** bin. The same field can fall into different bins under the two rules. Error bars show pointwise 95% confidence intervals from 10,000 stratified bootstrap draws of 330 scene blocks. Each draw keeps related scans and both rules together. The percentages at the top right show the share of all 9,600 scans meeting both targets under each rule.

![Mean A5 versus observed output NRMSE for the previous and new defaults, with 95% confidence intervals. The joint pass rate rose from 41.29% to 43.51%.](results_low_noise_default/avoidance/A5_vs_NRMSE_errorbars.png)

![Mean A10 versus observed output NRMSE for the previous and new defaults, with 95% confidence intervals. The joint pass rate rose from 48.01% to 51.49%.](results_low_noise_default/avoidance/A10_vs_NRMSE_errorbars.png)

[Results and reproduction instructions](results_low_noise_default/avoidance/README.md) · [Bin statistics](results_low_noise_default/avoidance/avoidance_by_nrmse_bin.csv) · [Results by field type](results_low_noise_default/avoidance/overall.csv) · [Paired differences](results_low_noise_default/avoidance/paired_changes.csv) · [Scan records](results_low_noise_default/avoidance/default_scans.csv)

To rebuild both figures and their tables from the saved runs, execute the [plotting script](results_low_noise_default/avoidance/plot_default_errorbars.py) from the repository root. The [scan driver](results_low_noise_default/avoidance/rerun_defaults.py) reproduces the 9,600 new runs.

```bash
python3 -B results_low_noise_default/avoidance/plot_default_errorbars.py
```

<details>
<summary>Earlier comparison of baseline and type-specific adaptive stopping</summary>

The earlier charts use the same 9,600 conditions and confidence interval method. The orange diamonds represent the explicit `adaptive` rule in this comparison.

![Mean A5 by observed output NRMSE with 95% confidence intervals for baseline and adaptive stopping](results_adaptive_by_type/A5_vs_NRMSE_errorbars.png)

![Mean A10 by observed output NRMSE with 95% confidence intervals for baseline and adaptive stopping](results_adaptive_by_type/A10_vs_NRMSE_errorbars.png)

The false convergence rate uses only scans that declared convergence.

| Pooled result | Baseline | Type-specific adaptive |
| --- | ---: | ---: |
| Both criteria met at $k=5$ | 41.29% | 43.49% |
| Both criteria met at $k=10$ | 48.01% | 51.49% |
| Mean readings per scan | 4,706.1 | 5,257.0 |
| Scans declaring convergence | 49.43% | 22.94% |
| Output NRMSE above 1% at $k=10$ among declared convergences | 951 / 4,745 (20.04%) | 6 / 2,202 (0.27%) |

[Bin counts, means and intervals (CSV)](results_adaptive_by_type/avoidance_by_nrmse_bin.csv) · [Plotting script](results_adaptive_by_type/plot_avoidance_errorbars.py)

To regenerate both charts and the CSV from the saved scans, run this command from the repository root. Use `--out` to save the three files in another directory.

```bash
python3 -B results_adaptive_by_type/plot_avoidance_errorbars.py
```

</details>

#### Individual scans in the holdout cohort

The following panels compare the explicit `baseline` and `adaptive` rules on the same 4,800 holdout conditions. The top row shows $A_5$ and the bottom row shows $A_{10}$. Each horizontal coordinate is the full output-grid NRMSE at the corresponding oversampling factor. The shaded area marks at least 50% avoidance and at most 1% NRMSE. The rates include all scans, even those outside the detail view or stopped at a limit.

![Holdout data with baseline and type-specific adaptive stopping for real and complex scans](results_adaptive_by_type/avoidance_vs_nrmse_holdout.png)

At $k=10$, the fraction meeting both criteria rose from 47.73% to 51.27%, while the mean number of measurements increased by 11.83%. The adaptive controller declared convergence in 23.06% of scans. The [full range](results_adaptive_by_type/avoidance_vs_nrmse_holdout_full.png) includes negative avoidance and large reconstruction errors. See the [two-cohort comparison and reproduction commands](results_adaptive_by_type/README.md) and the [earlier tolerance sweep code](results_adaptive_stopping/run.py).

### Noise-dependent smoothing and stopping

Set `JOINT_STOPPING = "continuous_noise"` in the notebook or script, or pass `--joint-stopping continuous_noise`. The default remains `"low_noise_only"`. The controller uses only requested measurements. It estimates noise without knowing the simulated SNR or the clean field.

**Selecting spectral smoothing.** The existing `stagewise` filter requires both central profile residuals to be between 0.5% and 2% of the pilot RMS. With `continuous_noise`, each residual must exceed the Stage 2 threshold (0.1% of pilot RMS by default), and the larger must be at most three times the smaller. If a central profile is denser than the proposed grid, the controller [checks for unresolved structure on that axis](#smoothing-grid-and-spline-stability). Signal mode and budget checks still apply. Other scan paths use the shared stage limits.

**Adjusting the fit and tolerance.** The controller estimates noise RMS from the Fourier projection residual, accounting for the number of fitted coefficients. Let $r$ be that estimate divided by the RMS of the measured fitting grid. The weight $w$ and noise-corrected prediction NRMSE limit $\tau$ are

$$
w=\frac{r^2}{r^2+0.01^2},\qquad
\tau=\sqrt{(1-w)\min(b,c)^2+w c^2}.
$$

The default ordinary and secondary limits are $b=0.003$ and $c=0.01$. The fit combines singular-value shrinkage of the whole Fourier block (weight $1-w$) with separate shrinkage of four spatial components (weight $w$). Each axis contributes an even component and its orthogonal complement, so the fit can represent asymmetric features. At 1% estimated noise the two fits have equal weight and the corrected error limit is 0.738%.

**Checking convergence.** Stages 3 and 4 each measure 96 fresh sites. If the mean corrected power margin is within one empirical standard error of zero, Stage 5 requests another 192 sites and retests all 384 with the same fit and noise estimate. Every site counts toward the measurement total. Confirmation requires a complete check, corrected error at or below $\tau$ and a change of at most 2% in the estimated maximum spatial frequency.

#### Validation on 525 scan pairs

The experiment paired the paper's filtered `stagewise` configuration with `continuous_noise` on complex cases 6–12 using Multi-RBF, QR, concentric visits and grid adjustment. Each case used five Gaussian noise realizations in each of three seed groups at 30, 35, 40, 45 and 50 dB. Both methods saw the same noisy field within a pair. The groups vary the noise on the same seven fields.

**Total readings fell by 40.19%.** The table pools all 1,050 scans. A joint pass requires at least 50% avoidance and at most 1% output NRMSE on the same grid, whether or not the controller confirmed convergence. A false convergence decision means the scan was confirmed but exceeded 1% NRMSE on either evaluation grid.

| Metric | Existing filter (`stagewise`) | `continuous_noise` |
|---|---:|---:|
| Total readings | 1,203,010 | 719,505 |
| Median avoidance at $k=5$ / $k=10$ | 49.33% / 87.09% | 58.42% / 89.33% |
| Median output NRMSE at $k=5$ / $k=10$ | 0.5097% / 0.5090% | 0.3013% / 0.3012% |
| Confirmed convergence | 307/525 (58.48%) | 459/525 (87.43%) |
| False convergence decisions | 0 | 0 |
| Joint passes at $k=5$ | 238/525 (45.33%) | 360/525 (68.57%) |
| Joint passes at $k=10$ | 334/525 (63.62%) | 510/525 (97.14%) |

At 30 dB the joint pass count at $k=10$ rose from 0/105 to 90/105. The new controller confirmed convergence in 54 of those 105 scans. Case 12 exceeded 1% error in all 15 trials at 30 dB. In cases 8 and 9, the new method saved less than 50% at $k=5$ at every SNR. At 40 dB the median NRMSE at $k=10$ fell from 0.3658% to 0.2962%, while three extra validation batches increased the total by 576 readings. The comparison measures the combined effect of filter selection, smoothing, tolerance adjustment and extra checks.

An independent rerun with the same seeds reproduced all reading counts, avoidance values, stop decisions and joint pass counts. The largest absolute change in either output NRMSE was $3.10\times10^{-11}$ percentage points.

The [comparison plot](results_continuous_noise/noise_comparison.png) shows the primary seed group (35 pairs per SNR). See the [method and reproduction instructions](results_continuous_noise/README.md), [all seed groups by SNR](results_continuous_noise/summary.csv), [per-case results](results_continuous_noise/by_case.csv) and [individual scans](results_continuous_noise/trials.csv). To repeat the full comparison and plot the primary group, run the following commands from the repository root.

```bash
python -m unittest results_continuous_noise.test_continuous_noise
python results_continuous_noise/compare.py --workers 4 --output noise_run
python results_continuous_noise/plot.py --output noise_run
```

### Smoothing grid and spline stability

The Python script and notebook keep `JOINT_STOPPING = "low_noise_only"` and `ADAPTIVE_STAGE3_GRID = False` as defaults. The spline check runs in every Joint Scan mode that fits high-order splines from rows and columns. To use the noise-dependent density check with the settings tested below, set the following options in either entry point.

```python
JOINT_STOPPING = "continuous_noise"
ADAPTIVE_STAGE3_GRID = True
SIGNAL_MODE = "legacy"
JOINT_SMOOTHING = "qr"
SCAN_ORDER = 1
```

**Smoothing grid.** With `continuous_noise`, a central profile can contain more samples than the proposed Fourier fit. On each such axis, the controller checks the profile residual for localized peaks and periodic structure. It keeps the original grid if the extra samples reveal no unresolved structure. On a square field, it can increase just the affected axis from 33 to 41 sites, extending the Fourier fit from 10 to 12 harmonics per direction. If detail remains unresolved or the budget is insufficient, the controller skips smoothing. On newly eligible grids, concentrated residuals in the fit or independent checks, an unresolved borderline result, or excessive uncertainty in noise power block confirmation. Inspect `density_check`, `fit_spike`, `check_spike`, `density_floor` and `density_pass` in the stage records.

**Spline boundaries.** The controller ranks candidate fits by validation error. Before accepting degree 7, 9, 13 or 17, it evaluates the spline at knots, midpoints and extra positions in the two outermost intervals along each axis. It rejects nonfinite predictions and peaks above twice the largest measured magnitude on the selected rows and columns. It also rejects a fit if the maximum difference from the corresponding cubic spline near the boundary exceeds both 10% of the measured peak and four times the maximum interior difference. These thresholds are empirical. The next candidate is tested in validation order. This check takes no extra readings and keeps the stopping probes separate. See `rejected_spline_degrees` in the stage records.

#### Paired validation against 31ad56b

The comparison uses identical input fields, noise seeds and scan settings within each pair. The controller sees only requested measurements. After each scan, reference values provide an independent accuracy check. A joint pass at each $k$ requires $A_k$ of at least 50% and output NRMSE of at most 1%. Joint pass rates include unconfirmed scans. The false convergence rate counts confirmations with NRMSE above 1% on either grid, divided by all confirmations.

**Built-in Cases 1–12.** All 48 combinations of field, data type and ensemble retained the same visits, stopping stages and reading counts under each of three settings. All met both accuracy limits, with zero false confirmations. The default used 105,301 readings with 40/48 joint passes at $k=5$ and 48/48 at $k=10$. With grid adjustment enabled, `stagewise` and `continuous_noise` each used 79,029 readings and achieved 46/48 and 48/48 joint passes. These counts were unchanged from `31ad56b`.

- In the [density test](results_grid_spline_stability/grid_density.png), complex Cases 6, 9 and 12 used Multi-RBF at 40 dB on 321 × 321 and 563 × 563 inputs. The $k=10$ joint pass count rose from 0/30 to 30/30. The controller confirmed 26 of the 30 scans, all correctly.
- In the [boundary examples](results_grid_spline_stability/edge_maps.png), the $k=10$ error on complex H018 fell from 20.084% to 0.570% at the same 2,324 readings. On real H049 at 50 dB it fell from 8,209.851% to 2.139% at 28,945 readings, still above the accuracy limit.

**300 synthetic fields.** Each setting covered 4,800 paired scans on a 563 × 563 grid with real and complex values, Multi-KNN and Multi-RBF, and four noise conditions (no added noise, 50, 40 and 30 dB). The three settings yielded 14,400 pairs. Both versions used the same evaluation grids derived from the clean signal. The table reports per-scan medians for avoidance and NRMSE. The last three columns list $k=5$ first and $k=10$ second.

| Setting | Version | Total readings | False confirmations | Median avoidance (%) | Median NRMSE (%) | Joint pass rate (%) |
|---|---|---:|---:|---:|---:|---:|
| Default | `31ad56b` | 25,847,177 | 2/1,283 (0.16%) | 76.80 / 94.12 | 0.9479 / 0.9540 | 43.65 / 51.46 |
| Default | Updated | 25,808,566 | 2/1,284 (0.16%) | 76.80 / 94.12 | 0.9474 / 0.9530 | 43.71 / 51.52 |
| `stagewise` | `31ad56b` | 22,905,392 | 491/2,379 (20.64%) | 77.24 / 94.24 | 0.9730 / 0.9804 | 42.60 / 47.94 |
| `stagewise` | Updated | 22,882,746 | 482/2,383 (20.23%) | 77.24 / 94.24 | 0.9717 / 0.9776 | 42.73 / 48.21 |
| `continuous_noise` | `31ad56b` | 28,104,593 | 316/2,094 (15.09%) | 77.23 / 94.23 | 1.0194 / 1.0276 | 42.19 / 45.90 |
| `continuous_noise` | Updated | 18,373,392 | 304/2,116 (14.37%) | 78.64 / 94.60 | 0.9811 / 0.9998 | 42.25 / 49.69 |

**Interpretation.** With `continuous_noise`, total readings fell by 34.62% and the $k=10$ joint pass rate rose by 3.79 percentage points. Of the 964 newly smoothed scans, 847 ended with `noise check failed`. Their readings still count toward the total. Requiring a convergence declaration as well as a joint pass changed the $k=5$ count from 1,629 to 1,570 and the $k=10$ count from 1,772 to 1,806. At 30 dB, just 6/1,200 updated scans passed at $k=10$ and none confirmed convergence. The synthetic fields also served to diagnose the original failures, so these figures describe regression performance on that cohort. The 97.14% result above is specific to the seven built-in complex fields. At 50 dB on the synthetic fields, the $k=5$ joint pass rate fell from 65.75% to 63.25% even as the $k=10$ rate improved.

[Full report (Korean)](results_grid_spline_stability/README.md) · [Cases 1–12](results_grid_spline_stability/square/paired.csv) · [Synthetic scan pairs](results_grid_spline_stability/synthetic/paired.csv) · [Noise-level plot](results_grid_spline_stability/synthetic_noise.png) · [Results by model and data type](results_grid_spline_stability/synthetic/by_type.csv) · [Test results](results_grid_spline_stability/tests/summary.csv)

The [recorded run](results_grid_spline_stability/tests/environment.csv) passed 113 tests, including 31 from five local research suites. A checkout with Git history through `31ad56b` can repeat all scan comparisons and 82 tests. Use `--check` for those tests and a one-field replay, or omit it for the full comparison in a new temporary directory.

```bash
python3 -m pip install numpy scipy matplotlib pandas scikit-learn threadpoolctl nbformat markdown beautifulsoup4
sh results_grid_spline_stability/reproduce/run.sh --check
```

### Adaptive Stage 3 grid

Set `ADAPTIVE_STAGE3_GRID = True` in the first notebook cell or pass `adaptive_stage3_grid=True` to `run_configured`. The script accepts `--adaptive-stage3-grid` and `--no-adaptive-stage3-grid`. The default is off. To reproduce the paper's stopping schedule with the new grid, run

```bash
python scan_7stage_retrain.py --option 8 --value-type real --model 0 --scan-order rings --joint-stopping stagewise --signal-mode legacy --adaptive-stage3-grid --no-compare-refit --no-plots
```

Starting after Stage 2, the controller checks the **immediately preceding stage** each time it plans a new row/column or low-frequency tensor grid. Both conditions must hold for a reduction on an axis.

1. The relative change in the maximum spatial frequency is at most `FMAX_REL_TOL` (2%).
2. The larger of the field estimate and the central-profile bandwidth on that axis is at most `1 / NEXT_GRID_OVERSAMPLING` of the planned Nyquist frequency. The default factor is 2.0, giving a 50% cutoff. The calculation uses the physical axis length and the mean proposed spacing. This factor controls acquisition and leaves the output grids at their specified oversampling factors.

The two checks authorize a coarser grid when the measured profiles and validation data support it. The controller retains the existing spline checks and margins for reconstruction accuracy. For nonnegative real data it can check the smoothness of the squared amplitude near a null. On later row/column grids it checks for localized residuals using all readings through the latest stage. The low-frequency tensor branch can keep existing rows and columns and bisect selected intervals. Local defect refinement, spectral smoothing, confirmation batches, full raster acquisition and stopping criteria keep their original rules.

With the switch on, `stages.csv` includes the source stage, its frequency and relative change, both Nyquist ratios, the proposed and actual grid sizes, and the physical mean pitch. In complex Case 7 with Multi-KNN, `SIGNAL_MODE = "low_frequency"` and `JOINT_STOPPING = "low_noise_only"`, the 8.28% change at Stage 3 kept the 33 × 33 plan for Stage 4. Once the estimate stabilized, Stage 5 used 43 × 43 in place of 65 × 65.

Across 48 built-in configurations with `SIGNAL_MODE = "legacy"`, the paper's `stagewise` stopping schedule required 79,029 measurements, down from 83,412 with the preceding adaptive grid and 85,840 with the option off. The program's `low_noise_only` setting required 98,239, down from 101,979 and 105,301 respectively. The median output errors increased, and all 48 configurations remained below 1% on both evaluation grids for each schedule. The 3,016 synthetic row/column replays retained their previous acquisition paths, including earlier reconstruction failures.

The separate local experiments store the next-grid report, per-stage decisions, paired scans and reproduction script in `results_frequency_spacing/` and earlier grid experiments in `results_low_frequency_grid/`.

### Automatic signal review

The default remains `SIGNAL_MODE = "legacy"` with `JOINT_STOPPING = "low_noise_only"`. To check a provisional classification against later measurements, use these settings in the first notebook code cell or the script.

```python
SIGNAL_MODE = "auto"
JOINT_STOPPING = "low_noise_only"
```

```bash
python scan_7stage_retrain.py --signal-mode auto --joint-stopping low_noise_only --option 7 --value-type real --model 1 --scan-mode 2 --no-plots --no-compare-refit
```

The equivalent Python call is `scan.run_configured(signal_mode="auto", joint_stopping="low_noise_only", option=7, value_type="real", regression_model=1, scan_mode=2, compare_refit=False)`. Set `signal_mode="auto_once"` to reproduce the earlier Stage 2 decision. The three manual signal modes bypass automatic review.

- **Stage 2.** Both automatic modes inspect central profiles and off-axis readings. A coherent background can trigger a 256-site screen. Before a low-frequency pilot exit, `auto` also requires 24–80 fresh spatial checks, including edge regions. If the budget cannot support them, the pilot cannot declare convergence. The regular frequency, prediction and adaptive validation tests still apply.
- **Stage 3.** A staggered grid checks for missed features on low-frequency signals and high-frequency signals with small background scatter. The scan uses up to 1,024 fresh locations, bounded by the remaining measurement and check budgets. It reuses measured points when building the local grid.
- **Subsequent checks.** New measurements can expose a localized residual and block an early stop. The scan then switches to local refinement if possible. An unresolved indication is logged as `unresolved defect`. A missed defect remains possible. The default noise-validation rule stays fixed after Stage 2.

`initial_signal_mode` records the original classification and `signal_mode` the active strategy. Check `signal_review` in `stages.csv` and `signal_reviews` in the Python result for changes. `signal_review_n` counts dedicated checks separately from `signal_screen_n`. Both are included in the measurement total.

**Paired evaluation.** The 600 synthetic functions supplied 9,600 scans per setting across real and complex signals, both ensembles and four noise levels. NRMSE is evaluated after acquisition. A pass requires at most 1% on both output grids. False stops are divided by declared convergences.

| Routing with `low_noise_only` | Classification | Mean readings | Mean A₅ / A₁₀ (%) | Median NRMSE₅ / NRMSE₁₀ (%) | Pass | False stops |
|---|---:|---:|---:|---:|---:|---:|
| `legacy` | — | 5,287.3 | 58.43 / 89.38 | 0.9460 / 0.9488 | 53.84% | 6 / 2,588 |
| `auto_once` | 82.51% | 7,173.9 | 52.80 / 87.97 | 0.9303 / 0.9318 | 56.76% | 93 / 3,034 |
| `auto` | 98.61% | 5,741.1 | 56.72 / 88.96 | 0.9302 / 0.9323 | 57.46% | 11 / 2,857 |

Review reduced mean readings by 19.97% relative to `auto_once`, but used 8.58% more than `legacy`. Of 551 defect scans initially classified as low frequency, 480 switched to local refinement. Median output errors changed very little. On the 12 built-in functions both automatic settings matched 44/48 reference labels and passed both error tests in all 48 scans. Review increased mean readings from 3,137.0 to 3,189.6. These results depend on the test distribution. The separate local study stores the report, interactive comparison and breakdown by type and model in `results_mode_review/`.

### Optimized stage tolerances

The default pair remains `JOINT_STOPPING = "low_noise_only"` and `SIGNAL_MODE = "legacy"`. To try the fitted limits, edit both settings in the first notebook code cell or in the script. Keep `RASTER_SCAN = False` and Joint Scan enabled. Run all notebook cells after changing the settings.

```python
JOINT_STOPPING = "stagewise_optimized"
SIGNAL_MODE = "defect"
```

| `SIGNAL_MODE` | When to use it | Built-in example | Earliest eligible stage |
|---|---|---|---|
| `"low_frequency"` | Smooth fields with low spatial frequencies | Real Case 7 | 2 |
| `"high_frequency"` | Rapid oscillations or mixed frequencies | Complex Case 9 | 3 |
| `"defect"` | Local cracks, pinholes or peaks | Complex Case 5 | 4 for broad spectra, otherwise 5 with early checks enabled |
| `"auto"` | Review the signal type as readings arrive | Any case | 2 after a separate low-frequency check |
| `"auto_once"` | Reproduce the original single decision | Any case | Depends on the Stage 2 choice |

Both mode-specific rules (`stagewise_by_mode` and `stagewise_optimized`) require one of these five values. Using `legacy` with either rule raises an error before the first measurement. Manual and automatic selection have separate schedules. Both automatic modes use the original automatic fit. With `auto`, a change of mode also selects the corresponding schedule. The case number never selects a schedule.

Run the complex Case 5 example with Multi-RBF from the command line or Python.

```bash
python scan_7stage_retrain.py --option 5 --value-type complex --model 2 --scan-order rings \
  --signal-mode defect --joint-stopping stagewise_optimized --no-compare-refit --no-plots
```

```python
import scan_7stage_retrain as scan

report = scan.run_configured(
    option=5, value_type="complex", regression_model=2, scan_order="rings",
    signal_mode="defect", joint_stopping="stagewise_optimized", compare_refit=False,
)
```

#### Prediction NRMSE limits

Each cell gives the **ordinary / secondary** limit in percent. Stage 1 initializes the scan. Stage 2 has only an ordinary limit, and a dash marks an ineligible stage. Secondary limits apply to confirmation, broad-spectrum local checks and noise-corrected smoothing. The 2% frequency stability test, stage eligibility, budget setting and seven-stage limit still apply. The two mode-specific schedules skip the adaptive noise calibration and independent final validation batch.

| Selection | Signal | Stage 2 | Stage 3 | Stage 4 | Stage 5 | Stage 6 | Stage 7 |
|---|---|---:|---:|---:|---:|---:|---:|
| Manual | Low frequency | 0.90 | 0.60 / 0.60 | 0.40 / 0.70 | 0.50 / 0.80 | 0.60 / 0.90 | 0.75 / 1.00 |
| Manual | High frequency | — | 0.10 / 0.90 | 1.00 / 1.00 | 1.00 / 1.00 | 0.25 / 0.60 | 0.30 / 0.75 |
| Automatic | Low frequency | 0.25 | 0.01 / 0.01 | 0.50 / 0.50 | 0.01 / 0.01 | 0.60 / 0.60 | 0.75 / 1.00 |
| Automatic | High frequency | — | 0.10 / 1.00 | 0.05 / 0.05 | 0.01 / 1.00 | 0.01 / 0.01 | 0.30 / 0.75 |
| Either | Defect | — | — | 0.10 / 0.15 | 0.40 / 0.40 | 1.00 / 1.00 | 0.30 / 0.50 |

The script and notebook each store the schedules as fractions in `OPTIMIZED_STAGE_TOLERANCES_BY_MODE` and `OPTIMIZED_AUTO_STAGE_TOLERANCES_BY_MODE`. No result files are required. To override Stage 5 for one run, pass `stage_tolerances={5: (.003, .008)}` or `--stage-tolerance 5=.003,.008` for 0.30% / 0.80%. The notebook previews the table with `show_stage_tolerances()`. Check `stage_test`, `prediction_tolerance` and `tolerance_pass` in the stage history to see which test ran.

#### Validation of the original fitted limits

The automatic rows in this earlier study correspond to `SIGNAL_MODE = "auto_once"`. The [review study](#automatic-signal-review) also evaluates the fitted schedule with `"auto"`. A scan passes if its output NRMSE is at most 1% on **both** the $k=5$ and $k=10$ grids. The controller saw only requested readings. The reference was evaluated after the scan. The search used 300 synthetic fields (F001–F300) and 15 candidate limits from 0.01% to 1.00%. It maximized the number of passing scans, then minimized total readings across all scans, including failures. Both data types and models share each schedule.

The fitted schedules are recorded as `matched_train` and `auto_train` in `results_stage_tolerance_search/schedules.csv`. Another 300 fields (H001–H300) were held out of this fit. Each field had real and complex variants, Multi-KNN and Multi-RBF, and four noise conditions (no added noise, 50, 40 and 30 dB). Each row summarizes 4,800 scans. Stage, readings and avoidance are means. Output errors are medians in percent. A false stop is a declared convergence that fails the output criterion on either grid.

| Selection and rule | Stage | Readings | A₅ (%) | A₁₀ (%) | E₅ / E₁₀ (%) | Pass on both | False stops / declared convergences |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default | 5.80 | 5,384.8 | 57.52 | 89.15 | 0.94661 / 0.95253 | 2,580 (53.75%) | 2 / 1,283 |
| Manual examples | 6.33 | 5,445.5 | 61.35 | 90.15 | 0.91541 / 0.91645 | 2,874 (59.88%) | 25 / 1,226 |
| Manual optimized | 6.05 | 5,083.6 | 63.08 | 90.58 | 0.91660 / 0.91671 | 2,869 (59.77%) | 97 / 1,991 |
| Automatic examples | 6.05 | 7,301.5 | 54.74 | 88.47 | 0.92544 / 0.92844 | 2,726 (56.79%) | 194 / 1,447 |
| Automatic optimized | 5.93 | 7,377.1 | 52.37 | 87.86 | 0.92341 / 0.92817 | 2,722 (56.71%) | 215 / 1,893 |

Manual selection used known signal classes. The fitted manual schedule reduced readings by **5.59%** relative to the default and by **6.64%** relative to the manual examples, with five fewer passes than the examples. The fitted automatic schedule used **37.00% more** readings than the default. Both fitted settings increased false stops. At 30 dB each setting had 0 passes in 1,200 scans.

The table below groups the same scans by the known signal class, including cases where automatic classification chose another mode. Each entry gives **mean readings / pass rate**. The overall saving with manual selection depends on the mix of fields. High-frequency scans required more readings for a higher pass rate.

| Reference class | Fields | Default | Manual optimized | Automatic optimized |
|---|---:|---:|---:|---:|
| Low frequency | 10 | 4,053.7 / 75.00% | 2,794.6 / 75.00% | 3,724.8 / 75.00% |
| High or mixed frequency | 20 | 5,208.0 / 62.50% | 15,080.9 / 68.75% | 19,949.0 / 68.75% |
| Localized defects | 270 | 5,447.2 / 52.31% | 4,427.9 / 58.54% | 6,581.2 / 55.14% |

On the 12 built-in functions without added noise, the default and both fitted settings each passed **48/48** combinations (two data types and two models). Total readings were 105,301 for the default, 107,308 for manual selection and 174,359 for automatic selection. Manual selection assigned Cases 1, 2 and 5 to defect mode, real Cases 7, 8 and 10 to low frequency, and the rest to high frequency. A passing prediction check cannot guarantee 1% output NRMSE on an unknown field.

### Control the number of measurements

`BUDGET_CONTROL` now controls only the cumulative reading cap in Joint Scan. Both settings keep adaptive point selection, frequency and prediction-error checks, early stopping and the seven-stage maximum. They apply in validation and measurement-only modes.

| Setting | Effect on acquisition |
|---|---|
| `True` (default) | Limit readings to a fraction of the estimated `k=10` uniform grid size. With `TARGET_AVOIDANCE = 0.60`, the fraction is 40%. The controller can shrink a refinement grid or stop if the next batch would exceed the allowance. |
| `False` | Keep Joint Scan active and remove the cumulative cap. Refinement can continue while the grid has available points and the convergence and stage rules permit it. |

To estimate the initial `k=10` grid size, Joint Scan halves the number of input intervals along each axis, rounds up and adds one node per axis. From stage 3 onward the controller takes the smaller of the initial allowance and the allowance based on the current frequency estimate. Both settings use this nominal value to size check batches. The pilot limit (`INITIAL_LIMIT`) and the separate limit on verification probes (`FMAX_BUDGET`) remain in effect.

Set `BUDGET_CONTROL = False` in the notebook, pass `budget_control=False` to `run_configured`, or use `--no-budget-control` on the command line. For a separate full-grid acquisition in stage 1, use `RASTER_SCAN = True` or `--full-grid`.

```bash
python scan_7stage_retrain.py --option 5 --value-type complex --model 2 --shape 101 125 --budget-control --no-plots --no-compare-refit --output capped
python scan_7stage_retrain.py --option 5 --value-type complex --model 2 --shape 101 125 --no-budget-control --no-plots --no-compare-refit --output uncapped
```

The [48-scan comparison](#budget-control-over-48-scans) also explains how to compare errors when the two runs produce different output grids.

### Function IDs

Set `OPTION` to one ID, a list such as `[2, 3, 4]`, or `"all"`. The legacy value `0` runs only functions 1–5. **`"all"` includes any registered instruments.**

| ID | Source | What to inspect |
|---:|---|---|
| 1 | Synthetic signal | Circular step, fringes, local defects and noise |
| 2 | Diagonal crack and two pinholes | Small features missed by a coarse scan |
| 3 | Localized spatial chirp | Spatial frequency that varies across the field |
| 4 | Phase vortex pair | Phase wrapping near amplitude nulls |
| 5 | Multiscale defects | Peaks and depressions of different widths |
| 6 | Planar antenna array | Beam shape and sidelobes |
| 7 | Single dipole antenna | Spatial decay and curved phase |
| 8 | Rectangular aperture antenna | Diffraction and field minima |
| 9 | Two-plane-wave interference | Fringe spacing and contrast |
| 10 | Rectangular waveguide, TE₁₀ | Transverse field profile |
| 11 | Focused circular aperture | Narrow focal spot |
| 12 | Planar array with feed errors | Changes relative to function 6 |
| 13 | User-defined function | Linear example or a custom source |

`VALUE_TYPE = "complex"` provides amplitude and phase. Use `"real"` for a single scalar. The electric-field examples use meters and V/m. Their real-valued output is the field magnitude.

### Command-line examples

Run Multi-RBF in measurement-only mode using a built-in source. Cubic interpolation uses the seven-stage measurements without extra frequency probes.

```bash
python scan_7stage_retrain.py --option 5 --scan-mode 2 --model 2 --shape 65 65 --fmax-mode 1 --no-compare-refit --no-plots --output pure
```

Compare both models on the same 513 × 513 input grid for function 2. Save figures and refit comparisons in a separate folder.

```bash
python scan_7stage_retrain.py --option 2 --scan-mode 1 --model 0 --shape 513 513 --fmax-mode 2 --fmax-refit 2 --compare-refit --plots --output crack
```

Run `python scan_7stage_retrain.py --help` for all flags. Choose a fresh output folder for each experiment you want to keep.

## How the scan selects points

1. **Stage 1** measures the pilot grid and fits the ensemble. For complex fields, phase correction can select a phase model from these readings.
2. **Stage 2** uses two central profiles and fresh checks to choose between local refinement, sampling rows and columns, and spectral smoothing.
3. **Stages 3–7** update the reconstruction and bandwidth estimate. The controller checks prediction errors at new positions before deciding whether to stop.

`ORDER_SCOPE = "all"` orders every batch. `"centers"` limits reordering to cell centers. `SHOW_ROUTE = True` compares paths over the same coordinates without taking new measurements. A time-varying signal can give different readings when the visit order changes.

### Reproducible QR column selection

From stage 3 onward, the row-and-column branch uses pivoted QR to decide which columns to measure on the remaining rows. For symmetric fields such as Cases 7 and 11, the last few candidate columns can carry almost identical information. Roundoff in a reading can then change a pivot, the unmeasured positions available for later checks and occasionally the number of new readings.

Both the notebook and the script call `_cross_columns`. For an $m \times n$ block $B$, the tolerance is $\tau=\epsilon\max(m,n)\lVert B\rVert_F$, where $\epsilon$ is machine precision. The algorithm reorthogonalizes the residual columns using the complex conjugate in the inner product for complex fields. It treats residual norms above $\tau$ and within $\tau$ of the largest norm as tied. When all remaining norms are at most $\tau$, every remaining column is eligible. Among eligible columns it maximizes the distance to the nearest selected column, using actual grid positions. The lower coordinate wins an equal-distance tie or an initial tie. The reconstruction cutoff and stopping rules are unchanged.

### Earlier local stopping and interpolation order

The script, notebook and benchmark drivers use **Early only** from Table 26 by default. The two switches are independent.

| Local policy | `JOINT_EARLY_LOCAL` | `JOINT_ADAPTIVE_ORDER` |
|---|---|---|
| Original | `False` | `False` |
| **Early only (default)** | **`True`** | **`False`** |
| Order only | `False` | `True` |
| Revised (both changes) | `True` | `True` |

- With `JOINT_EARLY_LOCAL = True`, a broad-spectrum local scan can stop at stage 4 instead of 5, and other local scans at stage 5 instead of 6. With the baseline rule, the earlier exit requires at least 16 fresh stopping probes, a bandwidth change of at most 2% and prediction NRMSE of at most 1% for broad spectra or 0.3% otherwise. If the checks fail, refinement continues subject to the budget and resolution limits. The existing confirmation rule still applies from the original minimum stage.
- With `JOINT_ADAPTIVE_ORDER = False`, the transfer to the finer grid uses degree five in the interior with cubic boundaries for broad spectra and cubic interpolation elsewhere. All available local probes (up to 32) test convergence.
- Set `JOINT_ADAPTIVE_ORDER = True` to compare the two transfers on the same measured nodes. Both candidates fit a cubic spline to the completed grid. Of 32 fresh readings, 16 stratified probes select the lower prediction NRMSE and 16 separate probes selected by ensemble disagreement test convergence. Ties and zero reference energy favour cubic transfer. A short batch retains the prescribed order. Direct Clough–Tocher fits, row and column sampling and spectral smoothing keep their original rules.

Stage records give `transfer_degree`, `transfer_n`, `transfer_nrmse` (keyed by degree), `checked` and `check_nrmse`. Raw NRMSE fields are fractions. The comparison files below report percentages.

## Reproduce the paper benchmarks

Run the commands from the repository root. The paper uses NumPy and SciPy linked to OpenBLAS, each with one thread. The all-case drivers check the active thread pools at startup. Install the packages and set the environment variables before starting Python.

```bash
python -m pip install numpy scipy matplotlib threadpoolctl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -v test_budget test_benchmarks test_ranges test_adaptive_stopping results_adaptive_by_type.test_defaults results_stage_validation.test_stage_validation
```

For the default scan in the notebook, set `RUN_BENCHMARK = True` in the last cell. The 12 built-in cases, two field types and two pilot ensembles give 48 scans. The notebook saves `joint_k20_run.csv`, `joint_stages_run.csv` and `joint_summary_run.csv`. The first two files include the active local policy. The stage file also gives the new and cumulative readings, transfer degree and counts of selection and stopping probes. The official benchmark excludes user functions and instruments.

### Budget control over 48 scans

This archived comparison used `JOINT_STOPPING = "baseline"`. Set `scan.JOINT_STOPPING = "baseline"` before repeating the historical budget checks. See the [current 48 scans](results_low_noise_default/cases.csv) for results with the low-noise default.

The comparison covered Cases 1–12 with real and complex fields and both ensembles, giving **48 scans per setting and 96 independent scans in total**. The benchmark used the unit square, the case-specific `k=20` input grids, original visit order and no added noise. Each scan chose its own measurements. The reference was used only for scoring.

**All 48 pairs had the same stopping stage, measurement count, coordinates and visit order.** The cap never constrained these scans. Every scan met the 1% NRMSE target on both output grids. The stage ranges and maximum output errors below apply to both settings at the displayed precision. Each field and ensemble combination covers 12 cases.

| Field | Ensemble | Stopping stages | Readings, `True` | Readings, `False` | Max NRMSE, k=5 | Max NRMSE, k=10 |
|---|---|---:|---:|---:|---:|---:|
| Real | Multi-KNN | 3–6 | 21,432 | 21,432 | 0.893326% | 0.890263% |
| Real | Multi-RBF | 3–6 | 21,433 | 21,433 | 0.893088% | 0.889982% |
| Complex | Multi-KNN | 3–7 | 22,205 | 22,205 | 0.911058% | 0.912590% |
| Complex | Multi-RBF | 3–7 | 22,208 | 22,208 | 0.911052% | 0.912587% |
| **All 48** | | **3–7** | **87,278** | **87,278** | **0.911058%** | **0.912590%** |

The largest absolute NRMSE differences were 9.59 × 10⁻⁹ percentage points at `k=5` and 7.31 × 10⁻⁹ at `k=10`, both for real Case 7 with Multi-KNN. [Repeated runs of Case 7](results_budget_control/case7_repeat.csv) showed that simulated readings can vary slightly even with a fixed setting. In a [second comparison using identical readings at shared coordinates](results_budget_control/shared_readings.csv), the NRMSE values matched exactly in all 48 pairs on both grids.

**When the cap matters.** Complex Case 5 with Multi-RBF took 2,864 readings in five stages under both settings on the default 563 × 563 input. In a [separate 101 × 125 input test](results_budget_control/case5_tight_grid.csv), the capped scan stopped at stage 4 with 1,245 of 1,285 readings used. Only 40 remained and the next refinement required at least 80. The uncapped scan converged at stage 5 with 2,642 readings. The two native output grids differed, so both reconstructions were scored on the capped run's 271 × 271 grid. NRMSE fell from **1.977879%** to **0.484646%**. This extra test is excluded from the totals above.

To repeat the common-grid check in Python, call `scan.benchmark_case(5, 2, "complex", shape=(101, 125))` after importing `scan_7stage_retrain as scan`. Multiply `nrmse_k10` (capped) and `baseline_same_k10` (uncapped) by 100 to obtain percentages.

See the [per-case comparison](results_budget_control/comparison.csv) and [404 stage records](results_budget_control/stages.csv). To filter the results by case, field or ensemble, open the [HTML report](results_budget_control/report.html) locally. In these comparison files, `_pct` denotes percentages and `_pp` denotes differences in percentage points (`False` minus `True`).

### QR repeatability over 48 scans

The [comparison with the previous implementation](results_qr_pivot/comparison.csv) uses [commit a81edcd](https://github.com/inholeegithub/adaptive_grid_knn_ensemble/commit/a81edcd95a2f6ff85cf7523a4717b3743962c756) as the baseline. Each version ran 12 cases × 2 field types × 2 ensembles, with 100 independent repetitions per condition and visit order. The 19,200 scans used the unit square, no added noise and one OpenBLAS thread per process. The row-and-column branch ran in 36 conditions. Cases 1, 2 and 5 used local refinement in the other 12.

| Visit order | Conditions with identical positions in all 100 runs, previous → revised | Runs differing from the most frequent position set, previous → revised |
|---|---:|---:|
| Concentric rings (notebook) | 42/48 → **48/48** | 72/4,800 → **0/4,800** |
| Original order (script) | 43/48 → **48/48** | 23/4,800 → **0/4,800** |

Within each visit order, the revised scans also repeated the exact acquisition sequence and stage assignment. The sum of the 48 median reading counts fell from **87,294 to 87,278**. Eight conditions used fewer readings and 40 kept the same count. For complex Case 11, both ensembles consistently used 879 points. Every scan met the 1% NRMSE target. The maximum input and output NRMSE remained 0.910746% and 0.912590%, respectively.

Individual errors can still change. The largest increase in median output NRMSE occurred in complex Case 3, from 0.092965% to 0.103865%. Scoring both versions on the original 736 × 736 grid gave the same increase to six decimal places. Repeatability here describes the tested coordinates and visit sequences. Floating-point values can still vary, and hardware or measurement noise can affect the outcome.

See the [per-case report](results_qr_pivot/README.md), [recorded routes](results_qr_pivot/routes.csv) and [verification and reproduction instructions](results_qr_pivot/verification/README.md).

### Compare local stopping rules

[The paired benchmark](benchmark_local_refinement.py) compares the original rule with the current controller defaults. Use separate output folders to keep the results from each run.

```bash
python benchmark_local_refinement.py --output rerun/local
python benchmark_local_refinement.py --independent --output rerun/independent
python benchmark_local_refinement.py --paper --output rerun/paper
```

Each scan selects its own points on the `k20` input grid in the original visit order. The paired run reuses simulated readings at shared coordinates and counts each request toward its own scan. The controller sees only the requested readings. Full input and shared `k=10` target grids are used for validation after acquisition. The `--independent` run evaluates each batch separately.

- `comparison.csv` gives Original and Default (Early only) side by side for Tables 24 and 25.
- `policies.csv` records one row per scan. With `--paper` the 12 local scans also run Order only and Revised (both options) for the four-way comparison in Table 26. The primary comparison stays Original versus Default.
- `stages.csv` records the method, readings, bandwidth, prediction NRMSE and interpolation decisions at each stage.

The following local stopping comparison predates the [QR update](#qr-repeatability-over-48-scans). Its default column uses the earlier column selection rule.

| Field | Original readings | Default readings | Saved | Maximum input NRMSE, original → default | Maximum target NRMSE, original → default |
|---|---:|---:|---:|---:|---:|
| Real | 44,093 | 42,869 | 2.78% | 0.89312% → 0.88988% | 0.89359% → 0.89026% |
| Complex | 45,314 | 44,425 | 1.96% | 0.91075% → 0.91075% | 0.91259% → 0.91259% |
| All 48 scans | 89,407 | 87,294 | 2.36% | 0.91075% → 0.91075% | 0.91259% → 0.91259% |

Both policies passed all 48 strict validation checks. Real Case 1 stopped at stage 4 and saved 612 readings per pilot. Its input NRMSE fell to 0.88988% with Multi-KNN and 0.88963% with Multi-RBF. Complex Case 5 stopped at stage 5 and saved 445 and 444 readings, respectively. Its input NRMSE rose from 0.06667% and 0.06854% to 0.22365%. The other 44 paired scans retained their stages, counts and reconstruction errors. Measurement savings alone cannot predict elapsed time. Very small NRMSE values can vary between runs. For example, the real Case 12 Multi-KNN target NRMSE ranged from 0.0000106849% to 0.0000106879% in repeat runs, with stage 4 and 1,445 readings in both.

The default run produced 202 stage records. For complex Case 5 with Multi-RBF, the two stopping rules gave the following results.

| Rule | Final stage | Readings | Final interpolant | Check NRMSE | Input NRMSE | Target NRMSE |
|---|---:|---:|---|---:|---:|---:|
| Default | 5 | 2,864 | Tensor-product cubic | 0.05450% | 0.22365% | 0.22330% |
| Original | 6 | 3,308 | Clough–Tocher | 0.04282% | 0.06854% | 0.06239% |

The 32 fresh probes at stage 5 passed the 0.3% error limit. The estimated bandwidth rose from 13.90365 to 14.01074 cycles per unit length, a change of 0.77% within the 2% limit. The original rule required another stage and 444 more readings. The full-grid errors quantify the accuracy gained by continuing.

### Cubic interpolation and reuse

The script and notebook use `JOINT_CUBIC = "hybrid"` and `JOINT_REUSE = True`. Hybrid uses `make_interp_spline` for cubic fits in stages 1–3 and `RectBivariateSpline` from stage 4 where both axes have at least four nodes. The rectangular spline fits real and imaginary parts separately. The prescribed quintic transfer and Clough–Tocher reconstruction have separate implementations.

Each Hybrid scan sorts the radial frequencies once. Every stage still computes the FFT, spectral energy and frequency cutoff from its current field. Before inserting fresh readings into the spectral field, Hybrid saves the probe predictions. At termination, if the surface is unchanged, it copies the last spectral field and restores those predictions. The controller evaluates the target grid separately.

```bash
mkdir -p rerun
python benchmark_case5_splines.py --rounds 6 --csv rerun/case5.csv
python benchmark_all_splines.py --rounds 6 --csv rerun/splines.csv --summary rerun/splines_summary.csv
python benchmark_hybrid_reuse.py --rounds 6 --csv rerun/reuse.csv --summary rerun/reuse_summary.csv
```

- [Case 5](benchmark_case5_splines.py) and [all 12 cases](benchmark_all_splines.py) disable reuse for all three spline backends to isolate interpolation cost. Six rounds balance the execution order. All three backends stop at stage 5 with 2,864 readings for complex Case 5 with Multi-RBF.
- [The paired Hybrid run](benchmark_hybrid_reuse.py) alternates execution order. Its `original_` and `reuse_` columns refer to reuse off and on. Both runs use the same stopping rule.
- All three drivers inherit `JOINT_EARLY_LOCAL` and `JOINT_ADAPTIVE_ORDER` at run time. Add `--original-policy` to reproduce the earlier minimum stages with prescribed transfer order. CSV trials and summaries record the two switches.

Cubic time includes fitting, grid transfers and evaluation. Scan time includes simulated readings, point selection, spectral analysis, prediction checks and reconstruction on both grids. Reference evaluation, optional refitting and plotting are excluded.

The paper reports the following measurements on macOS 15.5 arm64 with Python 3.12.7, NumPy 1.26.4 and SciPy 1.13.1. The two OpenBLAS versions were 0.3.23.dev and 0.3.21. Timing depends on the hardware and software environment.

| Experiment | Timed runs | Result across the 48 conditions |
|---|---:|---|
| Three cubic backends, reuse off | 864 | Hybrid reduced the sum of median cubic times by 33.66% and scan times by 2.26% relative to `make_interp_spline`. |
| Hybrid with and without reuse | 576 | Reuse reduced the sum of median scan times from 13,248.63 to 8,004.58 ms (39.58%). |

Before the QR update, all 288 reuse pairs agreed on stopping stage, bandwidth and target grid. The measurement sequences agreed in 286 pairs. Case 11 showed two small variations, including one complex Multi-RBF run with 880 versus 883 readings. The largest absolute difference in target NRMSE was 1.37 × 10⁻⁶ percentage points.

**Historical data.** The archived [three-spline report](all_spline_report.md), [reuse report](hybrid_reuse_report.md), [Case 5 three-method trials](case5_hybrid_results.csv) and [two-method trials](case5_spline_results.csv) used the original local stopping rule. The commands above keep new output separate from those files.

### Scan Only timing without a reference

[Scan Only](scan_timing/scan_only/benchmark.py) measures elapsed time from the start of acquisition through the stop decision. It prohibits reference scoring, refitting and post-scan diagnostics during acquisition. Subtract the time inside the reader, including any inserted delay, to obtain the control time `C`. Final map preparation and output-grid evaluation are timed separately. Choose a new results directory for each run.

```bash
python scan_timing/scan_only/benchmark.py rerun/scan_only --rounds 6 --delay-ms 1
python scan_timing/scan_only/summarize.py rerun/scan_only
```

The driver inserts one wait per batch proportional to its size and separately measures a uniform raster for complex Case 5 with Multi-RBF. With `M` readings and effective measurement time `t` per point, the control share is `C / (M t + C)`. The predicted speedup against `N10` uniform readings is `N10 t / (M t + C)`. For complex Case 5 with Multi-RBF, the uniform scan takes 79,524 readings and the adaptive scan takes 2,864. Their ratio gives a speedup limit of 27.77×.

[The threshold experiment](scan_timing/scan_only/threshold_experiment) uses the Scan Only summary to plan additional waits for 1% and 3% control shares. Start with `pilot`, then run `sweep`. Use `extend1`, `extend2` and subsequent extensions until the planner reports that all crossings are bracketed. Finish with `validate`. Generate each plan after the preceding runs finish. Use the same baseline and a fresh trials directory for each study.

```bash
d=scan_timing/scan_only/threshold_experiment
phase=pilot
python "$d/make_plan.py" "$phase" rerun/waits rerun/plans --baseline rerun/scan_only
python "$d/run_waits.py" "rerun/plans/$phase.csv" rerun/waits --baseline rerun/scan_only --workers 16
```

After validation, run `python "$d/analyze.py" rerun/waits rerun/thresholds --baseline rerun/scan_only`. The driver checks the scan source hash against the baseline. For detailed profiling, [core.py](scan_timing/core.py) includes target prediction, [full.py](scan_timing/full.py) adds application diagnostics and refitting, and [selector.py](scan_timing/selector.py) measures the earlier fourth-derivative and local FFT selector separately. These experiments have different timing boundaries.

### Verify scans with and without ground truth

[The validation scripts](results_ground_truth_check/reproduce) run both modes independently, replay the recorded coordinates through the measurement API and compare the resulting maps and acquisition decisions. Use an empty folder to avoid mixing earlier policies with the current defaults. The array files can take substantial disk space.

```bash
export PYTHONPATH="$PWD"
python results_ground_truth_check/reproduce/run_scans.py rerun/ground_truth
python results_ground_truth_check/reproduce/replay.py rerun/ground_truth
python results_ground_truth_check/reproduce/collect.py rerun/ground_truth
```

## Frequency estimation and refitting

`FMAX_MODE` controls extra measurements. `FMAX_REFIT` controls how the regression model uses them. **To prevent extra instrument readings after stage 7, set `FMAX_MODE` to 0 or 1.** Turning off refitting alone still allows frequency probes.

| Value | `FMAX_MODE` | `FMAX_REFIT` |
|---:|---|---|
| 0 | Linear interpolation from existing readings | Keep the seven-stage model |
| 1 | Cubic interpolation from existing readings | Refit using all readings and the original model settings |
| 2 | Check cubic interpolation at new locations and refine if needed | Use an adaptive Multi-RBF refit when eligible, otherwise use option 1 |

Joint Scan uses `FMAX_MODE = 2` and checks fresh points within its stages, subject to `FMAX_BUDGET` (2,048 by default) under both budget settings. With `FMAX_MODE = 2`, the earlier controller initially checks up to 128 new locations. A weighted relative error above 5% triggers further sampling in high-contrast regions and coverage gaps. For that controller, the total number of probes per configuration, including the initial checks, cannot exceed the smallest of `FMAX_BUDGET`, `ceil(0.01 × ny × nx)` and the remaining unmeasured points.

Multi-RBF uses multiple Gaussian widths when the check error exceeds 5% and the initial stride is at least 4. Multi-KNN uses the same refit for options 1 and 2. With no extra readings, the program skips refitting.

`COMPARE_REFIT = True` evaluates alternative fits on the same observations. It adds computation without additional instrument calls. Compare `fmax_refit` with `refit_kind` to see which option the program requested and which it applied. To evaluate only the selected fit, set `COMPARE_REFIT = False` and `REFIT_CSV_PATH = None`.

## Read the results

The command line writes to `results_retrain/` unless you specify `--output`. Notebook results remain in memory unless you set export paths. Use distinct filenames for the CSV exports.

| Command-line output | Notebook setting or result | Contents |
|---|---|---|
| `comparison.csv` | `CSV_PATH` | Selected result for each scan configuration |
| `stages.csv` | `STAGE_CSV_PATH` | New measurements, cumulative counts and thresholds by stage |
| `progress.csv` | `progress` in memory | Completed stages and the final reconstruction |
| `stage_changes.csv` | `stage_change_rows(result)` | One row per consecutive stage pair when `DETAIL_ANALYSIS` is enabled |
| `refit_comparison.csv` | `REFIT_CSV_PATH` | Paired refit results when comparisons are enabled |
| `data/*.npz` | `DATA_DIR` | Coordinates, measured mask, readings, predictions and reconstruction |
| `mode_checks.csv` | `mode_checks` in memory | Agreement between modes for the same function |
| PNG figures | `SHOW_PLOTS` | Paths, frequency diagnostics, field maps and available validation plots |

In the notebook, Section 3 contains the tables. Section 4 shows the final grid above the model's own `k=10` grid. Validation puts ground truth, prediction and absolute error side by side, with separate figures for amplitude and phase. Section 5 compares absolute error with ensemble spread at unmeasured points.

### Optional image changes between stages

Set `DETAIL_ANALYSIS = True` in the first notebook code cell **before scanning**, or pass `detail_analysis=True` to `run_configured()`. Both validation and measurement-only scans use the same diagnostic. Comparing the stored reconstructions requires no extra measurements and leaves the stopping criteria unchanged.

| `DETAIL_ANALYSIS` | `SHOW_PLOTS` | Image-change diagnostics |
|---|---|---|
| `False` (default) | Either | Skip change calculations, timing, columns, files and figures. Standard scan results remain available. |
| `True` | `False` | Compute and report changes in the stage tables and exports. |
| `True` | `True` | Also plot the trend, spatial change maps and stage reconstructions. |

This command runs Multi-RBF on complex Case 5 in measurement-only mode.

```bash
python scan_7stage_retrain.py --option 5 --model 2 --value-type complex --scan-mode 2 --scan-order 1 --detail-analysis --plots --no-compare-refit --output case5_details
```

Use `--no-plots` for numbers only or `--no-detail-analysis` to skip the diagnostics. Use a fresh output folder to avoid confusing earlier plots with new results. In the notebook, Section 3 shows the stage values and Section 5 compares consecutive stages. Call `show_stage_changes(result)` to review a detailed run without taking new measurements.

For consecutive reconstructions $v_{s-1}$ and $v_s$ on the same input grid, `delta_s_pct` is $100\,\lVert v_s-v_{s-1}\rVert_2/\lVert v_{s-1}\rVert_2$. Complex scans also report `delta_amplitude_pct` using the two magnitudes and `delta_phase_mrad` using the RMS of the shortest relative phase in milliradians. Pixels with zero magnitude in either image are excluded from phase comparisons. A small change indicates stability and does not establish accuracy.

Comparisons start at S1 → S2 and exclude the postprocessing row `Final`. A zero previous norm makes the percentage change undefined. Undefined values appear as blank CSV cells or `NaN` in the per-stage NPZ arrays. With detailed analysis enabled, `image_change_s` in `comparison.csv` records the time spent computing the change metrics.

### Which numbers should I compare?

- **Across models**, use `common_*` columns. The first valid comparison grid for a function supplies the same physical coordinates to the other configurations. The `own_*` columns use each model's individual grid.
- **On the input grid**, use `final_*`. The refit table also reports `unmeasured_*` errors on locations the scan skipped. Different models may skip different points.
- **For prediction accuracy**, use `prediction`, the ensemble mean. The `reconstruction` array replaces predictions with readings at sampled locations.
- **For phase**, RMSE uses the shortest angular difference in radians and excludes zero-amplitude cases. Amplitude RMSE has the same units as the measured amplitude.
- **For runtime**, `compute_s` in the refit table includes the shared scan computation, the selected refit and the common-grid prediction. Acquisition, reference scoring and plotting are excluded. Adding all rows would count shared work more than once.

The frequency estimate uses a 2D Hann window and the radial FFT energy after mean removal. The default `ENERGY_FRACTION = 0.99` retains 99% of the non-DC energy. A constant field may have no usable `f_max`. Features missed by every probe can lead to underestimation.

For an axis of length `L`, the comparison grid has `ceil(2 × k × L × f_max) + 1` points including both endpoints. Here `k = 10` is the oversampling factor.

**Measurement avoidance (%) = 100 × (1 − measured points / reference grid points).** Include frequency probes in the measured count. Refitting alone leaves that count unchanged. Avoidance can be negative when the reference grid has fewer points than the scan measured.

### Archived refit example for multiscale defects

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

After the function 5 notebook validation example, inspect the stored results without another scan.

```python
r = get_result(5, mode=1, model=1)
print(r["n_fit"], r["n_fmax_extra"], r["n_train_final"])
print(format_fmax_stats(r))
show_error_vs_sigma(number=5, model=1)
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
