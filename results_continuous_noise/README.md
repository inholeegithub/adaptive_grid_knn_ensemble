# Noise-dependent smoothing and stopping

The comparison follows Section 3.5 of the paper. Complex cases 6–12 use Multi-RBF, QR spectral smoothing, concentric visits, grid adjustment and the measurement budget. The reference rule is the paper's **Filtered** configuration (`stagewise`) with the 0.1% Stage 2 tolerance. The program still defaults to `low_noise_only`.

## Run the new option

Set these values in the first notebook code cell or the Python settings.

```python
JOINT_STOPPING = "continuous_noise"
SIGNAL_MODE = "legacy"
ADAPTIVE_STAGE3_GRID = True
JOINT_SMOOTHING = "qr"
BUDGET_CONTROL = True
REGRESSION_MODEL = 2
SCAN_ORDER = 1
```

The CLI accepts `--joint-stopping continuous_noise`. For simulated noise, enable `RUN_NOISE_SWEEP` in the last notebook cell to run the primary comparison, or use the following commands from the project root. The command-line experiment runs all three seed groups. Pass the same optional `--output DIRECTORY` to both scripts to store a new run separately.

```sh
python3 -m unittest results_continuous_noise.test_continuous_noise
python3 results_continuous_noise/compare.py --workers 4
python3 results_continuous_noise/plot.py
```

For one field, call `noise_benchmark(9, trials=5, snr_db=35, model=2, scan_order=1, signal_mode="legacy", smoothing="qr", budget_control=True, joint_stopping="continuous_noise", adaptive_stage3_grid=True)`. The simulator defaults to 40 dB. It passes only the requested noisy samples to the controller. The clean reference sets the simulated noise scale and supplies the external evaluation grids.

## Paired results

Each cell reads **existing → continuous** for the primary seed group (202600). Each SNR has five trials per case, giving 35 pairs. The measurement total includes every validation site. The remaining measurements and grid-specific metrics are medians over individual scans. A joint pass at $k$ requires both $A_k\ge 50\%$ and $\mathrm{NRMSE}_k\le 1\%$ on the same scan, regardless of its internal stop reason.

| SNR (dB) | Total readings | Median readings | A₅ (%) | A₁₀ (%) | NRMSE₅ (%) | NRMSE₁₀ (%) | Joint 5 (%) | Joint 10 (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 121,988 → 50,874 | 3,389 → 1,497 | 5.61 → 58.02 | 75.60 → 89.25 | 4.2796 → 0.8018 | 4.2849 → 0.8000 | 0.0 → 57.1 | 0.0 → 85.7 |
| 35 | 85,743 → 48,953 | 3,215 → 1,370 | 10.20 → 58.42 | 77.18 → 89.33 | 2.3204 → 0.4735 | 2.3171 → 0.4726 | 31.4 → 71.4 | 45.7 → 100.0 |
| 40 | 46,648 → 46,648 | 1,305 → 1,305 | 63.18 → 63.18 | 90.63 → 90.63 | 0.3660 → 0.2950 | 0.3681 → 0.2960 | 71.4 → 71.4 | 100.0 → 100.0 |
| 45 | 68,473 → 46,648 | 1,369 → 1,305 | 56.86 → 63.18 | 89.02 → 90.63 | 0.2307 → 0.1989 | 0.2336 → 0.1995 | 60.0 → 71.4 | 88.6 → 100.0 |
| 50 | 73,189 → 46,648 | 1,364 → 1,305 | 62.28 → 63.18 | 90.25 → 90.63 | 0.4129 → 0.1277 | 0.4134 → 0.1288 | 68.6 → 71.4 | 85.7 → 100.0 |

![Paired measurements, convergence, avoidance, NRMSE and joint pass rates](noise_comparison.png)

Across the primary 175 pairs the reading count fell from 396,041 to 239,771 (39.46%). At 40 dB both used 46,648 readings. The median NRMSE at $k=10$ fell by 19.58% relative to the existing filter. At 30 dB the controller confirmed 19 of 35 new scans and external checks found 30 of 35 met both targets at $k=10$.

Cases 8 and 9 missed the $k=5$ avoidance target at every SNR. Half of their reference grids allows at most 1,300 and 1,352 readings. The fit, validation and earlier off-grid sites together required at least 1,369 and 1,370. Case 12 missed the 1% accuracy target on both grids in all five trials at 30 dB. Its median NRMSE at $k=10$ was 1.5280%.

| SNR (dB) | Median fitted noise (%) | Median weight | Median corrected limit (%) | Extra batches out of 35 | Confirmed scans out of 35 |
|---:|---:|---:|---:|---:|---:|
| 30 | 3.236 | 0.913 | 0.960 | 22 | 0 → 19 |
| 35 | 1.820 | 0.768 | 0.888 | 12 | 16 → 32 |
| 40 | 1.024 | 0.512 | 0.745 | 0 | 35 → 35 |
| 45 | 0.576 | 0.249 | 0.563 | 0 | 27 → 35 |
| 50 | 0.324 | 0.095 | 0.420 | 0 | 28 → 35 |

## Computation

- **Selection.** The existing filter requires both central profile residuals to fall between 0.5% and 2% of the pilot RMS. The new option requires both to exceed the Stage 2 threshold (0.1% by default), agree within a factor of three and fit on a lattice at least as dense as the profiles. Nonnegative real profiles also undergo a power-profile check. The mode and budget restrictions still apply. Other routes follow the shared stagewise rules.
- **Strength.** On the $33\times33$ fitting grid, let $V$ denote the observations and $B$ the $21\times21$ Fourier block in orthonormal coordinates. With $P(V)$ the projection, estimate $\hat\sigma=\|V-P(V)\|_F/\sqrt{33^2-21^2}$ and $r=\hat\sigma/\mathrm{RMS}(V)$. Set $w=r^2/(r^2+0.01^2)$. The reconstruction mixes whole-block shrinkage with weight $1-w$ and component shrinkage with weight $w$. Each axis is split into its centered even subspace and its orthogonal complement. All four blocks are retained. For each $m\times n$ block the shrunk singular values are $\sqrt{\max(0,d^2-(\sqrt m+\sqrt n)^2\hat\sigma^2)}$.
- **Stopping.** The corrected error tolerance is $\sqrt{(1-w)\min(b,c)^2+w c^2}$ with ordinary and secondary limits $b=0.003$ and $c=0.01$. After 96 fresh probes at Stage 3 and 96 at Stage 4, the controller checks the pooled, noise-corrected residual and requires a frequency change of at most 2%. For validation values $z_i$, prediction errors $e_i$ and tolerance $t$, the power margin is $|e_i|^2-t^2|z_i|^2-(1-t^2)\hat\sigma^2$. If its mean is within one empirical standard error of zero, the fit and noise estimate remain frozen and Stage 5 requests 192 more sites. The final test uses all 384 checks. Failed or incomplete checks do not confirm convergence. This margin is a heuristic.
- **Scoring.** On the uniform grid defined by the clean-field bandwidth for each $k$, $A_k=100(1-M/N_k)$ and $\mathrm{NRMSE}_k=100\|\hat u-u\|_2/\|u\|_2$. Both grids use the same $M$ readings. The estimator never receives the nominal SNR. For field $j$ and trial $n$, the simulator seeds NumPy with `seed_base + 10*j + n`. Each method sees the same complex Gaussian field, scaled to nominal RMS $10^{-\mathrm{SNR}/20}$ times the clean field RMS. The five levels reuse the same standardized noise within a trial.

## Repeatability and scope

The repeat group (302600) and the additional noise group (402600) use the same seven fields. The latter was evaluated after the decision rules were fixed. In that group the joint counts increased from 80 to 120 of 175 at $k=5$ and from 112 to 170 at $k=10$. Across the three groups the total fell from 1,203,010 to 719,505 readings. None of the 459 confirmed new scans exceeded 1% on either grid. These tests cover simulated white Gaussian noise on seven fields. The change combines routing, shrinkage, tolerance adjustment and extra validation, so the comparison cannot isolate their individual effects.

[Individual scans](trials.csv) · [SNR summary](summary.csv) · [Per-case results](by_case.csv) · [Environment](environment.json)

The CSV files express errors and avoidance in percent. The scan history stores fractional tolerances. Empty fitted-noise and weight fields indicate that the new estimator did not run. The `false_stops` column counts internally confirmed scans exceeding 1% on at least one evaluation grid.
