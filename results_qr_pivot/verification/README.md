# Verify the QR comparison

Run the commands from the repository root with Python assertions enabled. The published comparison used Python 3.12.7, NumPy 1.26.4 and SciPy 1.13.1 on macOS arm64 with single-threaded OpenBLAS in each worker.

## Inspect the saved runs

```sh
python3 -m pip install numpy scipy matplotlib threadpoolctl
python3 results_qr_pivot/verification/collect_results.py
python3 results_qr_pivot/verification/validate_qr.py
```

The first check recomputes the two summary tables from the 19,200 independent scans, verifies the 96 additional scans with fixed readings and checks all 164 stored routes. It reads the archived CSV and NPZ files without running the scanner. The second check compares the notebook and script functions, tests ties and scale invariance and compares 200 full-rank matrices with SciPy. It also replays the 36 real and complex QR inputs recorded in the earlier Case 7 and Case 11 investigation.

To exercise the complete notebook in memory with and without ground truth and with both settings of `DETAIL_ANALYSIS`, run the following commands. This test uses Cases 7 and 11 and both ensembles. The notebook on disk stays unchanged.

```sh
python3 -m pip install nbformat ipython
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python3 results_qr_pivot/verification/notebook_smoke.py
```

## Repeat the experiment

The driver reads [the baseline](https://github.com/inholeegithub/adaptive_grid_knn_ensemble/commit/a81edcd95a2f6ff85cf7523a4717b3743962c756) from the local Git history and compares it with the checked-out script. Use a checkout containing that commit. The driver writes into a fresh temporary directory and prints its location. Copy the results elsewhere to keep them.

```sh
sh results_qr_pivot/verification/reproduce.sh smoke
sh results_qr_pivot/verification/reproduce.sh full
```

Choose `smoke` for one pass through every condition and visit order with each version. Only `full` measures repeatability over 100 runs. The first 20 repetitions use five workers. The remaining 80 split Cases 1–5 and 6–12 across eight and five workers, respectively. Each version uses the same schedule. A separate batch compares 48 pairs on the concentric path using identical readings at shared coordinates.

For the independent runs, the controller requests fresh sensor evaluations and the audit receives the reference grids only after acquisition. Both implementations use the same input reference. Each output is evaluated on its native grid and on the baseline output grid when the shapes differ. Numerical libraries and memory allocation can affect the observed frequencies of individual coordinate sets.

## Read the data

- [comparison.csv](../comparison.csv) contains 48 conditions per visit order. `before` and `after` correspond to `original` and `revised`. Reading counts and error estimates are medians. Error columns are percentages. The suffix `_span` gives maximum minus minimum in percentage points.
- [trials.csv](../trials.csv) uses `mask` to identify the sorted set of input positions and `path` to identify the ordered sequence with stage numbers. `order=1` selects concentric rings and `order=0` the original order. [fixed_values.csv](../fixed_values.csv) contains the separate fixed-reading comparisons.
- [routes.csv](../routes.csv) gives the frequencies of the 162 routes observed in independent runs. [routes.npz](../routes.npz) also contains two routes unique to the fixed-reading controls. Use `path` from either trial file, or `route` from the route table, to index the NPZ file. Column one contains the zero-based row-major input index. Column two contains the stage. Recover the row and column with `np.divmod(indices, nx)`.
- [qr_inputs.npz](../qr_inputs.npz) groups arrays by a shared suffix. The prefixes `A_`, `x_`, `y_` and `piv_` denote the QR input, column coordinates, row coordinates and recorded baseline pivots.

The tested source files have the following SHA-256 checksums.

```text
ac264dfe77662bf1969b79bcd22d4431d803d13d0bb8bebf6892516f9df64cdc  baseline script
54a756bb2021cbccc683889c24dbfb78146dc03387ac8fa28b418c603de98e45  revised script
0f1f7cfd56b86ae9bb77e86e0b95b9ed450e496cf0856b6f885175352e02ea26  revised notebook
```
