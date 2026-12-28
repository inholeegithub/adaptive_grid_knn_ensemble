"""Check rectangular Joint Scan runs, using simulations only and one regression model per run."""

import argparse
import csv
import gc
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

import scan_7stage_retrain as scan


WINDOWS = {"16x9": ((0.5 - 8 / 9, 0.5 + 8 / 9), (0.0, 1.0)), "4x6": ((0.0, 1.0), (-0.25, 1.25))}
MAPS = ("prediction", "prediction_k10", "accelerated_final", "accelerated_k10")


def check_transform(grid, rc, features):
    if features.method != "isotropic":
        raise AssertionError("The default metric must preserve physical distances.")
    xy = grid.xy(rc)
    origin = [grid.x[0], grid.y[0]]
    expected = (xy - origin) / max(grid.lengths)
    result = features.transform(rc)[:, ::-1]
    np.testing.assert_allclose(result, expected, atol=1e-13)
    np.testing.assert_allclose(features.transform_xy(xy), result, atol=1e-13)
    np.testing.assert_allclose(features.inverse_xy(result), xy, atol=1e-13)
    return result[:, ::-1]


def observe_fit(cls, records):
    original = cls.fit

    def fit(model, coords, values, stage=1):
        result = original(model, coords, values, stage=stage)
        expected = check_transform(model.grid, coords, model.features)
        if cls is scan.FastKNNEnsemble:
            actual = model.models[0]["tree"].data
        else:
            actual = model.coords
        np.testing.assert_allclose(actual, expected, atol=1e-13)
        records.append((cls.__name__, stage, len(coords)))
        return result

    return fit


def check_output(item):
    grid = item["grid"]
    target = item["prediction_grid_k10"]
    if (target.x_range, target.y_range) != (grid.x_range, grid.y_range):
        raise AssertionError("The prediction range differs from the acquisition range.")
    for length, n in zip(grid.lengths, (target.nx, target.ny)):
        if n != scan._axis_count(length, 20 * item["f_max"]):
            raise AssertionError("Unexpected target shape.")
    for key in MAPS:
        g = target if key.endswith("k10") else grid
        if item[key].shape != g.shape or not np.isfinite(item[key]).all():
            raise AssertionError(f"Invalid {key} map.")
    check_transform(grid, item["coords"], item["model"].features)
    np.testing.assert_allclose(grid.xy(item["coords"]), item["coords_xy"])
    np.testing.assert_array_equal(np.column_stack(grid.indices(*item["coords_xy"].T)), item["coords"])
    for g, key in ((grid, "prediction"), (target, "prediction_k10")):
        rows = np.array([0, 0, g.ny // 2, g.ny - 1, g.ny - 1])
        cols = np.array([0, g.nx - 1, g.nx // 2, 0, g.nx - 1])
        if g is grid:
            rc = np.column_stack((rows, cols))
        else:
            rc = np.column_stack(
                (np.linspace(0.0, grid.ny - 1, g.ny)[rows], np.linspace(0.0, grid.nx - 1, g.nx)[cols])
            )
        raw = item["model"].predict_points(rc)[0]
        np.testing.assert_allclose(raw, item[key][rows, cols], rtol=1.0e-6, atol=1.0e-8)


def execute(aspect, case, kind, model_id, mode):
    xr, yr = WINDOWS[aspect]
    fits, live = [], []
    factory = scan.make_reader

    def monitored(*args, **kwargs):
        read, meta = factory(*args, **kwargs)

        def sensor(x, y):
            live.append(np.column_stack((x, y)))
            return read(x, y)

        return sensor, meta

    def forbidden(*args, **kwargs):
        raise AssertionError("A reference routine was called during measurement-only execution.")

    with ExitStack() as stack:
        if mode == 2:
            stack.enter_context(patch.object(scan, "make_reader", monitored))
            for key in ("_fill_reference", "_score_scan", "_reference_k10", "estimate_ground_truth_f_max"):
                stack.enter_context(patch.object(scan, key, forbidden))
        for cls in (scan.FastKNNEnsemble, scan.MultiRBFEnsemble):
            stack.enter_context(patch.object(cls, "fit", observe_fit(cls, fits)))
        report = scan.run_configured(
            option=case,
            value_type=kind,
            scan_mode=mode,
            regression_model=model_id,
            functions={},
            function_modes={},
            x_range=xr,
            y_range=yr,
            shape="k20",
            compare_refit=False,
            fmax_refit=2,
            verbose=False,
            csv_path=None,
            stage_csv_path=None,
            data_dir=None,
            refit_csv_path=None,
        )
    item = next(scan.iter_scans(report["experiments"]))[-1]
    if mode == 2:
        if item["has_ground_truth"] or "ground_truth" in item or "ground_truth_k10" in item:
            raise AssertionError("Reference fields are present in measurement-only mode.")
        np.testing.assert_array_equal(np.vstack(live), item["coords_xy"])
    elif not item["has_ground_truth"]:
        raise AssertionError("Missing validation reference.")
    check_output(item)
    if (item["grid"].x_range, item["grid"].y_range) != (xr, yr):
        raise AssertionError("The physical window changed.")
    if not item["refit_kind"] or fits[-1][2] != item["n_measured"]:
        raise AssertionError("Expected a refit with all observations.")
    return item, fits


def compare(aspect, case, kind, model):
    with tempfile.TemporaryDirectory() as folder:
        pure, fits = execute(aspect, case, kind, model, 2)
        route = pure["coords"].copy()
        stages = pure["stages"].copy()
        values = pure["measured"][tuple(route.T)]
        stop, freq = pure["stop_reason"], pure["f_max"]
        for key in MAPS:
            np.save(Path(folder) / key, pure[key])
        del pure
        gc.collect()
        valid, validation_fits = execute(aspect, case, kind, model, 1)
        g, t = valid["grid"], valid["prediction_grid_k10"]
        row = dict(
            window=aspect,
            case=case,
            kind=kind,
            model=valid["model_name"],
            scaling=g.regression_scaling,
            x0=g.x[0],
            x1=g.x[-1],
            y0=g.y[0],
            y1=g.y[-1],
            nx=g.nx,
            ny=g.ny,
            out_nx=t.nx,
            out_ny=t.ny,
            pilot=valid["history"][0]["cum_measured"],
            before_refit=valid["n_fit"],
            after_refit=valid["n_train_final"],
            measured_pure=len(route),
            measured_valid=valid["n_measured"],
            stages=len(valid["history"]),
            stop=valid["stop_reason"],
            f_max=valid["f_max"],
            same_fits=fits == validation_fits,
            same_route=np.array_equal(route, valid["coords"]),
            same_stages=np.array_equal(stages, valid["stages"]),
            same_readings=np.array_equal(values, valid["measured"][tuple(route.T)]),
            same_stop=stop == valid["stop_reason"],
            same_frequency=freq == valid["f_max"],
            validation_target_pct=100 * valid["audit"]["nrmse_k10"],
        )
        for key in MAPS:
            old = np.load(Path(folder) / (key + ".npy"), mmap_mode="r")
            new = valid[key]
            row["same_" + key] = old.shape == new.shape and np.array_equal(old, new)
            row["relative_l2_" + key] = scan._relative_error(old, new) if old.shape == new.shape else None
            del old
    row["output_delta_pct"] = 100 * row["relative_l2_accelerated_k10"]
    row["validation_le_1pct"] = row["validation_target_pct"] <= 1.0
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=WINDOWS, required=True)
    parser.add_argument(
        "--cases", type=int, nargs="+", choices=scan.BENCHMARK_IDS, default=scan.BENCHMARK_IDS
    )
    parser.add_argument("--models", type=int, nargs="+", choices=(1, 2), default=(1, 2))
    parser.add_argument("--kinds", nargs="+", choices=scan.BENCHMARK_MODES, default=scan.BENCHMARK_MODES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = None
        for case in args.cases:
            for kind in args.kinds:
                for model in args.models:
                    print("Starting", args.window, case, kind, model, flush=True)
                    row = compare(args.window, case, kind, model)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(
                        "Completed",
                        row["measured_valid"],
                        row["validation_target_pct"],
                        [k for k, v in row.items() if k.startswith("same_") and not v],
                        flush=True,
                    )
                    for key in ("same_fits", "same_route", "same_stages", "same_stop", "same_frequency"):
                        if not row[key]:
                            raise AssertionError(f"{case} {kind} {model} failed {key}")
                    gc.collect()


if __name__ == "__main__":
    main()
