#!/usr/bin/env python3
"""7단계 적응형 KNN 측정과 균일 격자 비교. Python 3.10+, numpy, scipy, matplotlib.

두 모드 모두 동일한 최종 격자 (ny, nx)와 실제 측정 범위를 사용합니다.
    run_scan(True, "complex", shape=(129, 257), x_range=(-2, 4), y_range=(10, 12))
    run_scan(False, "real", (129, 257), x_range=(-2, 4), y_range=(10, 12), read_one=read_one)
실측 함수 read_one(x, y)는 이 범위에 속하는 실제 좌표 한 곳의 값을 반환합니다.

명령행에서 저장된 측정 기록을 다시 분석할 때는 --csv를 사용합니다.
--mode는 두 경우에 공통으로 쓰는 측정값의 자료형입니다.
명령행 실행 예시
    python adaptive_scan.py --mode real --shape 129 257 --bounds -2 4 10 12
    python adaptive_scan.py --mode complex --show
    python adaptive_scan.py --mode real --csv results/real/simulation/measurements.csv
    python adaptive_scan.py --mode complex --csv results/complex/simulation/measurements.csv

CSV는 0부터 시작하는 row,col과 value(실수), real,imag 또는 amplitude,phase_rad(복소수)를
사용합니다. stage 열은 선택 사항입니다. --shape는 행 수, 열 수 순으로 지정합니다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from adaptive_core import (
    DEFAULT_SHAPE,
    OVERSAMPLING_FACTOR,
    ScanGrid,
    FastKNNEnsemble,
    compute_4th_derivative_score,
    compute_local_fft_hf_score,
    select_adaptive_candidates,
    run_adaptive_stages,
    measured_grid_stats,
    uniform_grid_stats,
    format_measurement_stats,
    read_sample_values,
    image_components,
    draw_component,
    label_phase_scale,
    plot_measured_points,
    show_measurement_results,
)

MODES = ("real", "complex")


def run_scan(has_ground_truth: bool, value_type: str, shape=DEFAULT_SHAPE, *,
             x_range=None, y_range=None, read_one=None):
    """입력 범위의 양 끝을 포함하는 (ny, nx) 격자입니다. shape=None이면 실행 중 입력받습니다."""
    if not isinstance(has_ground_truth, bool):
        raise ValueError("HAS_GROUND_TRUTH에는 True 또는 False를 입력하세요.")
    if value_type not in MODES:
        raise ValueError('VALUE_TYPE에는 "real" 또는 "complex"를 입력하세요.')

    if has_ground_truth:
        return scan_with_ground_truth(image_size=shape, mode=value_type, x_range=x_range, y_range=y_range)

    if not callable(read_one):
        raise ValueError("실측 함수가 연결되지 않았습니다. 기존 측정 함수를 read_one(x, y)으로 정의하거나 가져오세요.")
    from measurement_driver import run_live_scan

    return run_live_scan(shape, source="device", mode=value_type, measure_point=read_one,
                         x_range=x_range, y_range=y_range, print_summary=False)


def choose_mode():
    """실행 인수가 없으면 터미널에서 측정값의 자료형을 고릅니다."""
    if sys.stdin is None or not sys.stdin.isatty():
        return "real"
    choices = {"1": "real", "2": "complex", "": "real", "real": "real", "complex": "complex"}
    print("1. real     실수 측정\n2. complex  복소수 측정 (진폭·위상)")
    while True:
        selection = input("자료형 선택 [1/2, 기본 1] > ").strip().lower()
        if selection in choices:
            return choices[selection]
        print("1, 2, real, complex 중 하나를 입력하세요.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="실수 또는 복소수 7단계 적응형 측정과 KNN 예측")
    parser.add_argument("--mode", type=str.lower, choices=MODES, help="측정값 자료형. 생략하면 터미널에서 선택")
    parser.add_argument("--csv", type=Path, help="실측 CSV 파일. 생략하면 합성 데이터로 시뮬레이션")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=2,
        default=DEFAULT_SHAPE,
        metavar=("ROWS", "COLS"),
        help="정답 또는 예측 격자 크기 (기본 257 257)",
    )
    space = parser.add_mutually_exclusive_group()
    space.add_argument("--bounds", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"),
                       help="실제 측정 범위 (기본 0 1 0 1)")
    space.add_argument(
        "--lengths",
        type=float,
        nargs=2,
        metavar=("LX", "LY"),
        help="두 축이 0에서 시작할 때의 가로, 세로 길이",
    )
    parser.add_argument("--stride", type=int, help="시뮬레이션 초기 격자 보폭 (기본 자동, 최대 32)")
    parser.add_argument("--threshold", type=float, default=4.5e-4, help="추가 측정 분산 임계값")
    parser.add_argument("--energy", type=float, default=0.99, help="f_max 추정에 사용할 누적 에너지 비율")
    parser.add_argument("--k", type=int, default=OVERSAMPLING_FACTOR, help="추가 비교용 계수. 회피율 기준은 10으로 고정")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="모드별 결과 폴더를 둘 경로",
    )
    parser.add_argument("--show", action="store_true", help="그림을 저장하고 화면에도 표시")
    args = parser.parse_args(argv)
    try:
        if args.bounds:
            grid = ScanGrid(args.shape, args.bounds[:2], args.bounds[2:])
        else:
            lx, ly = args.lengths or (1.0, 1.0)
            grid = ScanGrid(args.shape, Lx=lx, Ly=ly)
        args.shape, args.lengths = grid.shape, grid.lengths
        args.x_range, args.y_range = grid.x_range, grid.y_range
        if not args.csv:
            args.stride = grid.initial_stride(args.stride)
    except ValueError as exc:
        parser.error(str(exc))
    if args.k < 1 or not 0 < args.energy <= 1:
        parser.error("k는 양의 정수, energy는 0 초과 1 이하여야 합니다.")
    if not args.csv and (not np.isfinite(args.threshold) or args.threshold < 0):
        parser.error("threshold는 0 이상이어야 합니다.")
    if args.mode is None:
        args.mode = choose_mode()
    return args


# 1. 합성 데이터


def generate_synthetic_target(size=DEFAULT_SHAPE, noise_std=0.005, seed=42, mode="real") -> np.ndarray:
    """합성 무늬의 위치와 폭은 전체 측정 범위에 대한 비율로 정의합니다."""
    rng = np.random.default_rng(seed)
    grid = size if isinstance(size, ScanGrid) else ScanGrid(size)
    # 상대 위치 (x-x0)/Lx, (y-y0)/Ly를 인덱스로 계산해 원점과 단위의 영향을 없앱니다.
    x = np.arange(grid.nx) / (grid.nx - 1)
    y = np.arange(grid.ny) / (grid.ny - 1)
    X, Y = np.meshgrid(x, y)

    # (a) 완만한 저주파 배경 (4차 미분이 0에 가깝게 소거해야 하는 영역)
    smooth_bg = 0.25 * np.sin(np.pi * X) * np.cos(np.pi * Y) + 0.15 * X

    # (b) 급격한 단차 경계 (Sharp circular mesa - 4차 미분 반응 영역)
    r_mesa = np.sqrt((X - 0.32) ** 2 + (Y - 0.35) ** 2)
    sharp_mesa = 0.55 / (1.0 + np.exp((r_mesa - 0.14) / 0.008))

    # (c) 국소 고주파 주기 패턴 (High-frequency interference packet - 로컬 FFT 반응 영역)
    env_fringe = np.exp(-((X - 0.70) ** 2 + (Y - 0.68) ** 2) / (2.0 * 0.11**2))
    high_freq_fringe = 0.45 * env_fringe * np.cos(2.0 * np.pi * 22.0 * (X * 0.8 + Y * 0.6))

    # (d) 미세 국소 피크/결함 (Localized narrow defects)
    defect1 = 0.65 * np.exp(-((X - 0.72) ** 2 + (Y - 0.25) ** 2) / (2.0 * 0.018**2))
    defect2 = -0.50 * np.exp(-((X - 0.25) ** 2 + (Y - 0.75) ** 2) / (2.0 * 0.022**2))

    field = smooth_bg + sharp_mesa + high_freq_fringe + defect1 + defect2
    if noise_std > 0:
        field += rng.normal(0.0, noise_std, size=field.shape)

    field = (field - field.min()) / (field.max() - field.min() + 1e-12)
    if mode == "real":
        return field
    if mode != "complex":
        raise ValueError('측정 모드는 "real" 또는 "complex"로 선택하세요.')

    phase = (
        2 * np.pi * (0.85 * X - 0.4 * Y)
        + 0.8 * np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y)
        + 1.5 * np.exp(-((X - 0.72) ** 2 + (Y - 0.25) ** 2) / (2 * 0.055**2))
        + 0.6 * env_fringe * np.sin(2 * np.pi * 22 * (0.8 * X + 0.6 * Y))
    )
    return field * np.exp(1j * phase)


# 2. 적응형 스캔과 앙상블 편차


def component_spreads(members):
    """앙상블 진폭 표준편차와 위상 원형 표준편차(rad)를 구합니다."""
    amplitude = np.abs(members)
    valid = amplitude > 0
    unit = np.divide(members, amplitude, out=np.zeros_like(members), where=valid)
    count = valid.sum(axis=0)
    resultant = np.abs(unit.sum(axis=0)) / np.maximum(count, 1)
    # 방향이 정의되지 않거나 유효한 위상이 하나뿐인 경우 위상 통계에서 제외합니다.
    usable = (count >= 2) & (resultant > np.finfo(float).eps)
    phase_std = np.full(resultant.shape, np.nan)
    phase_std[usable] = np.sqrt(-2 * np.log(np.minimum(resultant[usable], 1)))
    return {"Amplitude": amplitude.std(axis=0), "Phase": phase_std}


def scan_with_ground_truth(image_size=DEFAULT_SHAPE, base_stride=None, var_threshold=4.5e-4, mode="real",
                           *, x_range=None, y_range=None, Lx=None, Ly=None, energy_fraction=0.99):
    """정답 있음. 선택한 좌표의 값만 측정하고 전체 정답은 오차 평가에 사용합니다."""
    grid = ScanGrid(image_size, x_range, y_range, Lx=Lx, Ly=Ly)
    truth = generate_synthetic_target(size=grid, mode=mode)
    print(f"정답 있음  |  1~7단계 적응형 측정  |  {mode}  |  {truth.shape[0]:,}행 × {truth.shape[1]:,}열")

    def sample(stage, coords):
        return truth[tuple(coords.T)]

    def report(record):
        error = record["mu_map"] - truth
        record["rmse"] = float(np.sqrt(np.mean(np.abs(error) ** 2)))
        print(f"  {record['stage']}단계 | 신규 {record['new_measured']:5,d} | "
              f"누적 {record['cum_measured']:6,d} | RMSE {record['rmse']:.5f}")

    scan = run_adaptive_stages(grid, mode, base_stride, var_threshold, sample,
                               on_stage=report, return_members=(mode == "complex"))
    if mode == "complex":
        scan["history"][-1]["component_std"] = component_spreads(scan.pop("members"))
    scan.update(measured_grid_stats(scan["mask"], scan["measured"], *grid.lengths, energy_fraction))
    estimates = image_components(scan["prediction"])
    scores = {}
    for key, reference in image_components(truth).items():
        score = float(component_rmse(component_error(estimates[key], reference, key)))
        scores[key] = score if np.isfinite(score) else None
    return dict(scan, has_ground_truth=True, ground_truth=truth, ensemble_rmse=scores,
                source="simulation", energy_fraction=energy_fraction)


def run_7stage_adaptive_scan(image_size=DEFAULT_SHAPE, base_stride=None, var_threshold=4.5e-4, mode="real",
                             *, x_range=None, y_range=None):
    """기존 호출자가 사용하는 정답, 마스크, 단계 이력, 마지막 후보 통계를 반환합니다."""
    scan = scan_with_ground_truth(image_size, base_stride, var_threshold, mode, x_range=x_range, y_range=y_range)
    return scan["ground_truth"], scan["mask"], scan["history"], scan["last_stats"]


# 3. 기존 측정 파일 처리


def predict_from_measurements(samples, shape, *, mode="real", Lx=None, Ly=None,
                              x_range=None, y_range=None, energy_fraction=0.99):
    """정답 없음. 파일에 기록된 측정값만 사용하며 합성 데이터 생성과 오차 계산은 하지 않습니다."""
    grid = ScanGrid(shape, x_range, y_range, Lx=Lx, Ly=Ly)
    shape = grid.shape
    fields = samples.dtype.names or ()
    if not {"row", "col"}.issubset(fields):
        raise ValueError("CSV에 row, col 열이 필요합니다.")
    if not len(samples):
        raise ValueError("측정 파일에 데이터가 없습니다.")
    coords = np.column_stack((samples["row"], samples["col"]))
    values = read_sample_values(samples, mode)
    if not np.isfinite(values).all() or not np.isfinite(coords).all():
        raise ValueError("측정 좌표와 값에 빈칸 또는 유효하지 않은 숫자가 있습니다.")
    if np.any(coords != np.floor(coords)) or np.any(coords < 0) or np.any(coords >= shape):
        raise ValueError("row와 col은 지정한 격자 안의 0부터 시작하는 정수여야 합니다.")
    coords = coords.astype(int)
    grid.check_positions(samples, coords)
    stages = None
    if "stage" in fields:
        stages = samples["stage"]
        if not np.isfinite(stages).all() or np.any(stages < 1) or np.any(stages != np.floor(stages)):
            raise ValueError("stage에는 1 이상의 정수를 입력하세요.")
        stages = stages.astype(int)

    # CSV의 행 순서가 달라도 FFT 입력값과 측정 위치가 정확히 대응하도록 정렬합니다.
    measured = np.full(shape, np.nan, dtype=values.dtype)
    measured[coords[:, 0], coords[:, 1]] = values
    observed = np.isfinite(measured)
    n_measured = int(observed.sum())
    if n_measured != len(values):
        raise ValueError("중복된 측정 좌표가 있습니다. 한 좌표당 한 값을 입력하세요.")
    stats = measured_grid_stats(observed, measured, *grid.lengths, energy_fraction)

    ensemble = FastKNNEnsemble(random_seed=2026, spacing=(grid.dx, grid.dy))
    ensemble.fit(coords, values, stage=int(stages.max()) if stages is not None else 1)
    prediction, _, _ = ensemble.predict_full_map(shape)
    return {
        "status": "complete", "has_ground_truth": False, "source": "csv", "mode": mode,
        "grid": grid, **grid.metadata(), "energy_fraction": energy_fraction,
        "mask": observed, "measured": measured,
        "prediction": prediction,
        "coords": coords, "coords_xy": grid.xy(coords),
        "stages": stages,
        **stats,
    }


def load_measured_csv(path, shape, *, mode="real", Lx=None, Ly=None,
                      x_range=None, y_range=None, energy_fraction=0.99):
    path = Path(path).expanduser()
    records = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8-sig", ndmin=1)
    result = predict_from_measurements(records, shape, mode=mode, Lx=Lx, Ly=Ly,
                                       x_range=x_range, y_range=y_range, energy_fraction=energy_fraction)
    result["source"] = str(path)
    return result


def scan_summary(result):
    """입력 격자의 kx, ky, k와 두 비율은 final_grid에, 기존 k와 비율은 비교 기준으로 유지합니다."""
    if result["status"] != "complete":
        raise ValueError("측정 완료 후 회피율을 집계할 수 있습니다.")
    keys = ("has_ground_truth", "mode", "source", "shape", "final_grid",
            "x_range", "y_range", "spacing", "lengths", "energy_fraction",
            "oversampling_factor", "f_max", "frequency_note", "grid_k10", "n_total", "n_measured",
            "n_avoided", "measurement_ratio", "avoidance_ratio")
    summary = {key: result[key] for key in keys}
    summary["k"] = summary["oversampling_factor"]
    if result["has_ground_truth"]:
        summary["ensemble_rmse"] = result["ensemble_rmse"]
    return summary


# 4. 실수와 복소수 모드의 그림


def component_error(prediction, reference, name):
    delta = prediction - reference
    if name == "Phase":
        delta = (delta + np.pi) % (2 * np.pi) - np.pi
    return np.abs(delta)


def component_rmse(error):
    valid = np.isfinite(error)
    return np.sqrt(np.mean(error[valid] ** 2)) if valid.any() else np.nan


def plot_scan_results(ground_truth, measured_mask, stage_history, last_stats):
    grid = stage_history[0]["grid"]
    final_recon = stage_history[-1]["mu_map"]
    truth = image_components(ground_truth)
    recon = image_components(final_recon)
    is_complex = np.iscomplexobj(ground_truth)
    rows = 3 if is_complex else 2
    row_height = 1.5 + 3.5 / max(1.0, grid.display_ratio)
    fig, axes = plt.subplots(rows, 3, figsize=(16, row_height * rows), constrained_layout=True)

    if is_complex:
        for row, (name, reference) in enumerate(truth.items()):
            for col, (data, label) in enumerate(
                [(reference, "Ground truth"), (recon[name], "Reconstruction")]
            ):
                ax = axes[row, col]
                im = draw_component(ax, data, name, normalized=True, grid=grid)
                ax.set_title(f"{name} · {label}")
                bar = fig.colorbar(im, ax=ax, fraction=0.046)
                if name == "Phase":
                    label_phase_scale(bar)

            error = component_error(recon[name], reference, name)
            ax = axes[row, 2]
            im = grid.imshow(ax, error, cmap="inferno", vmin=0)
            unit = " rad" if name == "Phase" else ""
            ax.set_title(f"{name} · Absolute error (RMSE {component_rmse(error):.4f}{unit})")
            fig.colorbar(im, ax=ax, fraction=0.046)
        points_ax, complexity_ax, ax_curve = axes[2]
    else:
        abs_err = np.abs(final_recon - ground_truth)
        for ax, data, title, cmap in [
            (axes[0, 0], ground_truth, "Ground truth", "viridis"),
            (
                axes[0, 2],
                final_recon,
                f"Final reconstruction (RMSE {stage_history[-1]['rmse']:.4f})",
                "viridis",
            ),
            (axes[1, 1], abs_err, f"Absolute reconstruction error (max {abs_err.max():.4f})", "inferno"),
        ]:
            im = grid.imshow(ax, data, cmap=cmap)
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.046)
        points_ax, complexity_ax, ax_curve = axes[0, 1], axes[1, 0], axes[1, 2]

    grid.imshow(points_ax, np.abs(ground_truth) if is_complex else ground_truth, cmap="gray", alpha=0.35)
    colors = plt.cm.plasma(np.linspace(0.05, 0.95, len(stage_history)))
    for idx, h in enumerate(stage_history):
        pts = grid.xy(h["new_coords"])
        if len(pts) > 0:
            sz = 18 if h["stage"] == 1 else max(1.5, 9 - h["stage"])
            marker = "s" if h["stage"] == 1 else "."
            points_ax.scatter(
                *pts.T,
                s=sz,
                c=[colors[idx]],
                marker=marker,
                label=f"S{h['stage']} ({len(pts)})",
                alpha=0.85,
            )
    total_m = int(np.sum(measured_mask))
    ratio_m = 100.0 * total_m / ground_truth.size
    points_ax.set_title(f"Measured points ({total_m:,} pts, {ratio_m:.1f}% of input grid)")
    points_ax.legend(loc="upper right", fontsize=7, markerscale=1.4, framealpha=0.85)

    complexity = grid.imshow(complexity_ax, last_stats["complexity_map"], cmap="magma")
    complexity_ax.set_title("4th-derivative + local 2D FFT complexity")
    fig.colorbar(complexity, ax=complexity_ax, fraction=0.046)
    for ax in axes.flat:
        if ax is not ax_curve:
            ax.set(xlabel="x", ylabel="y")

    stages = [h["stage"] for h in stage_history]
    cum_pct = [100.0 * h["cum_measured"] / ground_truth.size for h in stage_history]
    rmses = [h["rmse"] for h in stage_history]

    ax_rmse = ax_curve.twinx()
    ax_curve.bar(stages, cum_pct, color="steelblue", alpha=0.65, width=0.55, label="Cumulative Measured (%)")
    ax_rmse.plot(
        stages, rmses, "o-", color="crimson", linewidth=2.2, markersize=7, label="Reconstruction RMSE"
    )

    ax_curve.set_xlabel("Scan stage")
    ax_curve.set_ylabel("Cumulative Measured Pixels (%)", color="steelblue")
    ax_rmse.set_ylabel("RMSE", color="crimson")
    ax_curve.set_xticks(stages)
    ax_curve.set_title("Input grid coverage vs. reconstruction RMSE")
    ax_curve.grid(True, linestyle="--", alpha=0.4)

    return fig


def plot_stage_progression(ground_truth, stage_history):
    grid = stage_history[0]["grid"]
    components = [image_components(h["mu_map"]) for h in stage_history]
    for name, reference in image_components(ground_truth).items():
        height = 2.0 + 6.8 / max(1.0, grid.display_ratio)
        fig, axes = plt.subplots(2, 4, figsize=(16, height), constrained_layout=True)
        unit = " rad" if name == "Phase" else ""
        if name != "Value":
            fig.suptitle(f"{name} · Reconstruction by stage", fontsize=15, fontweight="bold")
        for ax, h, fields in zip(axes.flat, stage_history, components):
            data = fields[name]
            draw_component(ax, data, name, normalized=True, grid=grid)
            pts = grid.xy(h["new_coords"])
            if len(pts):
                ax.scatter(*pts.T, s=3.5, c="red", alpha=0.7)
            pct = 100.0 * h["cum_measured"] / ground_truth.size
            rmse = component_rmse(component_error(data, reference, name))
            ax.set_title(
                f"Stage {h['stage']} (stride={h['stride']})\n"
                f"+{len(pts)} pts ({pct:.1f}% of input grid) | RMSE: {rmse:.4f}{unit}",
                fontsize=9.5,
            )
            ax.axis("off")

        ax_gt = axes.flat[-1]
        draw_component(ax_gt, reference, name, normalized=True, grid=grid)
        ax_gt.set_title("Ground truth" if name == "Value" else f"{name} · Ground truth")
        ax_gt.axis("off")
        yield name, fig


def plot_error_vs_ensemble_std(ground_truth, measured_mask, stage_history, n_bins=20):
    """미측정 위치에서 성분별 절대 오차와 앙상블 표준편차를 비교합니다."""
    final = stage_history[-1]
    if measured_mask.all():
        print("모든 픽셀을 측정하여 비교할 미측정 픽셀이 없습니다.")
        return
    truth = image_components(ground_truth)
    prediction = image_components(final["ensemble_mean"])
    spreads = (
        final["component_std"] if np.iscomplexobj(ground_truth) else {"Value": np.sqrt(final["var_map"])}
    )
    fig, axes = plt.subplots(
        len(truth), 2, squeeze=False, figsize=(12, 5 * len(truth)), constrained_layout=True
    )
    fig.suptitle(
        f"Absolute error vs. ensemble standard deviation  ·  Stage {final['stage']}",
        fontsize=15,
        fontweight="bold",
    )
    for (ax, trend), (name, reference) in zip(axes, truth.items()):
        error = component_error(prediction[name], reference, name)
        sigma = spreads[name]
        keep = ~measured_mask & np.isfinite(sigma) & np.isfinite(error)
        if not keep.any():
            ax.set_title(f"{name} · No valid samples")
            ax.axis("off")
            trend.axis("off")
            continue
        plot_component_spread(ax, trend, sigma[keep], error[keep], name, n_bins)

    return fig


def plot_component_spread(ax, trend, sigma, error, name, n_bins):
    # 표준편차가 같은 픽셀은 한 구간에 모으고 빈 구간은 건너뜁니다.
    edges = np.unique(np.quantile(sigma, np.linspace(0, 1, n_bins + 1)))
    group = np.searchsorted(edges[1:-1], sigma, side="right")
    stats_by_bin = []
    for i in np.unique(group):
        keep = group == i
        errors = error[keep]
        p10, p90 = np.percentile(errors, [10, 90])
        stats_by_bin.append((sigma[keep].mean(), errors.mean(), p10, p90))
    mean_sigma, mae, low, high = np.array(stats_by_bin).T

    r = np.corrcoef(sigma, error)[0, 1] if np.ptp(sigma) and np.ptp(error) else None
    r_text = f"{r:.3f}" if r is not None else "N/A"
    label = {"Value": "실수", "Amplitude": "진폭", "Phase": "위상 (rad)"}[name]
    print(
        f"{label} | 미측정 픽셀 {error.size:,}개 | 평균 절대 오차 {error.mean():.5f} | "
        f"평균 표준편차 {sigma.mean():.5f}"
    )
    print(f"피어슨 상관계수 r = {r_text} | 절대 오차가 표준편차보다 큰 비율 {np.mean(error > sigma):.2%}")

    prefix = {"Value": "", "Amplitude": "Amplitude · ", "Phase": "Phase (rad) · "}[name]
    ylabel = {
        "Value": "Absolute error",
        "Amplitude": "Absolute amplitude error",
        "Phase": "Absolute wrapped phase error (rad)",
    }[name]
    ax.scatter(sigma, error, s=6, linewidths=0, alpha=0.27, color="#166798", rasterized=True)
    ax.set_title(f"{prefix}Unmeasured pixels (n = {error.size:,})", loc="left", pad=10)
    ax.text(0.97, 0.95, f"Pearson r = {r_text}", transform=ax.transAxes, ha="right", va="top")
    ax.set_xlabel(r"Ensemble standard deviation $\sigma$")

    trend.set_title(f"{prefix}Error by standard deviation ({len(mae)} groups)", loc="left", pad=10)
    trend.fill_between(mean_sigma, low, high, color="#BADDEB", alpha=0.72, label="10th–90th percentile")
    trend.plot(mean_sigma, mae, "o-", color="#066283", ms=4, lw=2, label="Mean absolute error")
    trend.set_xlabel(r"Mean $\sigma$ in each group")

    for panel in (ax, trend):
        panel.set_ylabel(ylabel)
        panel.set_axisbelow(True)
        panel.grid(True, color="#E5E9EF", linewidth=0.7)
        panel.spines[["top", "right"]].set_visible(False)
        panel.set_xlim(left=0)
        panel.set_ylim(bottom=0)
        end = min(panel.get_xlim()[1], panel.get_ylim()[1])
        panel.plot([0, end], [0, end], "--", lw=1.6, color="#C24B21", label=r"Error = $\sigma$")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.91), frameon=False)
    trend.legend(loc="upper left", frameon=False)


def plot_ground_truth_and_ensemble_mean(ground_truth, stage_history):
    """전체 픽셀의 앙상블 회귀 평균을 정답과 같은 색상 척도로 비교합니다."""
    final = stage_history[-1]
    grid = final["grid"]
    truth = image_components(ground_truth)
    predicted = image_components(final["ensemble_mean"])
    fig, axes = plt.subplots(
        len(truth),
        2,
        squeeze=False,
        figsize=(12, (1.0 + 4.8 / max(1.0, grid.display_ratio)) * len(truth)),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for row, (name, reference) in enumerate(truth.items()):
        error = component_error(predicted[name], reference, name)
        prefix = "" if name == "Value" else f"{name} · "
        unit = " rad" if name == "Phase" else ""
        scores = f"RMSE {component_rmse(error):.5f}{unit}"
        panels = [
            (reference, "Ground truth", f"{grid.nx:,} × {grid.ny:,} points"),
            (predicted[name], "KNN ensemble mean", scores),
        ]
        for ax, (data, title, detail) in zip(axes[row], panels):
            im = draw_component(ax, data, name, normalized=True, grid=grid)
            if grid.aspect_ratio < 1:
                ax.set_title(f"{prefix}{title}\n{detail}", fontsize=11, pad=10)
            else:
                ax.set_title(prefix + title, loc="left", fontsize=12, fontweight="bold", pad=10)
                ax.set_title(detail, loc="right", fontsize=10, pad=10)
            ax.spines[:].set_linewidth(0.6)
        axes[row, 0].set_ylabel("y")
        bar = fig.colorbar(
            im,
            ax=axes[row],
            pad=0.025,
            shrink=0.9,
            label={"Value": "Normalized value", "Amplitude": "Amplitude", "Phase": "Phase (rad)"}[name],
        )
        if name == "Phase":
            label_phase_scale(bar)

    for ax in axes[-1]:
        ax.set_xlabel("x")
    return fig


# 5. 실행과 결과 저장


def export_measurements(path, history):
    """측정 순서와 원래 측정값을 --csv에서 읽을 수 있는 형식으로 저장합니다."""
    coords = np.vstack([h["new_coords"] for h in history])
    xy = history[0]["grid"].xy(coords)
    stages = np.repeat([h["stage"] for h in history], [h["new_measured"] for h in history])
    values = history[-1]["mu_map"][tuple(coords.T)]
    if np.iscomplexobj(values):
        columns = (coords, values.real, values.imag, stages, xy)
        header = "row,col,real,imag,stage,x,y"
        fmt = ["%d", "%d", "%.17g", "%.17g", "%d", "%.17g", "%.17g"]
    else:
        columns = (coords, values, stages, xy)
        header = "row,col,value,stage,x,y"
        fmt = ["%d", "%d", "%.17g", "%d", "%.17g", "%.17g"]
    np.savetxt(path, np.column_stack(columns), fmt=fmt, delimiter=",", header=header, comments="")


def save_figure(fig, path, show):
    if fig is not None:
        fig.savefig(path, dpi=160, bbox_inches="tight")
        if not show:
            plt.close(fig)


def simulation(args, out):
    result = scan_with_ground_truth(args.shape, args.stride, args.threshold, args.mode,
                                    x_range=args.x_range, y_range=args.y_range, energy_fraction=args.energy)
    truth, mask = result["ground_truth"], result["mask"]
    history, stats = result["history"], result["last_stats"]
    export_measurements(out / "measurements.csv", history)
    save_figure(plot_ground_truth_and_ensemble_mean(truth, history), out / "comparison.png", args.show)
    points = plot_measured_points(mask, history)
    save_figure(points, out / "measured_points.png", args.show)
    save_figure(plot_scan_results(truth, mask, history, stats), out / "dashboard.png", args.show)
    save_figure(plot_error_vs_ensemble_std(truth, mask, history), out / "error_vs_std.png", args.show)
    for component, fig in plot_stage_progression(truth, history):
        save_figure(fig, out / f"stages_{component.lower()}.png", args.show)
    return result


def measured_data(args, out):
    """장비 측정 파일만 사용하며 정답 데이터나 합성 필드를 생성하지 않습니다."""
    result = load_measured_csv(args.csv, args.shape, mode=args.mode, x_range=args.x_range,
                               y_range=args.y_range, energy_fraction=args.energy)
    save_figure(show_measurement_results(result), out / "predicted_and_measured.png", args.show)
    return result


def main(argv=None):
    args = parse_args(argv)
    if not args.show:
        plt.switch_backend("Agg")
    plt.rcParams.update({"axes.grid": False, "figure.dpi": 110})
    source = "csv" if args.csv else "simulation"
    out = args.output / args.mode / source
    print(f"{'정답 없음' if args.csv else '정답 있음'} | 자료형 {args.mode} | 입력 {args.csv or '시뮬레이션'}")
    try:
        out.mkdir(parents=True, exist_ok=True)
        run = measured_data if args.csv else simulation
        result = run(args, out)
        summary = scan_summary(result)
        print(format_measurement_stats(summary))
        if summary["f_max"] is not None and args.k != OVERSAMPLING_FACTOR:
            grid = uniform_grid_stats(summary["f_max"], summary["n_measured"], *args.lengths, k=args.k)
            summary[f"grid_k{args.k}"] = grid
            print(f"추가 비교 k={args.k} | 격자 {grid['total']:,}점 | 측정 비율 {grid['ratio']:.4%}")
        np.save(out / "prediction.npy", result["prediction"], allow_pickle=False)
        (out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError) as exc:
        print(f"실행 오류  {exc}", file=sys.stderr)
        return 1

    print(f"결과 폴더  {out.resolve()}")
    if args.show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
