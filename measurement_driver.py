#!/usr/bin/env python3
"""장비 또는 단계별 CSV 응답으로 수행하는 1~7단계 적응형 실측.

run_live_scan(257, source="device", x_range=(-2, 4), y_range=(10, 12), measure_point=read_one)
run_live_scan((129, 257), source="device", mode="complex",
              session="live_runs/sample_002", measure_point=read_one)
run_live_scan(257, source="csv", session="live_runs/sample_001")

read_one(x, y)는 해당 위치에서 유한한 실수 또는 복소수 하나를 반환합니다.
함수를 직접 호출할 때 session=None이면 파일 없이 매번 새로 측정합니다.
세션 폴더를 지정하면 기록을 저장하고 중단한 측정을 이어서 진행합니다.
"""

from __future__ import annotations

import csv
import io
import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from adaptive_core import (
    draw_measured_points,
    format_measurement_stats,
    image_components,
    label_phase_scale,
    measured_grid_stats,
    read_sample_values,
    ScanGrid,
    run_adaptive_stages,
)

STAGES = 7
POINT_COLUMNS = ("stage", "row", "col", "x", "y")


def _write_json(path, data):
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _write_text(path, text)


def _write_text(path, text):
    # 장비가 아직 작성 중인 요청을 읽지 않도록 완성된 파일만 공개합니다.
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="")
    temp.replace(path)


@contextmanager
def _session(folder, config):
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / ".running"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise RuntimeError(f"{folder} 사용 중입니다. 강제 종료한 경우 실행 중인 작업이 없는지 확인한 후 .running을 지우세요.") from None
    try:
        manifest = folder / "session.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            # 범위 입력 도입 전 세션은 두 축 모두 0부터 시작했습니다.
            saved.setdefault("x_range", [0.0, saved["Lx"]])
            saved.setdefault("y_range", [0.0, saved["Ly"]])
            if saved != config:
                raise ValueError("기존 실측과 설정이 다릅니다. 이전 설정으로 복구하거나 새 세션 폴더를 지정하세요.")
        elif any(p != lock for p in folder.iterdir()):
            raise ValueError("새 실측에는 비어 있는 폴더를 사용하세요. 기존 파일을 측정값으로 가져오지 않습니다.")
        else:
            _write_json(manifest, config)
        yield
    finally:
        lock.unlink()


def _publish_request(folder, stage, points):
    request = folder / f"request_{stage:02d}.csv"
    response = folder / f"response_{stage:02d}.csv"
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(POINT_COLUMNS)
    writer.writerows(points)
    text = buffer.getvalue()
    if request.exists():
        if request.read_text(encoding="utf-8") != text:
            raise ValueError(f"{request.name}이 현재 측정 이력과 일치하지 않습니다. 원본 요청을 확인하세요.")
    elif response.exists():
        raise ValueError(f"요청 발행 전에 {response.name}이 존재합니다. 응답의 출처를 확인하세요.")
    else:
        _write_text(request, text)
    return request, response


def _read_records(path, mode):
    rows = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8-sig", ndmin=1, comments=None)
    if not {"row", "col"} <= set(rows.dtype.names or ()):
        raise ValueError(f"{path.name}에 row,col 열이 필요합니다.")
    values = read_sample_values(rows, mode)
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}에 빈 측정값 또는 유효하지 않은 수가 있습니다.")
    return rows, values


def _read_response(path, mode, stage, coords, grid):
    rows, values = _read_records(path, mode)
    if "stage" in rows.dtype.names and not np.all(rows["stage"] == stage):
        raise ValueError(f"{path.name}의 stage가 {stage}와 다릅니다.")
    # 요청은 항상 행, 열 오름차순입니다. 응답이 임의 순서여도 좌표로 대응합니다.
    order = np.lexsort((rows["col"], rows["row"]))
    received = np.column_stack((rows["row"], rows["col"]))[order]
    if not np.array_equal(received, coords):
        raise ValueError(f"{path.name}에는 요청한 {len(coords)}개 좌표가 정확히 한 번씩 있어야 합니다.")
    grid.check_positions(rows[order], coords)
    return values[order]


def _stage_points(stage, coords, grid):
    """격자 (행, 열)을 장비의 물리 좌표 (x, y)로 변환합니다."""
    return [(stage, r, c, x, y) for (r, c), (x, y) in zip(coords.tolist(), grid.xy(coords).tolist())]


def _read_point(measure_point, mode, point, *, recording=False):
    stage, row, col, x, y = point
    try:
        value = np.asarray(measure_point(x, y))
        if value.ndim or value.dtype.kind not in "iufc" or not np.isfinite(value):
            raise ValueError("한 좌표당 유한한 숫자 하나가 필요합니다.")
        if (mode == "complex") != np.iscomplexobj(value):
            raise ValueError(f"{mode} 모드와 장비의 반환 자료형이 다릅니다.")
        return complex(value.item()) if mode == "complex" else float(value.item())
    except Exception as exc:
        note = " 이전에 확정된 값은 세션에 저장되었습니다." if recording else ""
        raise RuntimeError(f"{stage}단계 (row={row}, col={col}) 측정 중단.{note} {exc}") from exc


def _record(writer, point, value, mode):
    components = (value.real, value.imag) if mode == "complex" else (value,)
    writer.writerow((*point, *components))


def _acquire(folder, stage, coords, grid, mode, measure_point, recorded, previous_values):
    """한 단계의 이력을 검증한 뒤, 미확정 좌표만 측정하거나 CSV 응답을 기다립니다."""
    points = _stage_points(stage, coords, grid)
    if recorded is not None:
        here = recorded["stage"] == stage
        saved = np.column_stack([recorded[key][here] for key in POINT_COLUMNS])
        n_saved = len(saved)
        if not np.array_equal(saved, np.asarray(points[:n_saved]).reshape(-1, 5)):
            raise ValueError(f"{stage}단계의 저장된 측정 좌표가 요청과 다릅니다.")
        if n_saved < len(points) and np.any(recorded["stage"] > stage):
            raise ValueError("완료되지 않은 단계 뒤에 측정 기록이 있습니다.")
        values = previous_values[here].tolist()
    else:
        values = []
    if not points:
        return values
    if measure_point is None:
        _, response = _publish_request(folder, stage, points)
    if len(values) == len(points):
        return values

    path = folder / "measurements.csv"
    columns = ("value",) if mode == "real" else ("real", "imag")
    if measure_point is None:
        if not response.is_file():
            return None
        batch = _read_response(response, mode, stage, coords, grid)
        if not np.array_equal(batch[:len(values)], values):
            raise ValueError(f"{response.name}에 이미 저장한 값과 다른 측정값이 있습니다.")

    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if stream.tell() == 0:
            writer.writerow((*POINT_COLUMNS, *columns))
        for i in range(len(values), len(points)):
            if measure_point is None:
                value = batch[i]
            else:
                value = _read_point(measure_point, mode, points[i], recording=True)
            _record(writer, points[i], value, mode)
            if measure_point is not None:
                # 장비 통신이 도중에 끊겨도 이전까지 받은 값을 재사용합니다.
                stream.flush()
            values.append(value)
    return values


def _replay_reader(path, mode, grid):
    """기록에서 알고리즘이 방금 선택한 좌표의 값만 돌려줍니다. stage 열은 사용하지 않습니다."""
    records, values = _read_records(path, mode)
    coords = np.column_stack((records["row"], records["col"]))
    if not (np.isfinite(coords).all() and (coords == np.floor(coords)).all()
            and (coords >= 0).all() and (coords < grid.shape).all()):
        raise ValueError("기록의 row, col은 지정한 격자 안의 0부터 시작하는 정수여야 합니다.")
    grid.check_positions(records, coords.astype(int))
    lookup = dict(zip(map(tuple, coords.astype(int)), values))
    if len(lookup) != len(values):
        raise ValueError("기록에 중복 좌표가 있습니다.")

    def read(stage, requested):
        try:
            return np.array([lookup[tuple(rc)] for rc in requested], dtype=values.dtype)
        except KeyError as exc:
            row, col = exc.args[0]
            raise ValueError(f"{stage}단계의 ({row}, {col}) 값이 기록에 없습니다. "
                             "격자와 보폭, 분산 임계값을 원래 측정과 맞추세요.") from None

    return read


def _saved_readings(folder, mode):
    path = folder / "measurements.csv"
    if not path.exists():
        return None, None
    records, values = _read_records(path, mode)
    if not set(POINT_COLUMNS).issubset(records.dtype.names):
        raise ValueError("세션 기록에 stage, row, col, x, y 열이 필요합니다.")
    stages = records["stage"]
    if not np.isin(stages, np.arange(1, STAGES + 1)).all() or np.any(np.diff(stages) < 0):
        raise ValueError("저장된 측정 단계의 번호 또는 순서가 올바르지 않습니다.")
    return records, values


def _report_stage(h):
    print(f"  {h['stage']}단계  |  보폭 {h['stride']:2d}  |  후보 {h['candidates']:6,d}  |  "
          f"분산 기준 생략 {h['skipped']:6,d}  |  신규 {h['new_measured']:5,d}  |  누적 {h['cum_measured']:6,d}")


def _finish_scan(result, config, folder=None, *, print_summary=True):
    """실제 축 길이를 사용해 최종 격자와 k=10 비교 격자의 회피율을 구합니다."""
    stats = measured_grid_stats(result["mask"], result["measured"], config["Lx"], config["Ly"],
                                config["energy_fraction"])
    result.update(stats)
    if print_summary:
        print(format_measurement_stats(result))
    if folder is not None:
        fields = ("stage", "stride", "candidates", "skipped", "new_measured", "cum_measured")
        stages = [{key: h[key] for key in fields} for h in result["history"]]
        _write_json(folder / "summary.json", {**config, **result["grid"].metadata(), **stats,
                                              "has_ground_truth": False, "history": stages})
        np.save(folder / "prediction.npy", result["prediction"], allow_pickle=False)
        np.save(folder / "reconstruction.npy", result["reconstruction"], allow_pickle=False)
        print(f"결과 폴더  {folder.resolve()}")
    return result


def run_live_scan(grid, *, source="csv", mode="real", x_range=None, y_range=None, lengths=None, session=None,
                  measure_point=None, replay_csv=None, base_stride=None, var_threshold=4.5e-4,
                  energy_fraction=0.99, print_summary=True):
    """1~7단계 적응형 측정. device는 session을 생략하면 측정 함수만 호출합니다."""
    lx, ly = lengths if lengths is not None else (None, None)
    grid = ScanGrid(grid, x_range, y_range, Lx=lx, Ly=ly)
    shape = grid.shape
    if source not in ("device", "csv", "replay") or mode not in ("real", "complex"):
        raise ValueError("source는 device, csv, replay 중 하나이고 mode는 real 또는 complex입니다.")
    if source == "device" and not callable(measure_point):
        raise ValueError("MEASURE_POINT에 장비 함수 이름을 지정하세요. 예) MEASURE_POINT = read_one")
    base_stride = grid.initial_stride(base_stride)
    if not np.isfinite(var_threshold) or var_threshold < 0:
        raise ValueError("분산 임계값은 0 이상의 유한한 수여야 합니다.")
    if not 0 < energy_fraction <= 1:
        raise ValueError("에너지 비율은 0 초과 1 이하여야 합니다.")
    config = dict(algorithm="adaptive_7stage_v1", shape=list(shape), mode=mode, source=source,
                  x_range=list(grid.x_range), y_range=list(grid.y_range), Lx=grid.lengths[0], Ly=grid.lengths[1],
                  base_stride=base_stride, var_threshold=float(var_threshold),
                  energy_fraction=float(energy_fraction))
    print(f"정답 없음  |  1~7단계 적응형 측정  |  {mode}  |  {shape[0]:,}행 × {shape[1]:,}열")

    def scan(reader):
        result = run_adaptive_stages(grid, mode, base_stride, float(var_threshold),
                                     reader, on_stage=_report_stage)
        result.update(source=source, has_ground_truth=False, energy_fraction=float(energy_fraction))
        return result

    if source == "device" and session is None:
        def read_stage(stage, coords):
            return [_read_point(measure_point, mode, p) for p in _stage_points(stage, coords, grid)]

        result = scan(read_stage)
        result.update(session=None, n_acquired=result["n_measured"])
        return _finish_scan(result, config, print_summary=print_summary)

    if source == "replay":
        if not replay_csv:
            raise ValueError("기록 재생에는 REPLAY_CSV가 필요합니다.")
        print(f"기록 재생  |  {replay_csv}  |  장비 호출 없음")
        result = scan(_replay_reader(Path(replay_csv).expanduser(), mode, grid))
        result["n_acquired"] = 0
        return _finish_scan(result, config, print_summary=print_summary)

    if not session:
        raise ValueError("시료별 실측 세션 폴더를 지정하세요.")
    folder = Path(session).expanduser()
    with _session(folder, config):
        records, saved = _saved_readings(folder, mode)
        if saved is not None:
            print(f"세션에서 확정한 {len(saved):,}점을 재사용합니다.")

        def acquire(stage, coords):
            return _acquire(folder, stage, coords, grid, mode, measure_point if source == "device" else None,
                            records, saved)

        result = scan(acquire)
        result["session"] = folder
        result["n_acquired"] = result["n_measured"] - (0 if saved is None else len(saved))
        if result["status"] == "waiting":
            stage = result["pending_stage"]
            result["request"] = folder / f"request_{stage:02d}.csv"
            result["response"] = folder / f"response_{stage:02d}.csv"
            print(f"{stage}단계 응답 대기  |  요청 {len(result['requested_coords']):,}점  |  {result['request']}")
            print(f"{result['response']} 저장 후 같은 셀을 다시 실행하세요.")
            return result
        return _finish_scan(result, config, folder, print_summary=print_summary)


def plot_live_scan(result):
    """응답 대기 중에는 확정된 점만, 완료 후에는 복원 결과와 회피율도 표시합니다."""
    if not result["n_measured"]:
        return None
    grid = result["grid"]
    if result["status"] == "waiting":
        fig, ax = plt.subplots(figsize=(6.8, 6.3), constrained_layout=True)
        draw_measured_points(ax, result["coords"], result["stages"], grid, complete=False)
        ax.set(xlabel="x", ylabel="y")
        fig.suptitle(f"Awaiting stage {result['pending_stage']} of 7", fontweight="bold")
        return fig
    H, W = result["shape"]
    mask = result["mask"]
    parts = image_components(result["reconstruction"])
    panels = len(parts) + 1
    fig, axes = plt.subplots(1, panels, figsize=(5.4 * panels, 5.9), dpi=140,
                             squeeze=False, constrained_layout=True, sharex=True, sharey=True)
    axes = axes[0]
    for ax, (name, data) in zip(axes, parts.items()):
        style = dict(cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi) if name == "Phase" else dict(cmap="viridis")
        im = grid.imshow(ax, data, **style)
        bar = fig.colorbar(im, ax=ax, shrink=0.82)
        if name == "Phase":
            label_phase_scale(bar)
            bar.set_label("rad")
        ax.set_title(f"{'Measured' if mask.all() else 'Reconstructed'} {name.lower()}", loc="left")
    draw_measured_points(axes[-1], result["coords"], result["stages"], grid)
    for ax in axes:
        ax.set_xlabel("x")
        ax.grid(False)
    axes[0].set_ylabel("y")
    fig.suptitle(f"7-stage adaptive scan   ·   {result['source']}   ·   {W:,} × {H:,}", fontweight="bold")
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.10)
    return fig


# 이전 진입점에서도 전체 1~7단계 실측을 사용합니다.
run_final_stage = run_live_scan
plot_final_stage = plot_live_scan
