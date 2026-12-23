"""측정값에만 의존하는 공통 계산과 그림. 장비 제어 및 데이터 생성은 호출자가 담당합니다."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, convolve1d
from scipy.spatial import cKDTree

OVERSAMPLING_FACTOR = 10
DEFAULT_SHAPE = (257, 257)


def resolve_grid_shape(grid):
    """양 끝을 포함한 격자점 수를 (행, 열)로 반환합니다. None이면 실행 중 입력받습니다."""
    if grid is None:
        rows, cols = DEFAULT_SHAPE
        grid = input(f"격자 크기 (행, 열) [{rows}, {cols}] > ").strip() or DEFAULT_SHAPE
    if isinstance(grid, str):
        fields = grid.lower().replace("×", ",").replace("x", ",").split(",")
        try:
            grid = tuple(int(field) for field in fields)
        except ValueError:
            raise ValueError("격자 크기는 257, 257처럼 행 수와 열 수를 입력하세요.") from None
        if len(grid) == 1:
            grid = grid[0]
    if isinstance(grid, (int, np.integer)):
        grid = (grid, grid)
    if not (isinstance(grid, (list, tuple)) and len(grid) == 2
            and all(isinstance(n, (int, np.integer)) and n >= 3 for n in grid)):
        raise ValueError("격자의 행 수와 열 수는 각각 3 이상의 정수여야 합니다.")
    return tuple(map(int, grid))


def _axis_limits(name, limits, length):
    """기존 길이만 지정한 호출은 원점이 0인 구간으로 해석합니다."""
    if limits is None:
        limits = (0.0, 1.0 if length is None else length)
    elif length is not None:
        raise ValueError(f"{name}축 범위와 길이를 동시에 지정할 수 없습니다.")
    try:
        if isinstance(limits, (str, bytes)):
            raise ValueError
        start, stop = map(float, limits)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name}축 범위는 (시작값, 끝값)으로 입력하세요.") from None
    if not np.isfinite(stop - start) or stop <= start:
        raise ValueError(f"{name}축 범위는 유한하고 시작값이 끝값보다 작아야 합니다.")
    return start, stop


class ScanGrid:
    """배열 인덱스 (행, 열)과 양 끝점을 포함하는 실제 좌표 (x, y)를 연결합니다."""

    def __init__(self, shape, x_range=None, y_range=None, *, Lx=None, Ly=None):
        self.shape = resolve_grid_shape(shape)
        self.ny, self.nx = self.shape
        self.x_range = _axis_limits("x", x_range, Lx)
        self.y_range = _axis_limits("y", y_range, Ly)
        x0, x1 = self.x_range
        y0, y1 = self.y_range
        self.lengths = (x1 - x0, y1 - y0)
        self.dx = (x1 - x0) / (self.nx - 1)
        self.dy = (y1 - y0) / (self.ny - 1)
        self.x = np.linspace(x0, x1, self.nx)
        self.y = np.linspace(y0, y1, self.ny)
        if not (np.all(np.diff(self.x) > 0) and np.all(np.diff(self.y) > 0)):
            raise ValueError("지정한 범위에서 인접한 격자점을 구분할 수 없습니다. 단위나 격자 크기를 확인하세요.")
        self.x.setflags(write=False)
        self.y.setflags(write=False)

    def xy(self, coords):
        rows, cols = np.asarray(coords).T
        return np.column_stack((self.x[cols], self.y[rows]))

    def check_positions(self, records, coords):
        """기록에 실제 좌표가 있으면 현재 격자의 행·열과 일치하는지 검사합니다."""
        for name, expected, step in zip(("x", "y"), self.xy(coords).T, (self.dx, self.dy)):
            if name in records.dtype.names:
                tolerance = np.minimum(step / 4, step * 1e-7 + 4 * np.abs(np.spacing(expected)))
                if not np.all(np.abs(records[name] - expected) <= tolerance):
                    raise ValueError(f"측정 기록의 {name} 좌표와 입력한 측정 범위 또는 격자가 다릅니다.")

    def metadata(self):
        return dict(shape=self.shape, x_range=self.x_range, y_range=self.y_range,
                    lengths=self.lengths, spacing=(self.dx, self.dy))

    @property
    def extent(self):
        # imshow의 픽셀 중심이 실제 측정 좌표와 일치하고, 첫 행은 y0입니다.
        return (self.x[0] - self.dx / 2, self.x[-1] + self.dx / 2,
                self.y[-1] + self.dy / 2, self.y[0] - self.dy / 2)

    @property
    def aspect_ratio(self):
        return (self.nx * self.dx) / (self.ny * self.dy)

    @property
    def display_ratio(self):
        # 폭 또는 높이가 극단적으로 작아지는 그림에서만 표시 비율을 제한합니다.
        return np.clip(self.aspect_ratio, 0.5, 3.0)

    def set_axes(self, ax, ticks=5):
        left, right, bottom, top = self.extent
        ax.set(xlim=(left, right), ylim=(bottom, top), aspect=self.aspect_ratio / self.display_ratio)
        ax.set_xticks(np.linspace(*self.x_range, min(ticks, self.nx)))
        ax.set_yticks(np.linspace(*self.y_range, min(ticks, self.ny)))

    def imshow(self, ax, data, **style):
        image = ax.imshow(data, origin="upper", extent=self.extent, interpolation="nearest", **style)
        self.set_axes(ax)
        return image

    def initial_stride(self, stride=None):
        if stride is None:
            return max(1, min(32, (min(self.shape) - 1) // 8))
        if not isinstance(stride, (int, np.integer)) or not 1 <= stride < min(self.shape):
            raise ValueError("초기 보폭은 격자의 짧은 변보다 작은 양의 정수여야 합니다.")
        return int(stride)


# KNN 앙상블과 적응형 측정점 선택


class FastKNNEnsemble:
    """
    서로 다른 (k, 거리 가중 지수 power, 부트스트랩 비율)을 갖는 다중 KNN 회귀 앙상블.
    매 단계 측정점 추가 시 fit()을 통해 전체 모델을 재훈련하고,
    predict_full_map()으로 전체 2D 그리드의 평균(mu)과 분산(var)을 예측합니다.
    """

    def __init__(self, random_seed: int = 42, *, spacing=(1.0, 1.0)):
        dx, dy = spacing
        if not all(np.isfinite(d) and d > 0 for d in (dx, dy)):
            raise ValueError("KNN 격자 간격 dx, dy는 양수여야 합니다.")
        # 공통 원점을 제거하고 두 축에 같은 길이 단위를 적용합니다. 단위 변환의
        # 반올림 오차가 등거리 이웃의 순서를 바꾸지 않도록 간격 비율을 정리합니다.
        self._distance_unit = min(dx, dy)
        self._step_yx = np.round(np.array([dy, dx]) / self._distance_unit, 14)
        self.configs = [
            {"k": 3, "power": 1.5, "subsample": 1.00},
            {"k": 4, "power": 2.0, "subsample": 0.88},
            {"k": 5, "power": 1.0, "subsample": 0.88},
            {"k": 6, "power": 2.0, "subsample": 0.85},
            {"k": 8, "power": 1.5, "subsample": 0.85},
            {"k": 10, "power": 1.0, "subsample": 0.90},
            {"k": 12, "power": 2.0, "subsample": 1.00},
            {"k": 15, "power": 1.5, "subsample": 0.85},
        ]
        self.seed = random_seed
        self.models = []
        self.n_samples = 0

    def fit(self, coords: np.ndarray, values: np.ndarray, stage: int = 1):
        coords = np.asarray(coords) * self._step_yx
        self.models.clear()
        self.n_samples = len(values)
        rng = np.random.default_rng(self.seed + stage * 101 + self.n_samples)

        for cfg in self.configs:
            if cfg["subsample"] < 1.0 and self.n_samples > 16:
                m_sub = max(8, int(np.ceil(self.n_samples * cfg["subsample"])))
                idx = rng.choice(self.n_samples, size=m_sub, replace=False)
                sub_coords = coords[idx]
                sub_vals = values[idx]
            else:
                sub_coords = coords
                sub_vals = values

            k_eff = min(cfg["k"], len(sub_vals))
            tree = cKDTree(sub_coords)
            self.models.append(
                {
                    "tree": tree,
                    "values": sub_vals,
                    "k": k_eff,
                    "power": cfg["power"],
                }
            )

    def predict_points(self, query_coords: np.ndarray, *, return_members=False):
        query_coords = np.asarray(query_coords) * self._step_yx
        n_models = len(self.models)
        dtype = np.result_type(self.models[0]["values"].dtype, np.float64)
        preds = np.empty((n_models, len(query_coords)), dtype=dtype)
        min_dist_global = np.full(len(query_coords), np.inf, dtype=np.float64)

        for m_idx, m in enumerate(self.models):
            dists, idxs = m["tree"].query(query_coords, k=m["k"])
            if m["k"] == 1:
                dists = dists[:, None]
                idxs = idxs[:, None]

            min_dist_global = np.minimum(min_dist_global, dists[:, 0])

            # 거리 비율을 쓰면 단위를 바꿔도 가중치가 같습니다. 거리가 0인 점만 정확한 일치입니다.
            weights = np.divide(dists[:, :1], dists, out=np.ones_like(dists), where=dists > 0)
            weights **= m["power"]
            weights /= np.sum(weights, axis=1, keepdims=True)
            neighbor_vals = m["values"][idxs]
            preds[m_idx] = np.sum(weights * neighbor_vals, axis=1)

        mu = np.mean(preds, axis=0)
        var = np.var(preds, axis=0)
        min_dist_global *= self._distance_unit
        if return_members:
            return mu, var, min_dist_global, preds
        return mu, var, min_dist_global

    def predict_full_map(self, shape: tuple, *, return_members=False):
        H, W = shape
        rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        grid_coords = np.column_stack([rr.ravel(), cc.ravel()])
        mu, var, min_d, members = self.predict_points(grid_coords, return_members=True)
        maps = mu.reshape(shape), var.reshape(shape), min_d.reshape(shape)
        if return_members:
            return (*maps, members.reshape(-1, H, W))
        return maps


def compute_4th_derivative_score(mu_map: np.ndarray, sigma_smooth: float = 1.2, *,
                                 spacing=(1.0, 1.0)) -> np.ndarray:
    smoothed = gaussian_filter(mu_map, sigma=sigma_smooth, mode="reflect")
    stencil_4th = np.array([1.0, -4.0, 6.0, -4.0, 1.0])
    stencil_2nd = np.array([1.0, -2.0, 1.0])

    d4x = np.abs(convolve1d(smoothed, stencil_4th, axis=1, mode="reflect"))
    d4y = np.abs(convolve1d(smoothed, stencil_4th, axis=0, mode="reflect"))
    d2x = convolve1d(smoothed, stencil_2nd, axis=1, mode="reflect")
    d2x2y = np.abs(convolve1d(d2x, stencil_2nd, axis=0, mode="reflect"))

    # 4차 미분의 간격 보정. 공통 배율은 아래 백분위 정규화에서 상쇄됩니다.
    dx, dy = spacing
    sx, sy = min(dx, dy) / dx, min(dx, dy) / dy
    d4_energy = sx**4 * d4x + sy**4 * d4y + 2.0 * (sx * sy)**2 * d2x2y
    hi = np.percentile(d4_energy, 99.5) + 1e-12
    return np.clip(d4_energy / hi, 0.0, 1.0)


def compute_local_fft_hf_score(mu_map: np.ndarray, window_size: int = 32, stride: int = 8, *,
                               spacing=(1.0, 1.0)) -> np.ndarray:
    H, W = mu_map.shape
    win = min(window_size, H, W)
    step = max(2, min(stride, win // 2))

    hf_map = np.zeros((H, W), dtype=np.float64)
    weight_map = np.zeros((H, W), dtype=np.float64)

    win_1d = np.hanning(win)
    win_2d = np.outer(win_1d, win_1d)

    dx, dy = spacing
    fy = np.fft.fftfreq(win, d=dy)
    fx = np.fft.fftfreq(win, d=dx)
    FX, FY = np.meshgrid(fx, fy)
    freq_radius = np.sqrt(FX**2 + FY**2)
    hf_mask = freq_radius >= 0.12 / _reference_step(dx, dy)

    r_starts = list(range(0, H - win + 1, step))
    if r_starts[-1] != H - win:
        r_starts.append(H - win)
    c_starts = list(range(0, W - win + 1, step))
    if c_starts[-1] != W - win:
        c_starts.append(W - win)

    for r in r_starts:
        for c in c_starts:
            patch = mu_map[r : r + win, c : c + win]
            patch_zm = (patch - np.mean(patch)) * win_2d
            power = np.abs(np.fft.fft2(patch_zm)) ** 2

            total_e = np.sum(power) + 1e-12
            hf_e = np.sum(power[hf_mask])
            ratio = hf_e / total_e

            hf_map[r : r + win, c : c + win] += ratio * win_2d
            weight_map[r : r + win, c : c + win] += win_2d

    valid = weight_map > 1e-12
    hf_map[valid] /= weight_map[valid]
    ptp = np.ptp(hf_map)
    return (hf_map - hf_map.min()) / (ptp + 1e-12)


def _reference_step(dx, dy):
    """격자 간격의 제곱평균제곱근으로 한 칸의 대표 길이를 정합니다."""
    return np.hypot(dx, dy) / np.sqrt(2.0)


def select_adaptive_candidates(
    mu_map: np.ndarray,
    var_map: np.ndarray,
    min_dist_map: np.ndarray,
    measured_mask: np.ndarray,
    stage: int,
    base_stride: int,
    var_threshold: float,
    *,
    spacing=(1.0, 1.0),
):
    H, W = mu_map.shape

    alpha = min(0.85, 0.30 + 0.08 * stage)
    sigma_s = max(0.7, 2.6 - 0.28 * stage)
    fft_win = max(16, 64 // (2 ** max(0, stage - 3)))

    # 복소 입력도 필터와 FFT에 그대로 전달하고, 두 점수는 크기와 에너지로 계산합니다.
    d4_score = compute_4th_derivative_score(mu_map, sigma_smooth=sigma_s, spacing=spacing)
    fft_score = compute_local_fft_hf_score(mu_map, window_size=fft_win, stride=max(4, fft_win // 4),
                                          spacing=spacing)
    complexity_map = alpha * d4_score + (1.0 - alpha) * fft_score

    curr_stride = max(1, base_stride // (2 ** (stage - 1)))
    fine_stride = max(1, curr_stride // 2)

    candidate_mask = np.zeros((H, W), dtype=bool)

    # (A) 현재 단계 기본 격자 중 저복잡도 평탄 영역 생략
    keep_quantile = min(0.80, 0.30 + 0.08 * (stage - 2))
    stage_grid = np.zeros((H, W), dtype=bool)
    stage_grid[::curr_stride, ::curr_stride] = True
    thresh_stage = np.quantile(complexity_map[stage_grid], keep_quantile)
    candidate_mask |= stage_grid & (complexity_map >= thresh_stage)

    # (B) 고복잡도 상위 12% 영역은 한 단계 더 조밀한 fine_stride 선제 배치
    if fine_stride < curr_stride:
        fine_grid = np.zeros((H, W), dtype=bool)
        fine_grid[::fine_stride, ::fine_stride] = True
        thresh_fine = np.quantile(complexity_map, 0.88)
        candidate_mask |= fine_grid & (complexity_map >= thresh_fine)

    adaptive_grid_candidates = candidate_mask & (~measured_mask)

    # (C) 분산 임계값 필터링 (KNN 평탄화 맹점 보완항 포함)
    dist_factor = np.clip(min_dist_map / (curr_stride * _reference_step(*spacing)), 0.0, 1.5)
    effective_var = var_map + (0.25 * var_threshold) * (complexity_map**2) * dist_factor

    measure_decision_mask = adaptive_grid_candidates & (effective_var >= var_threshold)
    coords_to_measure = np.argwhere(measure_decision_mask)

    stats = {
        "curr_stride": curr_stride,
        "fine_stride": fine_stride,
        "n_candidates": int(np.sum(adaptive_grid_candidates)),
        "n_skipped_by_var": int(np.sum(adaptive_grid_candidates) - len(coords_to_measure)),
        "n_measured": len(coords_to_measure),
        "d4_score": d4_score,
        "fft_score": fft_score,
        "complexity_map": complexity_map,
    }
    return coords_to_measure, stats


def run_adaptive_stages(shape, mode, base_stride, var_threshold, acquire, *, on_stage=None,
                        return_members=False):
    """검증과 실측에 공통으로 쓰는 7단계 측정. acquire는 요청한 좌표의 값만 반환합니다."""
    grid = shape if isinstance(shape, ScanGrid) else ScanGrid(shape)
    shape = grid.shape
    H, W = shape
    if mode not in ("real", "complex"):
        raise ValueError("실수 또는 복소수 모드를 고르세요.")
    base_stride = grid.initial_stride(base_stride)
    if not np.isfinite(var_threshold) or var_threshold < 0:
        raise ValueError("분산 임계값은 0 이상의 유한한 수여야 합니다.")

    mask = np.zeros(shape, dtype=bool)
    readings = np.full(shape, np.nan, dtype=complex if mode == "complex" else float)
    spacing = (grid.dx, grid.dy)
    model = FastKNNEnsemble(random_seed=2026, spacing=spacing)
    history = []
    measured_coords = np.empty((0, 2), dtype=int)
    stages = np.empty(0, dtype=int)
    result = dict(grid=grid, **grid.metadata(), mode=mode, history=history, measured=readings, mask=mask)
    for stage in range(1, 8):
        if stage == 1:
            row, col = np.mgrid[0:H:base_stride, 0:W:base_stride]
            coords = np.column_stack((row.ravel(), col.ravel()))
            stats = dict(curr_stride=base_stride, n_candidates=len(coords), n_skipped_by_var=0)
        else:
            # 복원 맵에 덮어쓴 측정값이 아닌 직전 모델의 순수 예측을 사용합니다.
            coords, stats = select_adaptive_candidates(
                mean, variance, distance, mask, stage, base_stride, var_threshold, spacing=spacing
            )

        batch = acquire(stage, coords)
        if batch is None:
            # 응답이 없는 요청 좌표는 누적 실측과 최종 통계에서 제외합니다.
            return dict(result, status="waiting", pending_stage=stage, requested_coords=coords,
                        requested_xy=grid.xy(coords), coords=measured_coords, coords_xy=grid.xy(measured_coords),
                        stages=stages, n_measured=len(measured_coords))
        values = np.asarray(batch)
        if values.shape != (len(coords),) or not np.isfinite(values).all():
            raise ValueError(f"{stage}단계의 요청 좌표마다 유한한 측정값이 하나씩 필요합니다.")
        if len(coords):
            if np.iscomplexobj(values) != (mode == "complex"):
                raise ValueError(f"{stage}단계의 측정값과 {mode} 모드가 일치하지 않습니다.")
            positions = tuple(coords.T)
            readings[positions] = values
            mask[positions] = True
            # KNN의 부분 표본 추출이 검증과 같도록 단계별 측정 순서를 유지합니다.
            measured_coords = np.vstack((measured_coords, coords))
            stages = np.concatenate((stages, np.full(len(coords), stage, dtype=int)))
            model.fit(measured_coords, readings[tuple(measured_coords.T)], stage=stage)
            maps = model.predict_full_map(shape, return_members=return_members)
            mean, variance, distance = maps[:3]

        # 신규 측정이 0점인 단계는 모델을 그대로 유지하고 다음 단계로 진행합니다.
        recon = mean.copy()
        if stage > 1:
            recon[mask] = readings[mask]
        record = dict(grid=grid, stage=stage, stride=stats["curr_stride"], candidates=stats["n_candidates"],
                      skipped=stats["n_skipped_by_var"], new_measured=len(coords),
                      cum_measured=len(measured_coords), new_coords=coords,
                      mu_map=recon, var_map=variance)
        history.append(record)
        if on_stage is not None:
            on_stage(record)

    if return_members:
        result["members"] = maps[3]
    history[-1]["ensemble_mean"] = mean
    return dict(result, status="complete", coords=measured_coords, coords_xy=grid.xy(measured_coords), stages=stages,
                n_measured=len(measured_coords), prediction=mean, reconstruction=recon,
                variance=variance, last_stats=stats)


# 실측값의 공간 주파수와 균일 격자


class FrequencyUnavailable(ValueError):
    """유효한 측정 기록이지만 비교 격자를 정할 주파수 정보가 부족합니다."""


def estimate_f_max(measured_mask, measured_values, Lx, Ly, energy_fraction=0.99):
    """마스크 순서의 실측값에서 유효 최대 공간 주파수(cycles/unit)를 추정합니다."""
    H, W = measured_mask.shape
    rows, cols = np.nonzero(measured_mask)
    dtype = np.complex128 if np.iscomplexobj(measured_values) else np.float64
    values = np.asarray(measured_values, dtype=dtype)
    if min(H, W) < 3 or not (Lx > 0 and Ly > 0 and 0 < energy_fraction <= 1):
        raise ValueError("격자 크기, 양수인 축 길이와 에너지 비율(0 초과 1 이하)을 확인하세요.")
    if values.shape != rows.shape or not np.isfinite(values).all():
        raise ValueError("측정 위치마다 유효한 측정값이 하나씩 필요합니다.")

    # 보간에서도 두 축에 동일한 배율을 적용하고 FFT에는 실제 격자 간격을 사용합니다.
    unit = max(Lx, Ly)
    x = np.linspace(0, Lx / unit, W)
    y = np.linspace(0, Ly / unit, H)
    points = np.column_stack((x[cols], y[rows]))
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        raise FrequencyUnavailable("2차원 보간에는 일직선 위에 있지 않은 측정점이 3개 이상 필요합니다.")
    if np.all(values == values[0]):
        raise FrequencyUnavailable("측정값이 일정하여 0보다 큰 주파수를 추정할 수 없습니다.")

    # 미측정 위치에 0을 넣으면 측정 패턴 자체가 주파수 분석에 섞입니다.
    field = griddata(points, values, (x[None, :], y[:, None]), method="linear")
    r, c = np.nonzero(np.isnan(field))
    if r.size:
        field[r, c] = griddata(points, values, (x[c], y[r]), method="nearest")

    window = np.outer(np.hanning(H), np.hanning(W))
    centered = field - np.average(field, weights=window)
    power = np.abs(np.fft.fft2(centered * window)) ** 2
    power[0, 0] = 0.0

    fx = np.fft.fftfreq(W, d=Lx / (W - 1))
    fy = np.fft.fftfreq(H, d=Ly / (H - 1))
    freq = np.hypot(fx[None, :], fy[:, None]).ravel()
    order = np.argsort(freq)
    cumulative = np.cumsum(power.ravel()[order])
    if cumulative[-1] <= 0:
        raise FrequencyUnavailable("창 적용 후 주파수를 추정할 신호 에너지가 없습니다.")
    cutoff = np.searchsorted(cumulative, energy_fraction * cumulative[-1])
    return float(freq[order[cutoff]])


def _grid_counts(nx, ny, n_measured):
    """주어진 격자의 점 수와 측정 비율을 계산합니다."""
    total = nx * ny
    ratio = n_measured / total
    return {
        "nx": nx, "ny": ny, "total": total,
        "n_avoided": total - n_measured,
        "ratio": ratio, "measurement_ratio": ratio, "avoidance_ratio": 1.0 - ratio,
    }


def uniform_grid_stats(f_max, n_measured, Lx, Ly, k=1):
    """양 끝점을 포함하는 균일 격자의 점 수와 실측 수의 비율을 계산합니다."""
    if not (f_max > 0 and k > 0 and Lx > 0 and Ly > 0):
        raise ValueError("f_max, k, Lx, Ly는 양수여야 합니다.")
    samples_per_unit = 2 * k * f_max
    nx = int(np.ceil(Lx * samples_per_unit)) + 1
    ny = int(np.ceil(Ly * samples_per_unit)) + 1
    return dict(_grid_counts(nx, ny, n_measured), k=k, spacing=1 / samples_per_unit)


def read_sample_values(samples, mode):
    """한 행을 한 좌표의 실수 또는 복소 측정값으로 변환합니다."""
    fields = set(samples.dtype.names or ())
    if mode == "real":
        if "value" not in fields:
            raise ValueError("real 모드에는 value 열이 필요합니다.")
        return np.asarray(samples["value"], dtype=float)
    if mode != "complex":
        raise ValueError('측정 모드는 "real" 또는 "complex"로 선택하세요.')
    if {"real", "imag"} <= fields:
        return samples["real"] + 1j * samples["imag"]
    if {"amplitude", "phase_rad"} <= fields:
        amplitude = samples["amplitude"]
        phase = np.where(amplitude == 0, 0, samples["phase_rad"])
        if np.any(amplitude < 0) or not np.isfinite(phase).all():
            raise ValueError("진폭은 0 이상이어야 하며, 진폭이 양수이면 유효한 위상이 필요합니다.")
        return amplitude * np.exp(1j * phase)
    raise ValueError("complex 모드에는 real,imag 또는 amplitude,phase_rad 열이 필요합니다.")


def measurement_stats(n_measured, f_max, Lx, Ly):
    """오버샘플링 계수 10인 균일 격자와 비교합니다. 기준보다 더 측정하면 음수입니다."""
    n_measured = int(n_measured)
    grid = uniform_grid_stats(f_max, n_measured, Lx, Ly, k=OVERSAMPLING_FACTOR) if f_max is not None else None
    return {
        "oversampling_factor": OVERSAMPLING_FACTOR, "f_max": f_max, "grid_k10": grid,
        "n_measured": n_measured,
        "n_total": grid["total"] if grid else None,
        "n_avoided": grid["n_avoided"] if grid else None,
        "measurement_ratio": grid["measurement_ratio"] if grid else None,
        "avoidance_ratio": grid["avoidance_ratio"] if grid else None,
    }


def measured_grid_stats(mask, readings, Lx, Ly, energy_fraction=0.99):
    """같은 측정값의 f_max로 입력 격자의 축별 k와 k=10 비교 격자를 구합니다."""
    ny, nx = mask.shape
    values = readings[mask]
    final_grid = _grid_counts(nx, ny, values.size)
    note = None
    try:
        frequency = estimate_f_max(mask, values, Lx, Ly, energy_fraction)
    except FrequencyUnavailable as exc:
        frequency, note = None, str(exc)
        final_grid.update(kx=None, ky=None, k=None)
    else:
        # 양 끝점이 포함된 N개 점에는 N-1개 간격이 있습니다.
        kx = (nx - 1) / (2 * frequency * Lx)
        ky = (ny - 1) / (2 * frequency * Ly)
        final_grid.update(kx=kx, ky=ky, k=min(kx, ky))
    return dict(measurement_stats(values.size, frequency, Lx, Ly), final_grid=final_grid, frequency_note=note)


def format_measurement_stats(stats):
    final_grid = stats.get("final_grid")
    grid_k10 = stats["grid_k10"]
    k_ref = stats["oversampling_factor"]
    lines = []
    if "x_range" in stats:
        x0, x1 = stats["x_range"]
        y0, y1 = stats["y_range"]
        dx, dy = stats["spacing"]
        lines.append(f"측정 범위  x=[{x0}, {x1}], y=[{y0}, {y1}]  |  dx={dx:.8g}, dy={dy:.8g}")
    if stats["f_max"] is not None:
        frequency = f"측정값 기반 f_max = {stats['f_max']:.6f} cycles/unit"
        if "energy_fraction" in stats:
            frequency += f"  |  누적 에너지 {stats['energy_fraction']:.2%}"
        lines.append(frequency)
    lines.append(f"실제 측정 {stats['n_measured']:,}점")
    if final_grid is not None:
        lines.append("")
        lines.append(f"최종 격자 (입력)  nx={final_grid['nx']:,}, ny={final_grid['ny']:,}"
                     f"  |  전체 {final_grid['total']:,}점")
        if final_grid["k"] is None:
            lines.append("입력 격자의 오버샘플링 계수 kx, ky, k 산출 불가")
        else:
            lines.append(f"입력 격자의 오버샘플링 계수  kx={final_grid['kx']:.4f}, ky={final_grid['ky']:.4f}"
                         f"  |  공통 k={final_grid['k']:.4f}")
        lines.append(f"실제 측정비율 {final_grid['measurement_ratio']:.4%}"
                     f"  |  최종 격자 기준 회피율 {final_grid['avoidance_ratio']:.4%}"
                     f"  |  미측정 {final_grid['n_avoided']:,}점")
    lines.append("")
    if grid_k10 is None:
        lines.append(f"k={k_ref} 비교 격자의 측정비율과 회피율 산출 불가")
        if stats.get("frequency_note"):
            lines.append(stats["frequency_note"])
    else:
        difference = stats["n_avoided"]
        label = "회피" if difference >= 0 else "기준 초과"
        lines.append(f"k={k_ref} 비교용 균일 격자  {grid_k10['nx']:,} × {grid_k10['ny']:,} = {grid_k10['total']:,}점")
        lines.append(f"실제 측정비율 {grid_k10['measurement_ratio']:.4%}"
                     f"  |  k={k_ref} 기준 측정 회피율 {grid_k10['avoidance_ratio']:.4%}"
                     f"  |  {label} {abs(difference):,}점")
    if stats.get("has_ground_truth"):
        lines.append("")
        for name, score in stats["ensemble_rmse"].items():
            unit = " rad" if name == "Phase" else ""
            value = f"{score:.6f}{unit}" if score is not None else "산출 불가"
            lines.append(f"{name}  |  회귀 평균 RMSE {value}")
    return "\n".join(lines)


# 앙상블 평균과 측정 좌표의 시각화


def image_components(z):
    """복소수는 진폭과 위상으로 분리하고, 진폭 0인 위치의 위상은 숨깁니다."""
    if np.iscomplexobj(z):
        amplitude = np.abs(z)
        return {"Amplitude": amplitude, "Phase": np.where(amplitude > 0, np.angle(z), np.nan)}
    return {"Value": z}


def draw_component(ax, data, name, *, normalized=False, grid=None):
    """모든 위상 그림에 동일한 순환 색상과 라디안 범위를 적용합니다."""
    if name == "Phase":
        style = dict(cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi)
    else:
        style = dict(cmap="viridis")
        if normalized:
            style.update(vmin=0.0, vmax=1.0)
    grid = grid or ScanGrid(data.shape)
    return grid.imshow(ax, data, **style)


def label_phase_scale(colorbar):
    colorbar.set_ticks(
        [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], labels=[r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
    )


def _measurement_detail(count, grid, *, complete=True):
    """그림에 표시한 실제 측정점과 최종 격자만 사용합니다."""
    total = grid.nx * grid.ny
    detail = f"{count:,} / {total:,} input grid points"
    if complete:
        ratio = count / total
        detail += f"\n{ratio:.4%} measured  ·  {1 - ratio:.4%} avoided"
    return detail


def plot_measured_points(measured_mask, stage_history):
    grid = stage_history[0]["grid"]
    count = np.count_nonzero(measured_mask)
    fig, ax = plt.subplots(figsize=(9.6, 7.5), constrained_layout=True)

    for h in stage_history:
        pts = grid.xy(h["new_coords"])
        ax.scatter(*pts.T, s=2.5, linewidths=0, label=f"Stage {h['stage']}  ({len(pts):,})")

    grid.set_axes(ax, ticks=5 if grid.aspect_ratio < 1 else 7)
    ax.set(xlabel="x", ylabel="y")
    detail = _measurement_detail(count, grid)
    if grid.aspect_ratio < 1:
        ax.set_title(f"Measured points\n{detail}", fontsize=11, pad=12)
    else:
        ax.set_title("Measured points", loc="left", fontsize=14, fontweight="bold", pad=12)
        ax.set_title(detail, loc="right", fontsize=11, pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), markerscale=5, labelspacing=0.8, frameon=False)

    return fig


def draw_measured_points(ax, coords, stages, grid, *, complete=True):
    """최종 격자 위에 측정점을 표시하고 측정 완료 시 그 격자 기준의 두 비율을 표시합니다."""
    grid = grid if isinstance(grid, ScanGrid) else ScanGrid(grid)
    xy = grid.xy(coords)
    detail = _measurement_detail(len(coords), grid, complete=complete)
    if grid.aspect_ratio < 1:
        ax.set_title(f"Measured points\n{detail}", fontsize=11, pad=10)
    else:
        ax.set_title("Measured points", loc="left", fontsize=12, fontweight="bold", pad=10)
        ax.set_title(detail, loc="right", fontsize=9, pad=10)
    grid.set_axes(ax)
    ax.grid(False)
    size = np.clip(19000 / max(1, len(coords)), 0.35, 24)
    if stages is None:
        ax.scatter(*xy.T, s=size, linewidths=0, color="#176994")
        return

    colors = ["#8294a6", "#155b8b", "#609cc6", "#098879", "#8557ad", "#bd8218", "#525d95", "#d54818"]
    for stage in np.unique(stages):
        pts = xy[stages == stage]
        label = f"S{stage}" if stage else "Prior"
        ax.scatter(*pts.T, s=size, linewidths=0, color=colors[int(stage) % len(colors)],
                   label=f"{label} ({len(pts):,})")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0), borderaxespad=3.6,
              frameon=False, fontsize=9, markerscale=6 / np.sqrt(size), columnspacing=0.8, handletextpad=0.1)


def show_measurement_results(result):
    """전체 예측 이미지와 측정점 분포를 같은 좌표계에 표시합니다."""
    grid = result["grid"]
    prediction = result["prediction"]
    coords, stages = result["coords"], result["stages"]
    H, W = prediction.shape
    components = image_components(prediction)
    cols = len(components) + 1
    fig, axes = plt.subplots(
        1,
        cols,
        figsize=(12, 7.3) if cols == 2 else (16, 6.4),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    # 가로로 긴 격자에서도 x축 제목 아래에 색상 막대가 들어갈 공간을 확보합니다.
    bar_scale = max(1.0, grid.display_ratio)
    for ax, (name, data) in zip(axes[:-1], components.items()):
        im = draw_component(ax, data, name, grid=grid)
        scale_ax = ax.inset_axes([0, -0.18 * bar_scale, 1, 0.03 * bar_scale])
        label = {"Value": "Predicted value", "Amplitude": "Amplitude", "Phase": "Phase (rad)"}[name]
        bar = fig.colorbar(im, cax=scale_ax, orientation="horizontal", label=label)
        if name == "Phase":
            label_phase_scale(bar)
        title = "KNN ensemble mean" if name == "Value" else f"Predicted {name.lower()}"
        dimensions = f"{W:,} × {H:,} points"
        if grid.aspect_ratio < 1:
            ax.set_title(f"{title}\n{dimensions}", fontsize=11, pad=10)
        else:
            ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=10)
            ax.set_title(dimensions, loc="right", fontsize=10, pad=10)

    draw_measured_points(axes[-1], coords, stages, grid)

    axes[0].set_ylabel("y")
    for ax in axes:
        ax.set_xlabel("x")
        ax.spines[:].set_linewidth(0.6)
    return fig
