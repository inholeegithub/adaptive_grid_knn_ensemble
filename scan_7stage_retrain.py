"""7단계 적응형 측정 · 함수별 정답 검증 및 순수 측정. Python 3.10 이상.

python scan_7stage_retrain.py --scan-order 2 --option all --scan-mode 0 --model 0
python scan_7stage_retrain.py --option 1 2 3 --function-modes 1=1 2=2 3=0 --shape 65 65
python scan_7stage_retrain.py --scan-mode 2 --model 2 --option 5
장비 연결에는 FUNCTIONS의 measure 항목을 사용하세요. 설정 예시는 scan_7stage_retrain.ipynb에 있습니다.
모듈로 불러오면 자동 실행하지 않습니다. run_configured 또는 run_all을 호출하세요.
"""
from __future__ import annotations
# 1. 입력과 모드
OPTION = 10                  # 한 번호 / 번호 목록 / "all" 전체(등록 함수 포함) / 0 기존 1~4번
# OPTION = [2, 3, 4, 6, 7, 8, 9]   # 모든 전기장 모델
# OPTION = [1, 10, 11, 12, 13]     # 모든 합성 시험 신호
# OPTION = [2, 9]                  # 정상 배열과 급전 결함 배열
SCAN_MODE = 1                # 0 두 모드(정답 미등록 시 순수 측정만) / 1 정답 검증 / 2 순수 측정
FUNCTION_MODES = {}          # 함수별 우선 설정. 예시 {1: 1, 2: 2, 3: 0, 4: 1, 5: 2}
VALUE_TYPE = "complex"       # "real" 실수 / "complex" 복소수
GRID_SHAPE = (513, 513)      # (행, 열) · 빠른 시험은 (65, 65)
X_RANGE = (0.0, 1.0)
Y_RANGE = (0.0, 1.0)
INITIAL_STRIDE = None        # 자동 보폭 또는 양의 정수

# 측정 함수의 호출 순서 · 점의 선택과 학습 순서는 유지
SCAN_ORDER = 0               # 0 기존 순서 / 1 동심원 / 2 나선형
ORDER_SCOPE = "all"          # "all" 매 단계 전체 / "centers" 셀 중심점만
SCAN_CENTER = None           # 기본은 측정 범위의 중앙. 직접 지정 시 실제 좌표 (x, y)
TURN_SPACING = None          # 자동. 직접 지정 시 한 바퀴당 반경 증가량 또는 원형 띠의 폭
SHOW_ROUTE = True            # 대표 결과의 세 가지 경로를 추가 측정 없이 비교
ROUTE_STAGE = None           # None 자동 / 1~7 중 원하는 단계

# 2. 회귀와 위상 보정
REGRESSION_MODEL = 0         # 0 두 모델 비교 / 1 Multi-KNN / 2 Multi-RBF
PHASE_CORRECTION = 4         # 0 끔 / 1 평면파 / 2 구면파 / 3 2차식 / 4 자동
RBF_MEMBERS = [(0.70, 1e-5), (0.85, 1e-6), (1.00, 1e-5),
               (1.12, 1e-4), (1.25, 1e-3)]
RBF_PILOT_TUNING = True      # 적응형 Multi-RBF에서 선행 관측 오차로 커널 설정 선택

# 3. 셀 중심 측정
CENTER_CHECK = True          # False이면 중심 추가 점검을 생략
CENTER_MODE = 2              # 0 두 방식 비교 / 1 일괄 / 2 적응형
PILOT_FRACTION = 0.25        # 처음 읽을 중심의 비율 (0 초과 1 이하)

# 4. 분산 임계값
VAR_THRESHOLD = "auto"       # 초기값 자동 교정 또는 수동 숫자
THRESHOLD_POLICY = 2         # 0 두 방식 비교 / 1 초기 고정 / 2 단계별 동적 조정
DYNAMIC_RATE = 0.5           # 갱신 속도 (0 초과 1 이하)
TARGET_RATIO = 1.0           # 초기 검증 RMSE 대비 목표 배수
THRESHOLD_COST = 2.0         # 추가 측정 비용의 가중치
ROUGHNESS_GUARD = 3.0        # 고주파 변동 보정 배수

# 5. 예측과 출력
FMAX_REFIT = 2               # 0 유지 / 1 전체점 재학습 / 2 전체점 재학습 + 필요시 다중 폭 RBF
COMPARE_REFIT = True         # 새 측정 없이 미사용/기본 재학습/적응형 RBF의 비용과 오차 비교
REFIT_CSV_PATH = None        # 예시 "refit_comparison.csv". 비교표를 저장할 때 지정
FMAX_MODE = 2                # 0 기존 선형 / 1 추가 측정 없는 3차 보간 / 2 적응형 주파수 점검
SHOW_FMAX_DIAGNOSTICS = True # 측정점과 주파수별 잔여 에너지 비교 그림
FMAX_BUDGET = 2048           # 한 조합의 추가 측정점 상한. 격자점의 1%를 올림한 값도 상한으로 적용
ENERGY_FRACTION = 0.99       # f_max 누적 에너지 기준. 측정값과 정답에 공통 적용 (0 초과 1 이하)
PREDICT_K10 = True           # k=10 격자 예측. 정답이 있을 때만 해당 격자의 RMSE도 계산
SHOW_PLOTS = True            # 측정점, 임계값, 두 격자의 예측과 검증 그림을 기본 표시
PLOT_OPTIONS = None          # None 선택한 전체 / [4] 4번 그림만
SHOW_ERROR_VS_SIGMA = True   # 정답 검증 시 최종 격자의 미측정점에서 절대 오차와 σ 비교
DETAIL_ANALYSIS = False       # 단계별 복원 및 복원 오차 그림 추가
CSV_PATH = None              # 예시 "scan_comparison.csv"
STAGE_CSV_PATH = None        # 예시 "scan_stages.csv"
DATA_DIR = None              # 예시 "scan_data" · 조합별 측정값과 예측을 npz로 저장
VERBOSE = False              # False이면 각 단계 진행 메시지 생략


# 5번 수식 예제. 검증과 순수 측정 모두에서 사용할 수 있습니다.
def example_function(x, y, value_type=None):
    kind = VALUE_TYPE if value_type is None else value_type
    return x + 2*y if kind == "real" else complex(x + 2*y, x - y)

CUSTOM_FUNCTION = example_function
DEVICE_FUNCTION = None   # 실측 시 이름을 연결합니다. 예시 DEVICE_FUNCTION = my_reader

# 장비 연결 예시. 장비별 호출부를 실제 사용 중인 함수에 맞춰 주세요.
# def my_reader(x, y):
#     amplitude, phase_rad = instrument.measure(x, y)
#     return amplitude * np.exp(1j * phase_rad)
# DEVICE_FUNCTION = my_reader

# 번호별 추가 또는 교체. 기본 제공 번호는 1~13번입니다. 같은 번호를 등록하면 해당 기본 함수를 교체합니다.
# 수식은 함수 이름만 지정합니다. 실제 측정은 반드시 {"measure": 측정함수}로 등록하세요.
FUNCTIONS = {}
# def f101(x, y):
#     return x*y if VALUE_TYPE == "real" else complex(x*y, x-y)
# FUNCTIONS[101] = f101
# FUNCTIONS[102] = {"name": "측정기 A", "measure": my_reader}                 # 정답 없음
# FUNCTIONS[103] = {"name": "측정기 B", "measure": sensor_b, "truth": ref_b}  # 별도 정답


# 2~4, 6~9번 공통 · 송신면 z=0, 측정점 (x, y, SCAN_Z_M). 좌표 단위는 m입니다.
FREQUENCY_HZ = 2.45e9         # 송신 주파수 (Hz)
SCAN_Z_M = 0.50               # 안테나와 측정면의 수직 거리 (m)

# 2, 9번 · 여러 소자의 위상을 조절하는 평면 배열
ARRAY_SHAPE = (8, 8)          # 소자 개수 (y 방향 행, x 방향 열)
ARRAY_CENTER_M = (0.5, 0.5)   # 배열 중심 (x, y)
SPACING_LAMBDA = 0.5          # 파장 단위의 소자 간격
STEER_DEG = (0.0, 0.0)        # 조향각 (정면 +z 기준 각도, +x에서 +y로 재는 방위각)
ELEMENT_MOMENT_AM = 2.0e-5    # 소자 한 개의 전류 모멘트 I₀·ℓ (A·m)

# 3번 · 자유공간의 y 방향 단일 다이폴
DIPOLE_CENTER_M = (0.5, 0.5)  # 다이폴 위치 (x, y)
DIPOLE_MOMENT_AM = 2.0e-4     # 단일 다이폴의 전류 모멘트 I₀·ℓ (A·m)

# 4번 · 직사각형 개구면, 균일한 y 편파와 정면 지향 빔
APERTURE_CENTER_M = (0.5, 0.5) # 개구면 중심 (x, y)
APERTURE_SIZE_M = (0.30, 0.18) # 개구면의 x 방향 폭과 y 방향 높이 (m)
APERTURE_FIELD_V_M = 1.0       # 개구면 전기장 진폭 (V/m), 위상 0

# 6번 · xz 평면에서 입사하는 y 편파 두 파의 간섭. x 기준은 APERTURE_CENTER_M[0]
PLANE_ANGLES_DEG = (-18.0, 32.0)  # +z에서 +x 방향이 양수
PLANE_FIELDS_V_M = (1.0, 0.82)    # 각 평면파의 진폭 (V/m)
PLANE_PHASE_DEG = 35.0            # 두 번째 파의 초기 위상차 (도)

# 7, 8번 · 4번의 개구면 중심과 진폭을 공유합니다.
GUIDE_SIZE_M = (0.08636, 0.04318) # 도파관의 폭 a와 높이 b (m)
DISK_RADIUS_M = 0.20              # 집속 개구면 반경 (m)
FOCUS_M = 0.50                    # 설계 초점과 개구면 사이 거리 (m)

# 9번 · 2번 배열의 급전 변경. (1부터 센 행, 열, 진폭비, 추가 위상[도])
ARRAY_FAULTS = ((2, 5, 0.0, 0.0), (6, 3, 0.55, 70.0))  # ()이면 2번과 동일

# 10~13번 · 정규화된 좌표 단위. 다른 위치에서도 비교하려면 두 값을 ±0.05 이내에서 바꾸세요.
TEST_SHIFT_XY = (0.0, 0.0)        # 모든 모의 결함과 무늬의 이동량 (dx, dy)
DEFECT_SCALE = 1.0                # 10, 13번 결함의 폭 배수. 작은 값일수록 검출이 어려움


from math import pi
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c as c0, mu_0
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, convolve1d
from scipy.spatial import cKDTree
from scipy.optimize import least_squares

MODES = ("real", "complex")
OVERSAMPLING_FACTOR = 10
DEFAULT_SHAPE = (257, 257)
plt.rcParams.update({"axes.grid": False, "figure.dpi": 110})


from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from time import perf_counter


def resolve_grid_shape(grid, *, min_points=3):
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
            and all(isinstance(n, (int, np.integer)) and n >= min_points for n in grid)):
        raise ValueError(f"격자의 행 수와 열 수는 각각 {min_points} 이상의 정수여야 합니다.")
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

    def __init__(self, shape, x_range=None, y_range=None, *, Lx=None, Ly=None, prediction_only=False):
        self.shape = resolve_grid_shape(shape, min_points=2 if prediction_only else 3)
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

    def indices(self, x, y):
        """실제 위치를 가장 가까운 최종 격자점의 (행, 열)로 변환합니다."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if not (np.all((self.x[0] <= x) & (x <= self.x[-1])) and
                np.all((self.y[0] <= y) & (y <= self.y[-1]))):
            raise ValueError("좌표가 입력한 측정 범위를 벗어났습니다.")
        row = np.rint((y - self.y[0]) / self.dy).astype(int)
        col = np.rint((x - self.x[0]) / self.dx).astype(int)
        return row, col

    def initial_stride(self, stride=None):
        if stride is None:
            return max(1, min(32, (min(self.shape) - 1) // 8))
        if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or not 1 <= stride < min(self.shape):
            raise ValueError("초기 보폭은 격자의 짧은 변보다 작은 양의 정수여야 합니다.")
        return int(stride)


def synthetic_samples(grid, row, col, *, mode="real", noise_std=0.005, seed=42):
    """1번 신호를 요청 좌표에서만 계산합니다. 획득 순서와 무관하게 같은 좌표의 잡음이 같습니다."""
    row, col = np.broadcast_arrays(row, col)
    X = col / (grid.nx - 1)
    Y = row / (grid.ny - 1)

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
        # 좌표에 종속된 난수 시드로 미측정 신호를 만들지 않고도 같은 값을 재현합니다.
        def noise_key(r, c):
            if r == int(r) and c == int(c):
                return [seed, int(r), int(c)]
            # 입력 격자 사이의 점은 연속 좌표로 구분합니다. 정수 격자의 기존 시드는 유지합니다.
            return [seed, 1, round(float(r) * 2**32), round(float(c) * 2**32), 1]

        noise = np.fromiter(
            (np.random.default_rng(noise_key(r, c)).normal(0, noise_std)
             for r, c in zip(row.flat, col.flat)), dtype=float, count=row.size,
        )
        field = field + noise.reshape(row.shape)
    # 미측정 위치의 극값이 필요 없도록 일정한 진폭 범위로 변환합니다.
    field = np.clip((field + 0.65) / 1.60, 0., 1.)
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


def generate_synthetic_target(size=DEFAULT_SHAPE, noise_std=0.005, seed=42, mode="real"):
    """직접 전체 격자를 요청할 때만 호출하는 합성 신호 생성기입니다."""
    grid = size if isinstance(size, ScanGrid) else ScanGrid(size)
    row, col = np.ogrid[:grid.ny, :grid.nx]
    return synthetic_samples(grid, row, col, mode=mode, noise_std=noise_std, seed=seed)


DEFAULT_ANTENNA = dict(
    FREQUENCY_HZ=2.45e9, SCAN_Z_M=0.50,
    ARRAY_SHAPE=(8, 8), ARRAY_CENTER_M=(0.5, 0.5), SPACING_LAMBDA=0.5,
    STEER_DEG=(0.0, 0.0), ELEMENT_MOMENT_AM=2.0e-5,
    DIPOLE_CENTER_M=(0.5, 0.5), DIPOLE_MOMENT_AM=2.0e-4,
    APERTURE_CENTER_M=(0.5, 0.5), APERTURE_SIZE_M=(0.30, 0.18), APERTURE_FIELD_V_M=1.0,
    PLANE_ANGLES_DEG = (-18.0, 32.0),
    PLANE_FIELDS_V_M = (1.0, 0.82),
    PLANE_PHASE_DEG = 35.0,
    GUIDE_SIZE_M = (0.08636, 0.04318),
    DISK_RADIUS_M = 0.20,
    FOCUS_M = 0.50,
    ARRAY_FAULTS = ((2, 5, 0.0, 0.0), (6, 3, 0.55, 70.0)),
    TEST_SHIFT_XY = (0.0, 0.0),
    DEFECT_SCALE = 1.0,
)


def _aperture_nodes(size, wavelength, height):
    """직사각형 개구면을 분할하고 각 구간에 8점 Gauss–Legendre 적분을 적용합니다."""
    max_width = min(wavelength, height)
    nodes, weights = np.polynomial.legendre.leggauss(8)

    def axis(length):
        count = max(1, int(np.ceil(length / max_width)))
        width = length / count
        centers = (np.arange(count) - (count - 1) / 2) * width
        positions = centers[:, None] + (width / 2) * nodes
        return positions.ravel(), np.tile((width / 2) * weights, count)

    x, wx = axis(size[0])
    y, wy = axis(size[1])
    return x[None, :], y[:, None], np.outer(wy, wx)



def _focused_disk_nodes(radius, focus, wavelength, height):
    """극좌표 면적 요소 ρ dρ dφ. 반경에는 Gauss–Legendre 적분, 방위각에는 주기 구적을 씁니다."""
    panels = max(1, int(np.ceil(radius / min(wavelength, height, focus))))
    nr, na = 8 * panels, max(48, 16 * panels)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    dr = radius / panels
    rho = ((np.arange(panels)[:, None]+.5)*dr + nodes*dr/2).reshape(nr, 1)
    phi = np.arange(na) * (2*pi/na)
    area = np.tile(weights, panels)[:, None] * (dr/2) * rho * (2*pi/na)
    extra = rho**2 / (np.hypot(focus, rho) + focus)
    phase = np.exp(2j*pi*extra/wavelength)
    return rho*np.cos(phi), rho*np.sin(phi), np.broadcast_to(area*phase, (nr,na))


def _element_faults(feed, faults):
    """배열의 지정 소자에 복소 급전 계수를 곱합니다. 1부터 세는 행과 열을 사용합니다."""
    if not isinstance(faults, (tuple,list)):
        raise ValueError("ARRAY_FAULTS에는 (행, 열, 진폭비, 위상차) 목록을 지정하세요.")
    changed = set()
    for entry in faults:
        if not isinstance(entry, (tuple,list)) or len(entry) != 4:
            raise ValueError("급전 변경 형식은 (행, 열, 진폭비, 위상차)입니다.")
        row, col, gain, angle = entry
        if not all(isinstance(k,(int,np.integer)) and not isinstance(k,bool) and 1 <= k <= dim
                   for k,dim in zip((row,col),feed.shape)):
            raise ValueError("ARRAY_FAULTS의 행과 열은 1부터 시작하며 ARRAY_SHAPE 범위 안이어야 합니다.")
        if (row,col) in changed:
            raise ValueError("ARRAY_FAULTS에 같은 소자가 두 번 들어 있습니다.")
        if any(not isinstance(k,(float,int,np.integer,np.floating)) or isinstance(k,bool)
               or not np.isfinite(k) for k in (gain,angle)) or gain < 0:
            raise ValueError("진폭비는 음수가 아닌 유한한 수, 위상차는 유한한 각도여야 합니다.")
        changed.add((row,col))
        feed[row-1,col-1] *= gain * np.exp(1j*np.deg2rad(angle))


def make_antenna(option, value_type, settings=None):
    """2~4번 및 6~9번의 좌표별 측정 함수와 설정 정보를 반환합니다. 전기장은 호출된 좌표에서만 계산합니다."""
    if not isinstance(option, (int, np.integer)) or option not in (2, 3, 4, 6, 7, 8, 9):
        raise ValueError("전기장 번호는 2, 3, 4, 6, 7, 8, 9 중 하나여야 합니다.")
    if value_type not in ("real", "complex"):
        raise ValueError('VALUE_TYPE은 "real" 또는 "complex"로 지정하세요.')
    cfg = DEFAULT_ANTENNA.copy()
    if settings is not None:
        unknown = set(settings).difference(cfg)
        if unknown:
            raise ValueError("알 수 없는 안테나 설정 " + ", ".join(sorted(map(str, unknown))))
        cfg.update(settings)

    def finite(v):
        return (isinstance(v, (float, int, np.integer, np.floating))
                and not isinstance(v, bool) and np.isfinite(v))

    def positive(name):
        v = cfg[name]
        if not finite(v) or v <= 0:
            raise ValueError(f"{name}에는 0보다 큰 유한한 실수를 입력하세요.")
        return float(v)

    def pair(name):
        p = cfg[name]
        if not isinstance(p, (list, tuple)) or len(p) != 2 or not all(map(finite, p)):
            raise ValueError(f"{name}에는 유한한 실수 두 개를 입력하세요.")
        return tuple(map(float, p))

    f, z = positive("FREQUENCY_HZ"), positive("SCAN_Z_M")
    wavelength = c0 / f
    beta = 2 * pi / wavelength
    info = dict(frequency_hz=f, z_m=z)

    if option in (2, 9):
        # 평면 배열의 소자 위치와 소자별 급전 위상
        shape = cfg["ARRAY_SHAPE"]
        if (not isinstance(shape, (tuple, list)) or len(shape) != 2
                or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in shape)):
            raise ValueError("ARRAY_SHAPE에는 소자 행 수와 열 수를 양의 정수로 입력하세요.")
        rows, cols = map(int, shape)
        center, steering = pair("ARRAY_CENTER_M"), pair("STEER_DEG")
        if not 0 <= steering[0] <= 90:
            raise ValueError("STEER_DEG의 첫 각도는 +z를 기준으로 0~90도입니다.")
        spacing = positive("SPACING_LAMBDA") * wavelength
        moment = positive("ELEMENT_MOMENT_AM")
        ox, oy = np.meshgrid((np.arange(cols) - (cols - 1) / 2) * spacing,
                             (np.arange(rows) - (rows - 1) / 2) * spacing)
        theta, phi = np.deg2rad(steering)
        phase = -beta * np.sin(theta) * (ox * np.cos(phi) + oy * np.sin(phi))
        sx, sy = center[0] + ox, center[1] + oy
        feed = (1j * beta * (mu_0 * c0) * moment / (4 * pi)) * np.exp(1j * phase)
        info.update(kind="array", shape=(rows, cols), center_m=center, spacing_m=spacing,
                    steer_deg=steering, moment_am=moment)
        if option == 9:
            faults = cfg["ARRAY_FAULTS"]
            _element_faults(feed, faults)
            info.update(kind="faulty_array", faults=tuple(map(tuple,faults)), label="급전 결함 평면 배열",
                        caption=f"{rows} × {cols} array with {len(faults)} feed changes",
                        detail=f"{rows}행 × {cols}열 · 급전 변경 {len(faults)}개 · 조향 {steering}°")
    elif option == 3:
        # y 방향 단일 미소 다이폴
        sx, sy = pair("DIPOLE_CENTER_M")
        moment = positive("DIPOLE_MOMENT_AM")
        feed = 1j * beta * (mu_0 * c0) * moment / (4 * pi)
        info.update(kind="dipole", center_m=(sx, sy), moment_am=moment)
    elif option == 6:
        cx, cy = pair("APERTURE_CENTER_M")
        angles, amplitudes = pair("PLANE_ANGLES_DEG"), pair("PLANE_FIELDS_V_M")
        phi = cfg["PLANE_PHASE_DEG"]
        if max(map(abs,angles)) >= 90 or min(amplitudes) < 0 or not finite(phi):
            raise ValueError("6번은 입사각 절댓값 < 90°, 진폭 ≥ 0, 유한한 위상차가 필요합니다.")
        angle = np.deg2rad(angles)
        kx = beta*np.sin(angle)
        feed = np.asarray(amplitudes)*np.exp(1j*(np.deg2rad([0.,phi])-beta*z*np.cos(angle)))
        info.update(kind="plane_pair", center_m=(cx,cy), angles_deg=angles, fields_v_m=amplitudes,
                    phase_deg=float(phi), label="두 평면파 간섭", caption="Two coherent plane waves",
                    detail=f"입사각 {angles}° · 진폭 {amplitudes} V/m · 초기 위상차 {phi:g}°")
    elif option == 7:
        cx, cy = pair("APERTURE_CENTER_M")
        size = pair("GUIDE_SIZE_M")
        a,b = size
        if not a > b > 0:
            raise ValueError("GUIDE_SIZE_M은 폭 a > 높이 b > 0을 만족해야 합니다.")
        if f <= c0/(2*a):
            raise ValueError(f"7번 TE10 차단 주파수 {c0/(2*a)/1e9:.6g} GHz보다 높은 주파수를 사용하세요.")
        amplitude = positive("APERTURE_FIELD_V_M")
        u,v,area = _aperture_nodes(size, wavelength, z)
        area = area * np.cos(pi*u/a)
        info.update(kind="te10",center_m=(cx,cy),size_m=size,field_v_m=amplitude,cutoff_hz=c0/(2*a),
                    label="직사각형 도파관 TE10", caption="Open waveguide (TE10)",
                    detail=f"폭 {a:g} m · 높이 {b:g} m · TE10 최대 진폭 {amplitude:g} V/m")
    elif option == 8:
        cx, cy = pair("APERTURE_CENTER_M")
        radius,focus = positive("DISK_RADIUS_M"), positive("FOCUS_M")
        amplitude = positive("APERTURE_FIELD_V_M")
        u,v,area = _focused_disk_nodes(radius,focus,wavelength,z)
        info.update(kind="focused_disk",center_m=(cx,cy),radius_m=radius,focus_m=focus,
                    field_v_m=amplitude,label="집속 원형 개구면",caption="Focused circular aperture",
                    detail=f"반경 {radius:g} m · 설계 초점 거리 {focus:g} m · 진폭 {amplitude:g} V/m")
    else:
        # 균일한 직사각형 개구면의 적분점과 면적 가중치
        cx, cy = pair("APERTURE_CENTER_M")
        size = pair("APERTURE_SIZE_M")
        if min(size) <= 0:
            raise ValueError("APERTURE_SIZE_M의 폭과 높이는 모두 양수여야 합니다.")
        amplitude = positive("APERTURE_FIELD_V_M")
        u, v, area = _aperture_nodes(size, wavelength, z)
        info.update(kind="aperture", center_m=(cx, cy), size_m=size, field_v_m=amplitude)

    def field(x, y):
        # 첫 축은 관측점, 나머지 두 축은 배열 소자 또는 개구면의 적분점입니다.
        if option == 6:
            return np.sum(feed * np.exp(-1j*kx*(x-cx)),axis=(1,2))
        if option in (4, 7, 8):
            r = np.sqrt((x - cx - u)**2 + (y - cy - v)**2 + z**2)
            kernel = (1 + 1j * beta * r) * np.exp(-1j * beta * r) / r**3
            return amplitude * z / (2 * pi) * np.sum(area * kernel, axis=(1, 2))
        # e^(+jωt) 기준의 방사장·유도장·준정전장을 y축에 투영합니다.
        dx, dy = x - sx, y - sy
        r = np.sqrt(dx**2 + dy**2 + z**2)
        cos2 = (dy / r)**2
        q = 1 / (1j * beta * r)
        projection = (3 * cos2 - 1) * (q + q**2) - (1 - cos2)
        return np.sum(feed * np.exp(-1j * beta * r) * projection / r, axis=(1, 2))

    # 소자 또는 적분점이 많을수록 한 번에 계산할 관측점 수를 줄입니다.
    n_sources = area.size if option in (4, 7, 8) else np.size(feed)
    batch = max(1, 131072 // n_sources)

    def evaluate_xy(x, y):
        """한 점 또는 같은 모양의 x, y 좌표쌍을 받아 진폭 또는 복소 전기장을 반환합니다."""
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (x, y)):
            raise ValueError("x와 y는 모양이 같고 유한한 실수 좌표여야 합니다.")
        xx, yy = x.astype(float, copy=False).ravel(), y.astype(float, copy=False).ravel()
        out = np.empty(x.size, dtype=float if value_type == "real" else complex)
        for start in range(0, x.size, batch):
            sl = slice(start, start + batch)
            ey = field(xx[sl, None, None], yy[sl, None, None])
            out[sl] = np.abs(ey) if value_type == "real" else ey
        return out.item() if x.ndim == 0 else out.reshape(x.shape)

    return evaluate_xy, info


# 두 모드에서 같은 함수 번호와 좌표계를 사용합니다.

def _benchmark_reader(grid, number, value_type, settings):
    """10~13번 신호. 절대 위치를 정규화하고 요청된 점만 평가합니다."""
    cfg = dict(DEFAULT_ANTENNA)
    if settings is not None:
        unknown = set(settings).difference(cfg)
        if unknown:
            raise ValueError("알 수 없는 설정 " + ", ".join(sorted(map(str, unknown))))
        cfg.update(settings)
    shift = np.asarray(cfg["TEST_SHIFT_XY"])
    if shift.shape != (2,) or shift.dtype.kind not in "iuf" or not np.isfinite(shift).all():
        raise ValueError("TEST_SHIFT_XY에는 유한한 실수 두 개를 지정하세요.")
    scale = cfg["DEFECT_SCALE"]
    if (not isinstance(scale, (int, float, np.integer, np.floating))
            or isinstance(scale, bool) or not np.isfinite(scale) or scale <= 0):
        raise ValueError("DEFECT_SCALE은 양수여야 합니다.")

    def read_xy(x, y):
        x, y = np.broadcast_arrays(x, y)
        if any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (x, y)):
            raise ValueError("x, y에는 유한한 실수 좌표를 사용하세요.")
        u = (x - grid.x_range[0]) / grid.lengths[0] - shift[0]
        v = (y - grid.y_range[0]) / grid.lengths[1] - shift[1]
        tau = 2 * np.pi
        def bump(cx, cy, width):
            return np.exp(-0.5 * (((u-cx)/width)**2 + ((v-cy)/width)**2))

        if number == 10:
            # 기울어진 가는 균열의 끝, 두 개의 서로 다른 핀홀, 부드러운 배경
            along = 0.8*(u-.48) + 0.6*(v-.48)
            across = -0.6*(u-.48) + 0.8*(v-.48)
            crack = np.exp(-.5*(across/(.0065*scale))**2 - (along/.38)**12)
            spots = .9*bump(.235,.722,.013*scale) + bump(.753,.256,.007*scale)
            amp = .68 + .11*np.sin(tau*u)*np.cos(tau*v) - .46*crack - .47*spots
            phase = tau*(.45*u-.24*v) + 1.5*crack - 1.2*spots
        elif number == 11:
            # 국소 chirp의 순간 x 공간 주파수는 3 + 20 u cycles/span입니다.
            win = np.exp(-((u-.5)/.48)**8 - ((v-.5)/.235)**4)
            arg = tau*(3*u + 10*u*u + 3*v + 2*(v-.5)**2)
            amp = .50 + .09*np.cos(tau*v) + .36*win*np.cos(arg)
            phase = tau*(.6*v-.15*u) + 1.25*win*np.sin(arg)
        elif number == 12:
            # 서로 반대로 한 바퀴씩 감기는 위상. 두 중심은 정확히 0이 되도록 복소수로 구성합니다.
            a = (u-.3125) + 1j*(v-.4375)
            b = (u-.6875) - 1j*(v-.5625)
            z = (.78 + .12*np.sin(tau*v)) * np.exp(1j*tau*(.7*u-.2*v))
            for w in (a, b):
                z = z * w / np.sqrt(np.abs(w)**2 + .061**2)
            value = np.abs(z) if value_type == "real" else z
            return value.item() if value.ndim == 0 else value
        else:
            # 같은 대비로 크기가 다른 봉우리와 함몰부를 배치해 작은 결함의 누락을 시험합니다.
            delta = sum(sign*bump(cx,cy,width*scale) for cx,cy,width,sign in (
                (.22,.29,.070,1), (.72,.22,.042,-1), (.48,.53,.024,1),
                (.78,.73,.014,1), (.28,.79,.008,-1), (.57,.82,.005,1)))
            amp = .49 + .07*np.cos(tau*(u+.4*v)) + .36*delta
            phase = tau*(.2*u+.35*v) + 1.4*delta + .32*np.cos(tau*(2*u-v))
        amp = np.maximum(amp, 0.0)
        value = amp if value_type == "real" else amp * np.exp(1j*phase)
        return value.item() if value.ndim == 0 else value
    return read_xy, None


FUNCTION_NAMES = {
    1: "합성 신호", 2: "평면 배열 안테나", 3: "단일 다이폴 안테나",
    4: "직사각형 개구면 안테나", 5: "사용자 함수",
    6: "두 평면파 간섭", 7: "직사각형 도파관 TE10", 8: "집속 원형 개구면", 9: "급전 결함 평면 배열",
    10: "사선 균열과 핀홀", 11: "국소 공간 주파수 변화", 12: "위상 소용돌이 쌍", 13: "다중 크기 결함",
}
BUILTIN_OPTIONS = (1, 2, 3, 4)
SCAN_MODES = {1: "정답 검증", 2: "순수 측정"}


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


from collections.abc import Mapping


def selected_options(option, functions=None):
    """'all'은 등록한 모든 번호, 0은 이전 방식의 내장 1~4번입니다."""
    functions = {} if functions is None else functions
    if not isinstance(functions, Mapping) or any(not _integer(n) or n < 1 for n in functions):
        raise ValueError("FUNCTIONS의 키에는 1 이상의 정수 번호를 지정하세요.")
    available = set(FUNCTION_NAMES).union(functions)
    if isinstance(option, str) and option.strip().lower() == "all":
        return tuple(sorted(map(int, available)))
    if _integer(option) and option == 0:
        return BUILTIN_OPTIONS
    items = option if isinstance(option, (tuple, list)) else [option]
    if not items or any(not _integer(n) or n not in available for n in items):
        raise ValueError(f"OPTION에 등록된 번호 {sorted(available)}, 번호 목록, 0 또는 'all'을 지정하세요.")
    if len(set(items)) != len(items):
        raise ValueError("OPTION에 중복된 번호가 있습니다.")
    return tuple(map(int, items))


def _cached_measure(measure):
    """한 번의 실행에서 같은 번호의 실측 요청을 좌표별로 합칩니다."""
    cache = {}
    def get(x, y):
        if (x, y) not in cache:
            cache[x, y] = measure(x, y)
            get._scan_reads.append((x, y))
        return cache[x, y]
    get._scan_reads = []
    return get


def _plan_sources(scan_mode, option, function_modes, functions, grid, value_type,
                  settings, custom_function, device_function):
    """어떤 측정도 시작하기 전에 번호와 모드, 측정 및 정답 함수의 연결을 검사합니다."""
    if not _integer(scan_mode) or scan_mode not in (0, 1, 2):
        raise ValueError("SCAN_MODE는 0(모두), 1(정답 검증), 2(순수 측정) 중에서 선택하세요.")
    if value_type not in MODES:
        raise ValueError('VALUE_TYPE은 "real" 또는 "complex"로 지정하세요.')
    functions = {} if functions is None else functions
    modes = {} if function_modes is None else function_modes
    options = selected_options(option, functions)
    if not isinstance(modes, Mapping):
        raise ValueError("FUNCTION_MODES에는 {함수 번호: 모드} 형식의 사전을 지정하세요.")
    for n, mode in modes.items():
        if not _integer(n) or (n not in FUNCTION_NAMES and n not in functions):
            raise ValueError(f"FUNCTION_MODES에 등록되지 않은 함수 번호가 있습니다. {n!r}")
        if not _integer(mode) or mode not in (0, 1, 2):
            raise ValueError(f"{n}번의 모드는 0, 1, 2 중에서 선택하세요.")
    if device_function is not None:
        if options != (5,) or modes.get(5, scan_mode) != 2 or 5 in functions:
            raise ValueError("DEVICE_FUNCTION은 5번 단독 순수 측정용입니다. 여러 함수에는 FUNCTIONS를 사용하세요.")
        if not callable(device_function):
            raise TypeError("DEVICE_FUNCTION에는 측정 함수 이름을 지정하세요.")
        functions = {**functions, 5: {"name":"측정 장비", "measure":device_function}}
    if custom_function is None:
        custom_function = lambda x, y: example_function(x, y, value_type)
    plans = {2: {}, 1: {}}
    for n in options:
        requested = int(modes.get(n, scan_mode))
        name = FUNCTION_NAMES.get(n, f"사용자 함수 {n}")
        antenna = truth_reader = None
        has_reference = True
        if n not in functions:
            reader, antenna = make_reader(grid, n, value_type, settings=settings,
                                          custom_function=custom_function)
            if n == 5 and requested != 1:
                # 순수 측정에 쓰는 5번 함수의 중복 호출을 피합니다.
                pure_reader = _custom_reader(_cached_measure(custom_function), value_type, n)
            else:
                pure_reader = reader
        else:
            entry = functions[n]
            if n >= 6:
                name = f"사용자 함수 {n}"
            if callable(entry):
                # 격자 전체에서 계산 가능한 모의 함수입니다.
                reader = _custom_reader(entry, value_type, n)
                pure_reader = _custom_reader(_cached_measure(entry), value_type, n)
            else:
                if not isinstance(entry, Mapping) or set(entry) - {"measure", "truth", "name"}:
                    raise ValueError(f"{n}번은 함수 또는 measure, truth, name 항목으로 등록하세요.")
                name = entry.get("name", name)
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"{n}번 함수의 name은 비어 있지 않은 문자열이어야 합니다.")
                measure = entry.get("measure")
                if not callable(measure):
                    raise ValueError(f"{n}번 measure에 측정 함수를 지정하세요.")
                # 검증용 정답은 실측값 캐시에 저장하지 않습니다.
                reader = pure_reader = _custom_reader(_cached_measure(measure), value_type, n)
                reference = entry.get("truth")
                has_reference = reference is not None
                if requested != 2 and has_reference:
                    truth_reader = _custom_reader(reference, value_type, n, role="정답")
        if requested == 1 and not has_reference:
            raise ValueError(f"{n}번은 정답 함수가 없습니다. truth를 지정하거나 모드 2를 선택하세요.")
        if requested in (0, 2):
            plans[2][n] = (pure_reader, antenna, name, None)
        if requested in (0, 1) and has_reference:
            plans[1][n] = (reader, antenna, name, truth_reader)
    return {m: entries for m, entries in plans.items() if entries}


def _custom_reader(function, value_type, number=5, role="측정"):
    """사용자 함수는 실제 좌표 한 쌍당 한 번 호출합니다. 자료형 확인용 사전 호출은 없습니다."""
    if not callable(function):
        raise ValueError(f"{number}번 {role} 함수가 올바르지 않습니다.")

    def evaluate_xy(x, y):
        x, y = np.broadcast_arrays(x, y)
        out = np.empty(x.shape, dtype=complex if value_type == "complex" else float)
        for i, (xi, yi) in enumerate(zip(x.flat, y.flat)):
            try:
                value = np.asarray(function(float(xi), float(yi)))
                if value.ndim or value.dtype.kind not in "iufc" or not np.isfinite(value):
                    raise ValueError("유한한 숫자 하나를 반환해야 합니다.")
                if np.iscomplexobj(value) != (value_type == "complex"):
                    raise ValueError(f"측정값이 {value_type} 자료형과 맞지 않습니다.")
                out.flat[i] = value.item()
            except Exception as exc:
                raise RuntimeError(f"{number}번 {role} 함수 오류 (x={xi}, y={yi})  {exc}") from exc
        return out.item() if out.ndim == 0 else out
    evaluate_xy._scan_reads = getattr(function, "_scan_reads", None)
    return evaluate_xy


def make_reader(grid, option, value_type, *, settings=None, custom_function=None):
    """선택한 함수와 안테나 메타데이터를 준비합니다. 준비 중에는 관측 지점을 읽지 않습니다."""
    if not _integer(option) or option not in FUNCTION_NAMES:
        raise ValueError("측정 함수 번호 한 개를 1~13 중에서 선택하세요.")
    if value_type not in MODES:
        raise ValueError('VALUE_TYPE은 "real" 또는 "complex"로 지정하세요.')
    if option == 1:
        def synthetic(x, y):
            # 실제 격자점은 원래 인덱스로 고정하고, 그 사이의 좌표는 반올림하지 않습니다.
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            row, col = grid.indices(x, y)
            row = np.where(y == grid.y[row], row, (y - grid.y[0]) / grid.dy)
            col = np.where(x == grid.x[col], col, (x - grid.x[0]) / grid.dx)
            value = synthetic_samples(grid, row, col, mode=value_type)
            return value.item() if value.ndim == 0 else value
        return synthetic, None
    if option == 5:
        return _custom_reader(custom_function, value_type), None
    if option in (10, 11, 12, 13):
        return _benchmark_reader(grid, option, value_type, settings)
    return make_antenna(option, value_type, settings)


def antenna_settings():
    return {key: globals()[key] for key in DEFAULT_ANTENNA}


def read_one(x, y, option=None):
    """선택한 한 점의 신호를 직접 확인할 때 사용합니다."""
    numbers = selected_options(OPTION if option is None else option, FUNCTIONS)
    if len(numbers) != 1:
        raise ValueError("read_one(x, y, option=3)처럼 한 번호를 지정하세요.")
    if DEVICE_FUNCTION is not None and selected_options(OPTION, FUNCTIONS) != (5,):
        raise ValueError("DEVICE_FUNCTION은 5번 단독 순수 측정에서만 사용하세요.")
    n = numbers[0]
    plans = _plan_sources(SCAN_MODE, n, FUNCTION_MODES, FUNCTIONS,
                          ScanGrid(GRID_SHAPE, X_RANGE, Y_RANGE), VALUE_TYPE,
                          antenna_settings(), CUSTOM_FUNCTION, DEVICE_FUNCTION)
    reader = next(iter(plans.values()))[n][0]
    return reader(x, y)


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


# 위상 기준 함수는 관측된 초기 복소수와 좌표만 사용합니다.
PHASE_NAMES = {0: "보정 없음", 1: "평면파", 2: "구면파", 3: "2차 다항식", 4: "자동 선택"}


def check_phase_option(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value not in PHASE_NAMES:
        raise ValueError("PHASE_CORRECTION은 0~4의 정수로 지정하세요.")
    return int(value)


def _phase_uv(grid, coords):
    # 소수 인덱스를 지원하므로 별도의 k=10 격자에도 같은 기준 위상을 적용할 수 있습니다.
    rc = np.asarray(coords, dtype=float)
    return (rc[:, ::-1] - (np.array([grid.nx, grid.ny]) - 1) / 2) * (
        np.array([grid.dx, grid.dy]) / max(grid.lengths))


def _phase_poly(u, v):
    return np.column_stack((u, v, u*u, u*v, v*v))


def _phase_angle(kind, params, uv):
    u, v = uv.T
    if kind == 0:
        return np.zeros(len(uv))
    if kind == 1:
        return params[0]*u + params[1]*v
    if kind == 2:
        cx, cy, depth, slope = params
        radius = np.sqrt((u-cx)**2 + (v-cy)**2 + depth**2)
        return slope * (radius - np.sqrt(cx**2 + cy**2 + depth**2))
    return _phase_poly(u, v) @ params


def _fit_phase(kind, uv, values, links):
    """훈련점끼리 이웃한 쌍의 위상차를 이용합니다. 공통 위상 상수는 KNN에 남깁니다."""
    if kind == 0:
        return []
    i, j = links.T
    amp = np.abs(values)
    if not len(amp) or not amp.max():
        return None
    strength = np.minimum(amp[i], amp[j]) / amp.max()
    ok = strength > 1e-10
    if ok.sum() < (3 if kind == 1 else 8):
        return None
    i, j = i[ok], j[ok]
    weight = np.sqrt(strength[ok])
    angles = np.angle(values)
    delta = np.angle(np.exp(1j*(angles[j] - angles[i])))
    # 경계에서 ±π로 접히는 두 절대 위상을 직접 빼지 않습니다.
    design = uv if kind == 1 else _phase_poly(*uv.T)
    diff = design[j] - design[i]
    coef, _, rank, _ = np.linalg.lstsq(diff * weight[:, None], delta * weight, rcond=None)
    if rank < design.shape[1]:
        return None
    if kind != 2:
        return coef.tolist()

    # 2차 곡률로 구면의 초기 중심을 잡고 중심, 깊이, 부호 있는 파수를 함께 추정합니다.
    hessian = np.array([[2*coef[2], coef[3]], [coef[3], 2*coef[4]]])
    center = np.clip(-np.linalg.pinv(hessian) @ coef[:2], -1., 1.)
    curvature = coef[2] + coef[4]
    if abs(curvature) < 1e-9:
        return None
    def residual(params):
        phase = _phase_angle(2, params, uv)
        return weight * (phase[j] - phase[i] - delta)

    # 모든 길이는 측정 영역의 긴 변으로 나눈 무차원 좌표입니다.
    best = None
    for depth in (0.22, 0.9):
        slope = np.clip(curvature * np.hypot(depth, 0.35), -1e4, 1e4)
        fit = least_squares(residual, [*center, depth, slope], loss="soft_l1", f_scale=0.20,
                            bounds=([-3., -3., 0.005, -1e5], [3., 3., 10., 1e5]),
                            x_scale="jac", max_nfev=120)
        if fit.success and np.isfinite(fit.cost) and (best is None or fit.cost < best.cost):
            best = fit
    return None if best is None else best.x.tolist()


def _phase_edges(coords):
    """규칙적인 초기 격자의 가로·세로 이웃 쌍을 생성합니다."""
    rows, ri = np.unique(coords[:, 0], return_inverse=True)
    cols, ci = np.unique(coords[:, 1], return_inverse=True)
    ids = np.full((len(rows), len(cols)), -1, dtype=int)
    ids[ri.ravel(), ci.ravel()] = np.arange(len(coords))
    links = np.column_stack((np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()],
                             np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]))
    return links[(links >= 0).all(axis=1)]


def _fit_subset(kind, uv, values, links, train):
    # 학습 배열을 먼저 만든 뒤 해당 배열 안의 이웃 번호만 사용합니다.
    loc = np.full(len(values), -1, dtype=int)
    loc[train] = np.arange(len(train))
    pairs = loc[links]
    pairs = pairs[(pairs >= 0).all(axis=1)]
    return _fit_phase(kind, uv[train], values[train], pairs)


def _phase_cv_score(kind, grid, coords, uv, values, links, folds):
    """매 분할마다 위상 기준과 회귀모델을 훈련점에서 새로 맞추고 원래 복소수로 채점합니다."""
    error = np.empty(len(coords), dtype=float)
    for valid in folds:
        train = np.setdiff1d(np.arange(len(coords)), valid)
        params = _fit_subset(kind, uv, values, links, train)
        if params is None:
            return None
        wave = np.exp(1j * _phase_angle(kind, params, uv))
        knn = FastKNNEnsemble(random_seed=2026, spacing=(grid.dx, grid.dy))
        knn.fit(coords[train], values[train]*wave[train].conj(), stage=1)
        pred = knn.predict_points(coords[valid])[0] * wave[valid]
        error[valid] = np.abs(pred - values[valid])
    score = np.sqrt(np.mean(error**2))
    return float(score) if np.isfinite(score) else None


def choose_phase(grid, coords, values, requested):
    """첫 단계에서 한 번만 선택합니다. 전체 격자 정답과 이후 측정값은 전달받지 않습니다."""
    n = len(coords)
    info = dict(requested=requested, selected=0, n_initial=n, cv_rmse={},
                n_folds=0, parameters=[], note="", unavailable=[])
    if not requested or not np.iscomplexobj(values):
        info["note"] = "실수 신호는 위상 보정을 생략합니다." if requested else "보정을 껐습니다."
        return info
    if n < 12 or min(len(np.unique(a)) for a in coords.T) < 2:
        info["note"] = "초기 측정점 또는 좌표 방향이 부족하여 보정을 생략합니다."
        return info
    if np.all(values == values[0]):
        info["note"] = "초기 측정값이 일정하여 보정을 생략합니다."
        return info
    uv = _phase_uv(grid, coords)
    links = _phase_edges(coords)
    selected = requested
    if requested == 4:
        folds = np.array_split(np.random.default_rng(2026).permutation(n), 5)
        info["n_folds"] = len(folds)
        scores = info["cv_rmse"]
        for kind in range(4):
            score = _phase_cv_score(kind, grid, coords, uv, values, links, folds)
            if score is None:
                info["unavailable"].append(kind)
            else:
                scores[kind] = score
        if 0 not in scores:
            info["note"] = "유효한 검증 기준값이 없어 보정을 생략합니다."
            return info
        lowest = min(scores.values())
        tol = np.finfo(float).eps * 32 * float(np.abs(values).max())
        selected = next(k for k in scores if scores[k] <= lowest + tol)
        info["note"] = "초기점 5겹 교차검증의 복소수 RMSE 최솟값으로 선택했습니다."
    else:
        info["note"] = "사용자가 지정한 모델을 초기점에 맞췄습니다."
    params = _fit_phase(selected, uv, values, links)
    if params is None:
        info["note"] = "초기점으로 기준 위상을 추정할 수 없어 보정을 생략합니다."
        return info
    info.update(selected=selected, parameters=params)
    return info


class PhaseKNNEnsemble(FastKNNEnsemble):
    """보정된 값을 학습합니다. 외부 예측과 모든 저장 데이터는 원래 위상을 사용합니다."""
    def __init__(self, grid, info):
        super().__init__(random_seed=2026, spacing=(grid.dx, grid.dy))
        self.grid = grid
        self.info = info
        self.kernel_mean = None

    def reference(self, coords):
        uv = _phase_uv(self.grid, coords)
        return np.exp(1j * _phase_angle(self.info["selected"], self.info["parameters"], uv))

    def fit(self, coords, values, stage=1):
        return super().fit(coords, values * self.reference(coords).conj(), stage=stage)

    def predict_points(self, query_coords, *, return_members=False):
        mean, var, dist, members = super().predict_points(query_coords, return_members=True)
        wave = self.reference(query_coords)
        # 같은 위치의 모든 예측에 단위 복소수를 곱하면 앙상블 분산은 보존됩니다.
        out = mean * wave, var, dist
        return (*out, members * wave[None, :]) if return_members else out

    def predict_full_map(self, shape, *, return_members=False):
        maps = super().predict_full_map(shape, return_members=return_members)
        rc = np.indices(shape).reshape(2, -1).T
        self.kernel_mean = maps[0] * self.reference(rc).reshape(shape).conj()
        return maps


# 비교용 회귀모델과 가우시안 RBF 앙상블
MODEL_NAMES = {1: "Multi-KNN", 2: "Multi-RBF"}
# (초기점 간격에 대한 길이 배율, 정규화 계수)
RBF_CONFIGS = ((0.70, 1e-5), (0.85, 1e-6), (1.00, 1e-5),
               (1.12, 1e-4), (1.25, 1e-3))


def check_regressor(choice, allow_both=False):
    ids = (0, 1, 2) if allow_both else (1, 2)
    if isinstance(choice, bool) or not isinstance(choice, (int, np.integer)) or choice not in ids:
        raise ValueError(f"REGRESSION_MODEL은 {ids} 중 하나를 정수로 지정하세요.")
    return int(choice)


def rbf_settings(configs=None):
    raw = np.asarray(RBF_CONFIGS if configs is None else configs, dtype=float)
    if (raw.ndim != 2 or raw.shape[1] != 2 or not np.isfinite(raw).all()
            or np.any(raw <= 0.) or len(np.unique(raw, axis=0)) < 2):
        raise ValueError("RBF에는 서로 다른 양수 (길이 배율, 정규화 계수) 쌍이 두 개 이상 필요합니다.")
    return tuple((float(h), float(r)) for h, r in raw)


class MultiRBFEnsemble:
    """실수·복소수 가우시안 커널 회귀. 관측점은 불규칙해도 격자 예측에 축별 행렬곱을 씁니다."""
    scales = (1.,)

    def _kernel(self, sq, ell):
        value = np.exp(-sq/(2*ell**2))
        for b in self.scales[1:]:
            value += b*b*np.exp(-sq/(2*(ell*b)**2))
        return value

    def __init__(self, grid, info, stride, configs=None):
        self.grid = grid
        self.info = info
        self.stride = stride
        self.configs = rbf_settings(configs)
        self.kernel_mean = None
        self.step = np.array([grid.dy, grid.dx])
        self.extent = np.asarray(grid.shape, float)-1

    def _wave(self, rc):
        uv = _phase_uv(self.grid, rc)
        return np.exp(1j*_phase_angle(self.info["selected"], self.info["parameters"], uv))

    def _boxes(self, idx, lo, hi):
        # 큰 조밀 행렬 하나를 만드는 대신 겹치는 영역을 재귀적으로 나눕니다.
        if len(idx) <= 1200:
            yield idx, lo, hi
            return
        pts = self.coords[idx]
        axis = int(np.argmax(np.ptp(pts,axis=0)))
        z = pts[:,axis]
        mid = (z.min()+z.max())/2
        padding = 0.12*(z.max()-z.min())
        right, left = lo.copy(), hi.copy()
        left[axis], right[axis] = mid+padding, mid-padding
        yield from self._boxes(idx[z<=left[axis]], lo, left)
        yield from self._boxes(idx[z>=right[axis]], right, hi)

    def fit(self, coords, values, stage=1):
        self.coords = np.asarray(coords, dtype=float)
        self.n_samples = len(coords)
        self.tree = cKDTree(self.coords*self.step)
        values = np.asarray(values)
        data = values*self._wave(self.coords).conj() if self.info["selected"] else values
        self.dtype = np.result_type(data.dtype, np.float64)
        self.patches = []
        for idx,lo,hi in self._boxes(np.arange(len(coords)),np.zeros(2),self.extent):
            pts = self.coords[idx]
            rr, ir = np.unique(pts[:,0], return_inverse=True)
            cc, ic = np.unique(pts[:,1], return_inverse=True)
            width = self.stride
            # 여러 배율에서 같은 측정 위치와 같은 초기 위상을 사용합니다.
            sq = cdist(pts/width, pts/width, "sqeuclidean")
            weights = []
            offset = data[idx].mean()
            rhs = data[idx]-offset
            for factor, ridge in self.configs:
                K = self._kernel(sq, factor)
                K.flat[::len(idx)+1] += max(ridge, 1e-12)
                coef = cho_solve(cho_factor(K, overwrite_a=True, check_finite=False),
                                 rhs, check_finite=False)
                table = np.zeros((len(rr),len(cc)),dtype=self.dtype)
                table[ir.ravel(),ic.ravel()] = coef
                weights.append((factor*width,coef,table))
            self.patches.append((lo,hi,pts,rr,cc,offset,weights))

    def _taper(self, q, lo, hi, j):
        w = np.ones_like(q, dtype=float)
        fade = max(0.12*(hi[j]-lo[j]), 1e-9)
        if lo[j]>0:
            w *= np.clip((q-lo[j])/fade,0.,1.)
        if hi[j]<self.extent[j]:
            w *= np.clip((hi[j]-q)/fade,0.,1.)
        return w

    def _axes(self, rows, cols):
        """격자를 갖는 쿼리에 대해 동일한 가우시안 합을 행렬곱으로 계산합니다."""
        pred = np.zeros((len(self.configs),len(rows),len(cols)),dtype=self.dtype)
        total = np.zeros(pred.shape[1:])
        for lo,hi,pts,rr,cc,offset,weights in self.patches:
            a = self._taper(rows,lo,hi,0)
            b = self._taper(cols,lo,hi,1)
            iy,ix = np.flatnonzero(a),np.flatnonzero(b)
            if not (len(iy) and len(ix)):
                continue
            rect = np.ix_(iy,ix)
            w = np.outer(a[iy],b[ix])
            total[rect] += w
            dy = (rows[iy,None]-rr)**2
            dx = (cols[ix,None]-cc)**2
            for member,(ell,coef,table) in enumerate(weights):
                Y = np.exp(-dy/(2*ell**2))
                X = np.exp(-dx/(2*ell**2))
                field = Y @ table @ X.T
                for b in self.scales[1:]:
                    Y = np.exp(-dy/(2*(ell*b)**2))
                    X = np.exp(-dx/(2*(ell*b)**2))
                    field += b*b*(Y @ table @ X.T)
                pred[member][rect] += (field + offset)*w
        return pred/total

    def _field(self, members, coords):
        if self.info["selected"]:
            members *= self._wave(coords).reshape(members.shape[1:])
        return members

    def predict_points(self, query_coords, *, return_members=False):
        q = np.asarray(query_coords,dtype=float)
        pred = np.zeros((len(self.configs),len(q)),dtype=self.dtype)
        total = np.zeros(len(q))
        for lo,hi,pts,rr,cc,offset,weights in self.patches:
            w = self._taper(q[:,0],lo,hi,0)*self._taper(q[:,1],lo,hi,1)
            total += w
            active = np.flatnonzero(w)
            for k in range(0,len(active),2048):
                keep = active[k:k+2048]
                sq = cdist(q[keep],pts,"sqeuclidean")
                for member,(ell,coef,table) in enumerate(weights):
                    pred[member,keep] += w[keep]*(self._kernel(sq,ell) @ coef + offset)
        members = self._field(pred/total,q)
        dist = self.tree.query(q*self.step,k=1)[0]
        out = members.mean(0),members.var(0),dist
        return (*out,members) if return_members else out

    def predict_grid(self, shape, *, full=False, return_members=False):
        rows,cols = (np.linspace(0.,end,n) for end,n in zip(self.extent,shape))
        members = self._axes(rows,cols)
        coords = np.stack(np.meshgrid(rows,cols,indexing="ij"),axis=-1).reshape(-1,2)
        if full:
            self.kernel_mean = members.mean(0)
        members = self._field(members,coords)
        if not full:
            return members.mean(0)
        distance = self.tree.query(coords*self.step,k=1)[0].reshape(shape)
        out = members.mean(0),members.var(0),distance
        return (*out,members) if return_members else out

    def predict_full_map(self, shape, *, return_members=False):
        return self.predict_grid(shape,full=True,return_members=return_members)


# 첫 단계 측정값으로 분산 임계값 교정
def check_threshold(value, cost=2., guard=3.):
    def finite(x):
        return (not isinstance(x, bool) and isinstance(x, (int, float, np.integer, np.floating))
                and np.isfinite(x))
    if not finite(cost) or cost <= 0 or not finite(guard) or guard < 0:
        raise ValueError("THRESHOLD_COST는 양수, ROUGHNESS_GUARD는 0 이상의 유한한 수여야 합니다.")
    if isinstance(value, str) and value == "auto":
        return value
    if not finite(value) or value < 0:
        raise ValueError('VAR_THRESHOLD는 "auto" 또는 0 이상의 유한한 수여야 합니다.')
    return float(value)


def _new_ensemble(grid, phase, model_id, stride, rbf_configs):
    if model_id == 2:
        return MultiRBFEnsemble(grid, phase, stride, rbf_configs)
    if phase["selected"]:
        return PhaseKNNEnsemble(grid, phase)
    return FastKNNEnsemble(random_seed=2026, spacing=(grid.dx, grid.dy))


def _validation_loss(values, predicted):
    """오차 제곱의 합이 각 유효 성분에서 1이 되도록 맞춥니다. 0 진폭 위상은 제외합니다."""
    components = {}
    if np.iscomplexobj(values):
        components["amplitude"] = np.abs(predicted)-np.abs(values)
        valid = (np.abs(values)>0) & (np.abs(predicted)>0)
        phase = np.full(len(values), np.nan)
        diff = np.angle(predicted[valid])-np.angle(values[valid])
        phase[valid] = np.arctan2(np.sin(diff), np.cos(diff))
        components["phase"] = phase
    else:
        components["value"] = predicted-values
    scale = float(np.max(np.abs(values)))
    parts, scores = [], {}
    for channel, error in components.items():
        valid = np.isfinite(error)
        if not valid.any():
            continue
        power = np.where(valid, error, 0.)**2
        rmse = float(np.sqrt(power.sum()/valid.sum()))
        scores[channel] = rmse
        # 수치적으로 사실상 정확한 채널에 큰 가중치를 주지 않습니다.
        if rmse > 1e-10*(1. if channel == "phase" else scale):
            parts.append(power/power.sum())
    return (np.mean(parts,axis=0) if parts else None), scores


def _best_variance_split(v, loss, cost):
    """동일 분산 그룹을 쪼개지 않고, 포착 오차 비중 − 비용 × 선택 비율을 최대화합니다."""
    order = np.argsort(-v, kind="stable")
    sorted_v = v[order]
    cut = np.flatnonzero(np.r_[sorted_v[1:] != sorted_v[:-1], True])
    frac = np.r_[0., (cut+1)/len(v)]
    captured = np.r_[0., np.cumsum(loss[order])[cut]]
    gain = captured-cost*frac
    # 같은 이득이면 더 적은 점을 읽도록 가장 앞의 위치를 선택합니다.
    pos = int(np.flatnonzero(gain >= gain.max()-1e-12)[0])
    return (float(frac[pos]), float(captured[pos]), float(gain[pos]),
            float(sorted_v[cut[pos-1]]) if pos else None)


def _initial_roughness(grid, coords, values, phase):
    """각 축의 4차 차분을 에너지 정규화한 뒤 혼합 차분의 절댓값 중앙값을 구합니다."""
    axes = tuple(len(np.unique(c)) for c in coords.T)
    if min(axes)<5:
        return 0.
    if phase["selected"]:
        angle = _phase_angle(phase["selected"],phase["parameters"],_phase_uv(grid,coords))
        values = values*np.exp(-1j*angle)
    # 행 우선 순서의 규칙 초기 격자. 두 축에서 [1,-4,6,-4,1]의 L2 노름을 곱하면 70입니다.
    d = np.diff(np.diff(values.reshape(axes), n=4, axis=0),n=4,axis=1)/70.
    return float(np.median(np.abs(d)))


def calibrate_threshold(grid, coords, values, variance_map, phase, model_id, stride, rbf_configs,
                        requested, *, cost=2., guard=3.):
    """초기 실측 좌표와 값, 그 값으로만 만든 예측 분산을 사용합니다. 측정 함수는 받지 않습니다."""
    n = len(coords)
    auto = requested == "auto"
    info = dict(mode="auto" if auto else "fixed", n_initial=n, n_folds=0, threshold=None,
                model=MODEL_NAMES[model_id], cost=float(cost) if auto else None,
                guard=float(guard) if auto else None, cv_rmse={}, cv_fraction=None,
                captured_loss=None, cv_gain=None, cv_cutoff=None, mapped_variance=None,
                roughness_variance=None, n_midpoints=0, fallback=False, note="")
    if not auto:
        info.update(threshold=float(requested), note="지정한 분산 임계값을 사용합니다.")
        return info
    # 중간점은 분산의 척도만 확인하는 가상 좌표이며 실제 측정값은 읽지 않습니다.
    axes, between = [], []
    for c in coords.T:
        a = np.unique(c)
        axes.append(a)
        between.append((a[1:]+a[:-1])//2)
    half = [np.union1d(a,b) for a,b in zip(axes,between)]
    sy, sx = np.isin(half[0],axes[0]), np.isin(half[1],axes[1])
    mid = variance_map[np.ix_(*half)][~(sy[:,None] & sx[None,:])]
    info["n_midpoints"] = len(mid)
    scale = float(np.max(np.abs(values)))
    eps = max(float(np.finfo(float).tiny), (scale*1e-10)**2)
    background = (guard*_initial_roughness(grid,coords,values,phase))**2
    info["roughness_variance"] = float(background)

    def finish(base, message, fallback=False):
        info.update(threshold=float(max(eps, base+background)), mapped_variance=float(base),
                    fallback=fallback, note=message)
        return info

    if not len(mid):
        return finish(0., "초기 격자에서 이미 모든 위치를 측정했습니다.", True)
    if np.all(values==values[0]):
        return finish(0., "초기값이 일정해 수치 오차 수준의 양수 임계값을 사용합니다.", True)
    if n < 12 or min(map(len,axes)) < 2:
        return finish(np.median(mid), "초기점이 부족해 중간점 분산 중앙값을 사용합니다.", True)
    if not np.isfinite(mid).all():
        raise ValueError("초기 모델의 중간점 예측 분산에 유한하지 않은 값이 있습니다.")
    # 외부 검증점은 해당 분할의 위상 종류 선택·계수 계산·앙상블 학습 모두에서 제외합니다.
    folds = np.array_split(np.random.default_rng(417).permutation(n), 5)
    predicted = np.empty_like(values)
    v = np.empty(n)
    phase_folds = []
    for valid in folds:
        train = np.setdiff1d(np.arange(n),valid)
        ph = choose_phase(grid,coords[train],values[train],phase["requested"])
        phase_folds.append(ph["selected"])
        model = _new_ensemble(grid,ph,model_id,stride,rbf_configs)
        model.fit(coords[train],values[train],stage=1)
        predicted[valid], v[valid], _ = model.predict_points(coords[valid])
    if not np.isfinite(predicted).all() or not np.isfinite(v).all():
        raise ValueError("임계값 교차검증 중 유한하지 않은 예측값 또는 분산이 발생했습니다.")
    loss, scores = _validation_loss(values,predicted)
    info.update(n_folds=len(folds), cv_rmse=scores, fold_phases=phase_folds)
    if loss is None or np.ptp(v)<=eps:
        return finish(mid.max(), "검증 오차 또는 분산 차이가 미미하여 중간점 최대 분산을 사용합니다.", True)
    fraction, captured, gain, raw = _best_variance_split(v,loss,cost)
    info.update(cv_fraction=fraction, captured_loss=captured, cv_gain=gain, cv_cutoff=raw)
    # 검증점을 뺀 학습과 전체 초기점을 쓴 보간의 분산 크기 차이를 분위수로 보정합니다.
    mapped = float(np.quantile(mid,1.-fraction))
    if fraction == 0.:
        return finish(mapped, "검증 이득이 없어 중간점 최대 분산을 사용합니다.", True)
    return finish(mapped, "초기점 교차검증으로 분산 순위를 정하고 중간점 분산 척도로 변환했습니다.")


# 초기 기준 고정 또는 단계별 오차 피드백
POLICY_NAMES = {1: "초기 고정", 2: "동적 조정"}


def check_policy(policy, rate=.5, target=1., *, allow_both=False):
    choices = (0,1,2) if allow_both else (1,2)
    if (isinstance(policy,bool) or not isinstance(policy,(int,np.integer))
            or policy not in choices):
        raise ValueError(f"THRESHOLD_POLICY는 {choices} 중 하나를 고르세요.")
    for name,x in (("DYNAMIC_RATE",rate),("TARGET_RATIO",target)):
        if (isinstance(x,bool) or not isinstance(x,(int,float,np.integer,np.floating))
                or not np.isfinite(x) or x <= 0):
            raise ValueError(f"{name}에는 양의 유한한 실수를 입력하세요.")
    if rate>1:
        raise ValueError("DYNAMIC_RATE는 1 이하여야 합니다.")
    return int(policy)


def _error_reference(calibration, initial, target):
    """초기점 CV 오차를 기준으로 삼고 CV를 생략한 숫자 설정은 분산의 제곱근을 사용합니다."""
    scale = float(np.max(np.abs(initial)))
    scores = {k: float(v) for k,v in calibration["cv_rmse"].items()
              if v>1e-10*(1. if k=="phase" else scale)}
    if not scores and calibration["threshold"]>0 and not np.all(initial==initial[0]):
        sigma = float(np.sqrt(calibration["threshold"]))
        if np.iscomplexobj(initial):
            rms = float(np.sqrt(np.mean(np.abs(initial)**2)))
            scores = dict(amplitude=sigma, phase=min(float(np.pi),sigma/max(rms,1e-300)))
        else:
            scores = dict(value=sigma)
    return {k:float(v*target) for k,v in scores.items()}


def _next_threshold(current, calibration, reference, errors, count, rate):
    """현재 단계의 오차만 반영합니다. 반환한 값은 다음 단계부터 적용합니다."""
    ratios = [errors[k]/v for k,v in reference.items() if k in errors and v>0]
    if not count or not ratios or current<=0:
        return current, None
    ratio = float(np.linalg.norm(ratios)/np.sqrt(len(ratios)))
    # 소표본은 완만하게 갱신하고, 초기 고주파 보정 하한과 누적 변화 범위를 지킵니다.
    eta = rate*count/(count+32.)
    factor = float(np.clip(np.exp(-2.*eta*np.log(np.clip(ratio,0.5,2.))),0.5,2.))
    initial = calibration["threshold"]
    lower = max(initial/4.,calibration["roughness_variance"] or 0.)
    return float(np.clip(current*factor,lower,4.*initial)), ratio


def _feedback(stage,coords,values,previous_mean,threshold,calibration,reference,
              policy,rate,center_check,stride,shape):
    """학습 전 평균을 평가합니다. 모든 신규점의 오차와 조정용 표본의 오차를 구분합니다."""
    out = dict(prior_rmse={}, feedback_rmse={}, feedback_n=0, feedback_source="none",
               error_ratio=None, next_threshold=threshold)
    if stage==1 or not len(coords):
        return out
    predicted = previous_mean[tuple(coords.T)]
    errors = _validation_loss(values,predicted)[1]
    out.update(prior_rmse=errors, feedback_rmse=errors,feedback_n=len(coords),feedback_source="new")
    if stage==2 and center_check and stride>1:
        # 고분산으로 먼저 선택된 셀 중심까지 포함하되 불완전한 외곽 셀은 제외합니다.
        half = stride//2
        centers = np.all((coords%stride==half) &
                         (coords-half+stride<np.asarray(shape)),axis=1)
        if centers.any():
            errors = _validation_loss(values[centers],predicted[centers])[1]
            out.update(feedback_rmse=errors,feedback_n=int(centers.sum()),feedback_source="centers")
    candidate, ratio = _next_threshold(threshold,calibration,reference,errors,out["feedback_n"],rate)
    out.update(error_ratio=ratio)
    if policy==2 and stage<7:
        out["next_threshold"] = candidate
    return out


CENTER_NAMES = {1:"일괄", 2:"적응형"}


def check_centers(mode, fraction, tune, *, both=False):
    valid = (0,1,2) if both else (1,2)
    if isinstance(mode,bool) or not isinstance(mode,(int,np.integer)) or mode not in valid:
        raise ValueError(f"CENTER_MODE에는 {valid} 중 하나를 지정하세요.")
    if (isinstance(fraction,bool) or not isinstance(fraction,(int,float,np.integer,np.floating))
            or not 0 < fraction <= 1):
        raise ValueError("PILOT_FRACTION은 0보다 크고 1 이하인 수여야 합니다.")
    if not isinstance(tune,bool):
        raise ValueError("RBF_PILOT_TUNING에는 True 또는 False를 지정하세요.")


def _pilot_indices(ny,nx,fraction):
    """2×2 블록마다 위치가 교차하도록 우선순위를 정하고, 끝 블록도 포함합니다."""
    i,j = np.indices((ny,nx)).reshape(2,-1)
    block = (i//2)*((nx+1)//2)+j//2
    priority = 2*((i+j//2)%2) + ((j+i//2)%2)
    order = np.lexsort((priority,block))
    first = np.r_[True,np.diff(block[order])!=0]
    layer = np.arange(len(order))-np.maximum.accumulate(np.where(first,np.arange(len(order)),0))
    # 블록 한 층을 일부만 채울 때 공간에 고르게 흩어진 순서를 사용합니다.
    rng = np.random.default_rng(2026)
    pick = np.lexsort((rng.permutation(len(order)),layer))
    return np.sort(order[pick[:int(np.ceil(fraction*len(order)))]])


def _pilot_bank(grid, info, stride, configs, initial, z, pilot, observed, prior):
    """초기점만으로 훈련한 모델들의 파일럿 예측을 비교합니다. 모든 유효 성분의 파일럿 RMSE가 개선되어야 교체합니다."""
    banks = {
        "original":configs,
        "medium":((.95,1e-9),(1.,1e-8),(1.1,1e-8),(1.25,1e-8),(1.4,1e-8)),
        "smooth":tuple((v,1e-10) for v in (1.3,1.4,1.5,1.6,1.7))
    }
    winner, best = "original", 1.
    scores = {"original":_validation_loss(observed,prior)[1]}
    base = scores["original"]
    if len(pilot)>=16 and all(v>0 for v in base.values()):
        for name in ("medium","smooth"):
            m = MultiRBFEnsemble(grid,info,stride,banks[name])
            m.fit(initial,z)
            err = _validation_loss(observed,m.predict_points(pilot)[0])[1]
            scores[name] = err
            ratio = max(err.get(k,np.inf)/v for k,v in base.items())
            if ratio < best:
                winner,best = name,ratio
    return winner,banks[winner],scores


def _after_pilot(grid, centers, ids, observed, prior, reference, provisional, candidates,
                 threshold, stats):
    """재학습한 모델로 비중심 후보를 재검사하고 파일럿 오차와 분산으로 중심을 선별합니다."""
    pilot = centers[ids]
    loss,errors = _validation_loss(observed,prior)
    rel = [v/reference[k] for k,v in errors.items() if reference.get(k,0)>0]
    ratio = float(np.linalg.norm(rel)/np.sqrt(len(rel))) if rel else float(loss is not None)
    remaining = np.delete(centers,ids,axis=0)
    outside = np.ones(grid.shape,dtype=bool)
    outside[tuple(centers.T)] = False
    other = candidates[outside[tuple(candidates.T)]]
    query = np.vstack((remaining,other))
    if not len(query):
        return other,ratio
    _,variance,dist = provisional.predict_points(query)
    n = len(remaining)
    local = stats["complexity_map"][tuple(other.T)]
    scale = stats["curr_stride"]*_reference_step(grid.dx,grid.dy)
    bonus = .25*threshold*local**2*np.clip(dist[n:]/scale,0.,1.5)
    keep = other[variance[n:]+bonus>=threshold]
    # 선행 오차가 초기 CV 오차와 같으면 남은 중심의 절반을 확인합니다.
    count = int(np.ceil(n*ratio/(1.+ratio))) if ratio>1e-10 else 0
    if count:
        d,idx = cKDTree(grid.xy(pilot)).query(grid.xy(remaining),k=list(range(1,min(len(ids),4)+1)))
        w = 1./np.maximum(d,1e-30)**2
        nearby = (np.average(loss[idx],weights=w,axis=1) if loss is not None else np.zeros(n))
        def rank(v):
            ordered = np.sort(v)
            return (np.searchsorted(ordered,v,"left")+np.searchsorted(ordered,v,"right"))/(2.*n)
        priority = .6*rank(variance[:n]) + .4*rank(nearby)
        keep = np.vstack((remaining[np.argsort(-priority,kind="stable")[:count]],keep))
    return keep,ratio


SCAN_ORDER_NAMES = {0: "기존 순서", 1: "동심원", 2: "나선형"}


def _check_route(grid, scan_order, order_scope, scan_center, turn_spacing):
    if not _integer(scan_order) or scan_order not in SCAN_ORDER_NAMES:
        raise ValueError("SCAN_ORDER에는 0(기존), 1(동심원), 2(나선형)를 지정하세요.")
    if not isinstance(order_scope, str) or order_scope not in ("all", "centers"):
        raise ValueError('ORDER_SCOPE는 "all" 또는 "centers"입니다.')
    if scan_center is None:
        scan_center = (grid.x[0] + grid.lengths[0]/2, grid.y[0] + grid.lengths[1]/2)
    center = np.asarray(scan_center)
    if center.shape != (2,) or center.dtype.kind not in "iuf" or not np.all(np.isfinite(center)):
        raise ValueError("SCAN_CENTER는 None 또는 유한한 좌표 (x, y)입니다.")
    x, y = map(float, center)
    if not (grid.x[0] <= x <= grid.x[-1] and grid.y[0] <= y <= grid.y[-1]):
        raise ValueError("SCAN_CENTER를 측정 범위 안에 지정하세요.")
    if turn_spacing is not None:
        step = np.asarray(turn_spacing)
        if step.ndim or step.dtype.kind not in "iuf" or not np.isfinite(step) or float(step) <= 0:
            raise ValueError("TURN_SPACING은 None 또는 양의 유한한 실수입니다.")
        turn_spacing = float(step)
    return (x, y), turn_spacing


def _route_indices(grid, coords, order, center, spacing, center_mask=None):
    """이미 선택한 점들의 순열만 계산합니다. 반환값은 방문 순서와 실제 사용한 간격입니다."""
    perm = np.arange(len(coords))
    if order == 0 or len(coords) < 2:
        return perm, None
    slots = perm if center_mask is None else np.flatnonzero(center_mask[tuple(coords.T)])
    if len(slots) < 2:
        return perm, None
    pts = grid.xy(coords[slots])
    if spacing is None:
        # 불규칙한 부분 격자에서도 실제 측정 좌표의 간격으로 한 바퀴의 폭을 정합니다.
        nearest = cKDTree(pts).query(pts, k=2)[0][:, 1]
        spacing = float(np.median(nearest))
    dx, dy = (pts - center).T
    r = np.hypot(dx, dy)
    a = np.mod(np.arctan2(dy, dx) / (2*np.pi), 1.0)
    # 첫 행이 위에 오는 기존 그림에서는 +x 방향부터 시계 방향입니다.
    # 나선에서는 r = spacing * (turn + a)에 가장 가까운 회전을 찾습니다.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scaled = r / spacing
    if not np.isfinite(scaled).all():
        raise ValueError("경로 간격이 너무 작습니다. TURN_SPACING과 좌표 단위를 확인하세요.")
    turn = np.floor(scaled + .5 - (a if order == 2 else 0.))
    # 중심에 가장 가까운 점부터 시작합니다. 동률이면 +x를 기준으로 각도가 작은 점을 택합니다.
    nearest = np.min(r)
    eps = 32 * np.finfo(float).eps * max(nearest, min(grid.dx, grid.dy))
    first = np.flatnonzero(r <= nearest + eps)
    start = first[np.argmin(a[first])]
    idx = np.lexsort((pts[:, 0], pts[:, 1], r, a, turn))
    idx = np.r_[start, idx[idx != start]]
    perm[slots] = slots[idx]
    return perm, spacing


def order_grid_points(grid, coords, scan_order=0, *, scan_center=None, turn_spacing=None):
    """한 묶음의 (행, 열) 배열을 새 순서로 반환합니다. 장비를 호출하지 않습니다."""
    center, spacing = _check_route(grid, scan_order, "all", scan_center, turn_spacing)
    coords = np.asarray(coords)
    if coords.size == 0 and coords.shape in ((0,), (0, 2)):
        return np.empty((0, 2), dtype=int)
    if (coords.ndim != 2 or coords.shape[1] != 2 or coords.dtype.kind not in "iu"
            or (coords < 0).any() or (coords >= np.asarray(grid.shape)).any()):
        raise ValueError("coords에 유효한 (행, 열) 정수 배열을 입력하세요.")
    if len(np.unique(coords, axis=0)) != len(coords):
        raise ValueError("측정점 목록이 중복되었습니다.")
    indices, _ = _route_indices(grid, coords, scan_order, center, spacing)
    return coords[indices]


def _in_fit_order(values, perm):
    """호출 순서로 반환된 값을 후보 선정 순서로 되돌립니다."""
    values = np.asarray(values)
    if values.shape != (len(perm),):
        raise ValueError("요청한 좌표마다 측정값이 정확히 한 개씩 필요합니다.")
    restored = np.empty_like(values)
    restored[perm] = values
    return restored


def _cell_center_mask(grid, stride, enabled):
    mask = np.zeros(grid.shape, dtype=bool)
    if enabled and stride > 1:
        axes = [np.arange(0, n, stride) for n in grid.shape]
        mid = [(a[:-1]+a[1:])//2 for a in axes]
        mask[np.ix_(*mid)] = True
    return mask


def plot_scan_routes(result, stage=1):
    """같은 단계에서 확정된 점의 세 가지 요청 경로를 추가 측정 없이 비교합니다."""
    from matplotlib.collections import LineCollection
    if not _integer(stage) or not 1 <= stage <= len(result["history"]):
        raise ValueError("경로를 볼 단계는 1~7입니다.")
    h = result["history"][stage-1]
    grid = result["grid"]
    scope = result["order_scope"]
    cmask = (_cell_center_mask(grid, result["history"][0]["stride"], result["center_check"])
             if scope == "centers" else None)
    raw = h["fit_coords"]
    n_pilot = h["pilot_count"]
    groups = [part for part in (raw[:n_pilot], raw[n_pilot:]) if len(part)]
    groups.extend(h.get("fmax_groups", []))
    panels = [("Original", 0), ("Concentric rings", 1), ("Spiral", 2)]
    fig, axes = plt.subplots(1,3,figsize=(13.5,5.55), constrained_layout=True)
    for ax, (title, code) in zip(axes, panels):
        block = []
        for group in groups:
            ids, _ = _route_indices(grid, group, code, result["scan_center"],
                                     result["turn_spacing"], cmask)
            block.append(group[ids])
        coords = np.vstack(block) if block else raw
        xy = grid.xy(coords)
        grid.set_axes(ax, 3)
        ax.set_xlim(grid.x[0]-.043*grid.lengths[0], grid.x[-1]+.043*grid.lengths[0])
        ax.set_ylim(grid.y[-1]+.043*grid.lengths[1], grid.y[0]-.043*grid.lengths[1])
        ax.tick_params(axis="both", labelsize=9, color="#99AAB8")
        for spine in ax.spines.values():
            spine.set_color("#B6C5CE")
        ax.set_title(title + ("  [selected]" if result["scan_order"] == code else ""),
                     fontsize=12, color="#065F61" if result["scan_order"] == code else "#19324C")
        ax.set_xlabel("x")
        if len(xy):
            if len(xy)>1:
                segments = np.stack((xy[:-1],xy[1:]),axis=1)
                colors = plt.get_cmap("viridis")(np.linspace(.04,.84,len(segments)))
                # 긴 이동은 점선으로 구분해 가장자리의 반복 점프가 원처럼 보이지 않게 합니다.
                lengths = np.linalg.norm(np.diff(xy,axis=0),axis=1)
                long = lengths > 2.25*np.median(lengths)
                normal = ~long
                if n_pilot and len(groups)==2:
                    ax.plot(*xy[n_pilot-1:n_pilot+1].T, "--", color="#BD6726", lw=1.3)
                    long[n_pilot-1] = normal[n_pilot-1] = False
                if long.any():
                    ax.add_collection(LineCollection(segments[long], colors="#8294A7", linewidths=.75,
                                                     linestyles="dashed", alpha=.6))
                if normal.any():
                    ax.add_collection(LineCollection(segments[normal], colors=colors[normal],
                                                     linewidths=1.45 if len(xy)<500 else .65))
            ax.scatter(*xy.T, s=7 if len(xy)<500 else 2.5, c=np.linspace(.04,.84,len(xy)),
                       vmin=0, vmax=1, cmap="viridis", lw=0, zorder=3)
            ax.scatter(*xy[0], s=76, color="#126648", edgecolors="white", zorder=4, label="Start")
            ax.scatter(*xy[-1], marker="X", s=82, color="#CF392B", edgecolors="white", zorder=5, label="End")
            length = np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()
            ax.set_xlabel(f"x    /    length {length:.4g}")
        else:
            ax.text(.5,.5,"No new points",ha="center",transform=ax.transAxes)
        if n_pilot and len(groups)==2:
            ax.scatter(*xy[n_pilot], marker="D",s=40,c="#BD6726",edgecolors="white",zorder=5)
    axes[0].set_ylabel("y")
    scope_text = "all new points" if scope=="all" else "cell-center slots only"
    note = "Start = green dot   /   End = red X   /   Long move = dashed line" + ("   /   Diamond = second batch" if n_pilot and len(groups)==2 else "")
    fig.suptitle(f"Stage {stage}   ·   {len(coords)} points   ·   {scope_text}\n{note}",fontsize=13)
    return fig


def run_adaptive_stages(shape, mode, base_stride, var_threshold, acquire, *, on_stage=None,
                        return_members=False, phase_correction=0, regression_model=1,
                        rbf_configs=None, center_check=False, threshold_cost=2., roughness_guard=3.,
                        threshold_policy=1, dynamic_rate=.5, target_ratio=1.,
                        center_mode=1, pilot_fraction=.25, rbf_pilot_tuning=False,
                        scan_order=0, order_scope="all", scan_center=None, turn_spacing=None):
    """검증과 실측에 공통으로 쓰는 7단계 측정. acquire는 요청한 좌표의 값만 반환합니다."""
    grid = shape if isinstance(shape, ScanGrid) else ScanGrid(shape)
    shape = grid.shape
    H, W = shape
    if mode not in ("real", "complex"):
        raise ValueError("실수 또는 복소수 모드를 고르세요.")
    regression_model = check_regressor(regression_model)
    if regression_model == 2:
        rbf_configs = rbf_settings(rbf_configs)
    if not isinstance(center_check,bool):
        raise ValueError("CENTER_CHECK에는 True 또는 False를 입력하세요.")
    check_centers(center_mode,pilot_fraction,rbf_pilot_tuning)
    center_info = dict(total=0,pilot=0,selected=0,final=0,ratio=None,
                       bank="original" if regression_model==2 else None,validation={})
    centers = np.empty((0,2),dtype=int)
    clock = dict(phase=0., fit=0., predict=0., selection=0., acquisition=0.)
    phase_correction = check_phase_option(phase_correction)
    base_stride = grid.initial_stride(base_stride)
    var_threshold = check_threshold(var_threshold,threshold_cost,roughness_guard)
    threshold_policy = check_policy(threshold_policy,dynamic_rate,target_ratio)
    clock["calibration"] = clock["feedback"] = 0.

    scan_center, turn_spacing = _check_route(grid, scan_order, order_scope, scan_center, turn_spacing)
    slot_mask = _cell_center_mask(grid, base_stride, center_check) if order_scope == "centers" else None
    visit_coords = np.empty((0, 2), dtype=int)
    mask = np.zeros(shape, dtype=bool)
    readings = np.full(shape, np.nan, dtype=complex if mode == "complex" else float)
    spacing = (grid.dx, grid.dy)
    model = None
    history = []
    measured_coords = np.empty((0, 2), dtype=int)
    stages = np.empty(0, dtype=int)
    result = dict(grid=grid, **grid.metadata(), mode=mode, history=history, measured=readings, mask=mask)
    result.update(scan_order=int(scan_order), order_scope=order_scope, scan_center=scan_center,
                  turn_spacing=turn_spacing, order_name=SCAN_ORDER_NAMES[scan_order])
    result.update(center_mode=int(center_mode),center_name=CENTER_NAMES[center_mode] if center_check else "중심 점검 끔",
                  center_info=center_info,pilot_fraction=float(pilot_fraction),rbf_pilot_tuning=rbf_pilot_tuning)
    result.update(regression_model=regression_model, model_name=MODEL_NAMES[regression_model],
                  rbf_configs=rbf_configs if regression_model==2 else None, center_check=center_check,
                  timing=clock, threshold_policy=threshold_policy, policy_name=POLICY_NAMES[threshold_policy],
                  dynamic_rate=float(dynamic_rate),target_ratio=float(target_ratio))
    for stage in range(1, 8):
        begin = perf_counter()
        if stage == 1:
            row, col = np.mgrid[0:H:base_stride, 0:W:base_stride]
            coords = np.column_stack((row.ravel(), col.ravel()))
            stats = dict(curr_stride=base_stride, n_candidates=len(coords), n_skipped_by_var=0)
        else:
            # 후보의 4차 미분과 국소 FFT는 보정 후의 앙상블 평균으로 계산합니다.
            candidate_mean = model.kernel_mean if isinstance(model, (PhaseKNNEnsemble, MultiRBFEnsemble)) else mean
            coords, stats = select_adaptive_candidates(
                candidate_mean, variance, distance, mask, stage, base_stride, var_threshold, spacing=spacing
            )

        checked = rejected_after_pilot = 0
        pilot_values = None
        pilot_visit = np.empty((0, 2), dtype=int)
        pilot_step = None
        if stage == 2 and center_check and base_stride > 1:
            axes = [np.arange(0,n,base_stride) for n in shape]
            mid = [(a[:-1]+a[1:])//2 for a in axes]
            add = np.zeros(shape, dtype=bool)
            add[np.ix_(*mid)] = True
            add[mask] = False
            centers = np.argwhere(add)
            center_info["total"] = len(centers)
            if center_mode==2 and len(centers):
                ids = _pilot_indices(len(mid[0]),len(mid[1]),pilot_fraction)
                pilot = centers[ids]
                center_info["pilot"] = len(pilot)
                pilot_perm, pilot_step = _route_indices(grid, pilot, scan_order, scan_center, turn_spacing, slot_mask)
                pilot_visit = pilot[pilot_perm]
                clock["selection"] += perf_counter()-begin
                begin = perf_counter()
                raw = acquire(stage, pilot_visit)
                clock["acquisition"] += perf_counter()-begin
                begin = perf_counter()
                if raw is None:
                    raise RuntimeError("적응형 셀 중심 측정에는 동기식 파일럿 응답이 필요합니다.")
                pilot_values = _in_fit_order(raw, pilot_perm)
                if (pilot_values.shape!=(len(pilot),) or not np.isfinite(pilot_values).all()
                        or np.iscomplexobj(pilot_values)!=(mode=="complex")):
                    raise ValueError("파일럿 점마다 측정 모드와 일치하는 유한한 값이 필요합니다.")
                prior = mean[tuple(pilot.T)]
                z0 = readings[tuple(measured_coords.T)]
                if regression_model==2 and rbf_pilot_tuning:
                    bank,rbf_configs,validation = _pilot_bank(grid,info,base_stride,rbf_configs,
                                             measured_coords,z0,pilot,pilot_values,prior)
                    center_info.update(bank=bank,validation=validation)
                    result["rbf_configs"] = rbf_configs
                provisional = _new_ensemble(grid,info,regression_model,base_stride,rbf_configs)
                provisional.fit(np.vstack((measured_coords,pilot)),np.r_[z0,pilot_values],stage=stage)
                selected,ratio = _after_pilot(grid,centers,ids,pilot_values,prior,reference,
                                             provisional,coords,var_threshold,stats)
                center_info.update(ratio=ratio,selected=len(pilot)+int(add[tuple(selected.T)].sum()))
                # 2단계 종료 후의 전체 모델도 선택한 RBF 설정을 사용합니다.
                if regression_model==2 and rbf_pilot_tuning:
                    model = _new_ensemble(grid,info,regression_model,base_stride,rbf_configs)
                add[tuple(coords.T)] = False
                checked = int(add[tuple(pilot.T)].sum()+add[tuple(selected.T)].sum())
                rejected_after_pilot = len(coords)+checked-len(pilot)-len(selected)
                coords = selected
            else:
                center_info["selected"] = len(centers)
                add[tuple(coords.T)] = False
                checked = int(add.sum())
                if checked:
                    coords = np.vstack((coords,np.argwhere(add)))
        # 선행점의 결과로 다음 요청이 확정된 뒤에만 경로를 계산합니다.
        perm, step = _route_indices(grid, coords, scan_order, scan_center, turn_spacing, slot_mask)
        requested = coords[perm]
        clock["selection"] += perf_counter()-begin
        begin = perf_counter()
        batch = (np.empty(0,dtype=readings.dtype) if pilot_values is not None and not len(coords)
                 else acquire(stage, requested))
        clock["acquisition"] += perf_counter()-begin
        if batch is None:
            if pilot_values is not None:
                raise RuntimeError("적응형 셀 중심 측정에는 동기식 응답이 필요합니다.")
            # 응답이 없는 요청 좌표는 누적 실측과 최종 통계에서 제외합니다.
            return dict(result, status="waiting", pending_stage=stage, requested_coords=requested,
                        requested_xy=grid.xy(requested), coords=visit_coords, coords_xy=grid.xy(visit_coords),
                        stages=stages, n_measured=len(measured_coords))
        visits = np.vstack((pilot_visit, requested)) if len(pilot_visit) else requested
        visit_coords = np.vstack((visit_coords, visits))
        values = _in_fit_order(batch, perm)
        if values.shape != (len(coords),) or not np.isfinite(values).all():
            raise ValueError(f"{stage}단계의 요청 좌표마다 유한한 측정값이 하나씩 필요합니다.")
        if pilot_values is not None:
            if len(values) and np.iscomplexobj(values)!=(mode=="complex"):
                raise ValueError("2단계의 측정값과 모드가 일치하지 않습니다.")
            coords = np.vstack((pilot,coords))
            values = np.concatenate((pilot_values,values))
        if stage>1:
            begin = perf_counter()
            feedback = _feedback(stage,coords,values,mean,var_threshold,calibration,reference,
                                threshold_policy,dynamic_rate,center_check,base_stride,shape)
            if pilot_values is not None:
                prior_all = feedback["prior_rmse"]
                feedback = _feedback(stage,pilot,pilot_values,mean,var_threshold,calibration,reference,
                                     threshold_policy,dynamic_rate,center_check,base_stride,shape)
                feedback.update(prior_rmse=prior_all,feedback_source="pilot")
            clock["feedback"] += perf_counter()-begin
        if len(coords):
            if np.iscomplexobj(values) != (mode == "complex"):
                raise ValueError(f"{stage}단계의 측정값과 {mode} 모드가 일치하지 않습니다.")
            if stage == 1:
                begin = perf_counter()
                info = choose_phase(grid, coords, values, phase_correction)
                result["phase_info"] = info
                model = _new_ensemble(grid,info,regression_model,base_stride,rbf_configs)
                clock["phase"] += perf_counter()-begin
            positions = tuple(coords.T)
            readings[positions] = values
            mask[positions] = True
            # 모델에는 원래의 후보 순서를 전달해 동거리 이웃 처리와 부분 표본 추출을 유지합니다.
            measured_coords = np.vstack((measured_coords, coords))
            stages = np.concatenate((stages, np.full(len(coords), stage, dtype=int)))
            begin = perf_counter()
            model.fit(measured_coords, readings[tuple(measured_coords.T)], stage=stage)
            clock["fit"] += perf_counter()-begin
            begin = perf_counter()
            maps = model.predict_full_map(shape, return_members=return_members)
            mean, variance, distance = maps[:3]
            clock["predict"] += perf_counter()-begin
            if stage == 1:
                begin = perf_counter()
                calibration = calibrate_threshold(grid,coords,values,variance,info,regression_model,
                                                  base_stride,rbf_configs,var_threshold,
                                                  cost=threshold_cost,guard=roughness_guard)
                var_threshold = calibration["threshold"]
                reference = _error_reference(calibration,values,target_ratio)
                feedback = _feedback(stage,coords,values,None,var_threshold,calibration,reference,
                                    threshold_policy,dynamic_rate,center_check,base_stride,shape)
                result.update(threshold_info=calibration,var_threshold=var_threshold,error_reference=reference)
                if calibration["mode"] == "auto":
                    clock["calibration"] = perf_counter()-begin

        # 신규 측정이 0점인 단계는 모델을 그대로 유지하고 다음 단계로 진행합니다.
        recon = mean.copy()
        if stage > 1:
            recon[mask] = readings[mask]
        record = dict(grid=grid, stage=stage, stride=stats["curr_stride"], candidates=stats["n_candidates"],
                      skipped=stats["n_skipped_by_var"], checked=checked, rejected_after_pilot=rejected_after_pilot,
                      new_measured=len(coords),
                      cum_measured=len(measured_coords), new_coords=visits, fit_coords=coords,
                      pilot_count=len(pilot_visit), pilot_spacing=pilot_step, batch_spacing=step,
                      mu_map=recon, var_map=variance, var_threshold=var_threshold,**feedback)
        var_threshold = feedback["next_threshold"]
        result["final_threshold"] = var_threshold
        history.append(record)
        if on_stage is not None:
            on_stage(record)

    if return_members:
        result["members"] = maps[3]
    center_info["final"] = int(mask[tuple(centers.T)].sum())
    history[-1]["ensemble_mean"] = mean
    history[-1]["model_name"] = result["model_name"]
    return dict(result, status="complete", coords=visit_coords, coords_xy=grid.xy(visit_coords), stages=stages,
                n_measured=len(measured_coords), prediction=mean, reconstruction=recon,
                variance=variance, last_stats=stats, model=model)


# 실측값의 공간 주파수와 균일 격자


class FrequencyUnavailable(ValueError):
    """유효한 측정 기록이지만 비교 격자를 정할 주파수 정보가 부족합니다."""


def estimate_f_max(measured_mask, measured_values, Lx, Ly, energy_fraction=0.99, *, method="linear"):
    """마스크 순서의 실측값에서 유효 최대 공간 주파수(cycles/unit)를 추정합니다."""
    field = _interpolate_field(measured_mask,measured_values,Lx,Ly,energy_fraction,method)
    return _grid_f_max(field, Lx, Ly, energy_fraction)


def _interpolate_field(measured_mask, measured_values, Lx, Ly, energy_fraction, method):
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
    field = griddata(points, values, (x[None, :], y[:, None]), method=method)
    r, c = np.nonzero(np.isnan(field))
    if r.size:
        field[r, c] = griddata(points, values, (x[c], y[r]), method="nearest")

    if method == "cubic":
        field[measured_mask] = values
    return field


def estimate_ground_truth_f_max(field, Lx, Ly, energy_fraction=0.99):
    """최종 격자의 전체 정답으로 유효 최대 공간 주파수를 계산합니다. 보간과 추가 측정은 없습니다."""
    field = np.asarray(field, dtype=np.complex128 if np.iscomplexobj(field) else np.float64)
    if field.ndim != 2 or min(field.shape) < 3 or not np.isfinite(field).all():
        raise ValueError("최종 격자의 정답은 각 축에 3개 이상의 유한한 값을 갖는 2차원 배열이어야 합니다.")
    if not (np.isfinite(Lx) and np.isfinite(Ly) and Lx > 0 and Ly > 0 and 0 < energy_fraction <= 1):
        raise ValueError("양수인 축 길이와 에너지 비율(0 초과 1 이하)을 확인하세요.")
    if np.all(field == field.flat[0]):
        raise FrequencyUnavailable("정답이 일정하여 0보다 큰 주파수를 추정할 수 없습니다.")
    return _grid_f_max(field, Lx, Ly, energy_fraction)


def _grid_f_max(field, Lx, Ly, energy_fraction):
    """두 입력에 같은 가중 평균 제거, Hann 창, 2D FFT, 반경별 에너지 누적을 적용합니다."""
    freq,cumulative = _radial_energy(field,Lx,Ly)
    return float(freq[np.searchsorted(cumulative, energy_fraction*cumulative[-1])])


def _radial_energy(field,Lx,Ly):
    H, W = field.shape
    window = np.outer(np.hanning(H), np.hanning(W))
    centered = field - np.average(field, weights=window)
    power = np.abs(np.fft.fft2(centered * window)) ** 2
    power[0, 0] = 0.0

    fx = np.fft.fftfreq(W, d=Lx / (W - 1))
    fy = np.fft.fftfreq(H, d=Ly / (H - 1))
    freq = np.hypot(fx[None, :], fy[:, None]).ravel()
    order = np.argsort(freq)
    cumulative = np.cumsum(power.ravel()[order])
    if not np.isfinite(cumulative[-1]):
        raise FrequencyUnavailable("주파수 에너지가 계산 범위를 넘어 f_max를 산출할 수 없습니다.")
    if cumulative[-1] <= 0:
        raise FrequencyUnavailable("창 적용 후 주파수를 추정할 신호 에너지가 없습니다.")
    return freq[order], cumulative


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


def measured_grid_stats(mask, readings, Lx, Ly, energy_fraction=0.99, *, method="linear"):
    """같은 측정값의 f_max로 입력 격자의 축별 k와 k=10 비교 격자를 구합니다."""
    ny, nx = mask.shape
    values = readings[mask]
    final_grid = _grid_counts(nx, ny, values.size)
    note = None
    try:
        frequency = estimate_f_max(mask, values, Lx, Ly, energy_fraction, method=method)
    except FrequencyUnavailable as exc:
        frequency, note = None, str(exc)
        final_grid.update(kx=None, ky=None, k=None)
    else:
        # 양 끝점이 포함된 N개 점에는 N-1개 간격이 있습니다.
        kx = (nx - 1) / (2 * frequency * Lx)
        ky = (ny - 1) / (2 * frequency * Ly)
        final_grid.update(kx=kx, ky=ky, k=min(kx, ky))
    return dict(measurement_stats(values.size, frequency, Lx, Ly), final_grid=final_grid, frequency_note=note)

def _check_fmax(mode, budget):
    if not _integer(mode) or mode not in (0, 1, 2):
        raise ValueError("FMAX_MODE는 0(기존 선형), 1(3차 보간), 2(적응형)입니다.")
    if not _integer(budget) or budget < 0:
        raise ValueError("FMAX_BUDGET은 0 이상의 정수입니다.")


def _frequency_check_points(mask, count):
    # 미측정 위치를 행 우선으로 나누고 각 구간 안에서 한 점을 뽑아 정규 격자와의 중첩을 피합니다.
    pool = np.flatnonzero(~mask)
    rng = np.random.default_rng(42)
    idx = ((np.arange(count) + rng.random(count)) * len(pool) / count).astype(int)
    return np.column_stack(np.unravel_index(pool[idx], mask.shape))


def _frequency_candidates(mask, readings, step, count):
    """드문 고대비 구조를 좁혀 가며 매 묶음의 일부는 넓은 공백을 점검합니다."""
    from scipy.spatial import Delaunay
    rc = np.argwhere(mask)
    z = readings[mask]
    offset, neighbors = Delaunay(rc * step).vertex_neighbor_vertices
    rows = np.repeat(np.arange(len(rc)), np.diff(offset))
    keep = rows < neighbors
    i, j = rows[keep], neighbors[keep]
    mid = (rc[i] + rc[j] + 1) // 2
    keep = ~mask[tuple(mid.T)]
    mid, i, j = mid[keep], i[keep], j[keep]
    length = np.linalg.norm((rc[i]-rc[j])*step, axis=1)
    # 창 주변의 우선순위가 0이 되지 않도록 30%를 남깁니다. 긴 변은 탐색 범위가 큽니다.
    window = np.prod(np.sin(mid*np.pi/(np.array(mask.shape)-1))**2, axis=1)
    score = np.abs(z[i]-z[j]) * (.3 + .7*window) * np.sqrt(length)
    gaps = count // 20
    choose = np.r_[np.argsort(-score)[:count-gaps], np.argsort(-length)[:gaps]]
    return np.unique(mid[choose], axis=0)


def _frequency_probes(scan, acquire, budget):
    """회귀 학습 후 정답과 무관한 추가 실측. 배치별로 측정 순서를 유지합니다."""
    grid, mask, z = scan["grid"], scan["mask"], scan["measured"]
    h = scan["history"][-1]
    groups, visits = [], []
    remaining = min(int(budget), int(np.ceil(mask.size*.01)), mask.size-scan["n_measured"])
    scan["fmax_limit"] = remaining
    if not remaining:
        scan["fmax_status"] = "추가 예산 없음" if not budget else "전체 측정 완료"
        return
    cmask = (_cell_center_mask(grid, scan["history"][0]["stride"], scan["center_check"])
             if scan["order_scope"] == "centers" else None)
    step = np.array([grid.dy, grid.dx])
    step /= step.max()
    def measure(q):
        ij = tuple(q.T)
        if mask[ij].any() or len(np.unique(q,axis=0)) != len(q):
            raise RuntimeError("주파수 점검 좌표가 중복되었습니다.")
        perm, _ = _route_indices(grid, q, scan["scan_order"], scan["scan_center"], scan["turn_spacing"], cmask)
        start = perf_counter()
        values = _in_fit_order(acquire(7, q[perm]), perm)
        scan["timing"]["acquisition"] += perf_counter()-start
        if (values.shape != (len(q),) or not np.isfinite(values).all()
                or np.iscomplexobj(values) != (scan["mode"]=="complex")):
            raise ValueError("주파수 점검에서 측정값의 개수, 자료형 또는 유한성을 확인하세요.")
        mask[ij], z[ij] = True, values
        groups.append(q)
        visits.append(q[perm])
        return values

    n = min(remaining, 128, max(12, remaining//8))
    q = _frequency_check_points(mask, n)
    # 반드시 점검 측정 전의 자료로 예측합니다. 영역 가장자리에는 최근접 값을 사용합니다.
    xy = np.argwhere(mask)*step
    pred = griddata(xy, z[mask], q*step, method="cubic")
    exterior = ~np.isfinite(pred)
    if exterior.any():
        pred[exterior] = griddata(xy, z[mask], q[exterior]*step, method="nearest")
    observed = measure(q)
    remaining -= n
    w = np.prod(np.sin(q*np.pi/(np.array(mask.shape)-1))**4, axis=1)
    if w.sum() < 1.e-10:
        w = np.ones(n)
    scale = max(float(np.max(np.abs(z[mask]))), np.finfo(float).tiny)
    v = observed/scale
    signal = np.sqrt(np.average(np.abs(v-np.average(v,weights=w))**2, weights=w))
    err = np.sqrt(np.average(np.abs(v-pred/scale)**2, weights=w))
    ratio = float(err/max(signal, 1e-10))
    scan.update(fmax_pilot_n=n, fmax_check_ratio=ratio, fmax_status="점검 후 종료")
    if ratio > .05:
        scan["fmax_status"] = "국소 보강" if remaining else "점검 예산 소진"
        for i, size in enumerate(np.array_split(np.arange(remaining), 12)):
            if not len(size):
                break
            # 예산 3/4 부근의 중간 추정값은 수렴 진단용입니다.
            if i == 9:
                scan["fmax_checkpoint"] = measured_grid_stats(mask,z,*grid.lengths,
                                            scan["energy_fraction"],method="cubic")["f_max"]
            selected = _frequency_candidates(mask,z,step,len(size))
            if not len(selected):
                break
            measure(selected)
    added = np.vstack(visits)
    total = scan["n_measured"] + len(added)
    scan.update(coords=np.vstack((scan["coords"],added)),
                coords_xy=np.vstack((scan["coords_xy"],grid.xy(added))),
                stages=np.r_[scan["stages"],np.full(len(added),7,int)],
                n_measured=total, n_fmax_extra=len(added))
    h.update(new_coords=np.vstack((h["new_coords"],added)), fmax_groups=groups,
             new_measured=h["new_measured"]+len(added),cum_measured=total,n_fmax_extra=len(added))
    # 점검이 끝난 다음 FMAX_REFIT 설정에 따라 모델과 복원 영상을 함께 갱신합니다.
    scan["reconstruction"][mask] = z[mask]
    h["mu_map"] = scan["reconstruction"]


def _update_frequencies(scan, acquire, mode, budget, fraction):
    start, old_io = perf_counter(), scan["timing"]["acquisition"]
    lengths = scan["grid"].lengths
    def stats(method):
        return measured_grid_stats(scan["mask"],scan["measured"],*lengths,fraction,method=method)
    prior = stats("linear")
    scan.update(energy_fraction=fraction,fmax_mode=int(mode),fmax_budget=int(budget),
                f_max_before=prior["f_max"], n_fit=scan["n_measured"], n_fmax_extra=0,
                fmax_pilot_n=0, fmax_limit=0, fmax_check_ratio=None, fmax_checkpoint=None,
                fmax_change_pct=None, fmax_status=("기존 선형" if not mode else "3차 보간"))
    if mode == 2:
        _frequency_probes(scan, acquire, budget)
    scan.update(prior if mode==0 else stats("cubic"))
    chk, final = scan["fmax_checkpoint"], scan["f_max"]
    if chk and final:
        scan["fmax_change_pct"] = 100*abs(final-chk)/chk
        if scan["fmax_change_pct"] > 5:
            scan["fmax_status"] += " (후반 변동 > 5%)"
    scan["timing"]["frequency"] = max(0.,perf_counter()-start-(scan["timing"]["acquisition"]-old_io))




def image_components(z):
    """복소수는 진폭과 위상으로 분리하고, 진폭 0인 위치의 위상은 숨깁니다."""
    if np.iscomplexobj(z):
        amplitude = np.abs(z)
        return {"Amplitude": amplitude, "Phase": np.where(amplitude > 0, np.angle(z), np.nan)}
    return {"Value": z}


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


def component_error(prediction, reference, name):
    delta = prediction - reference
    if name == "Phase":
        delta = (delta + np.pi) % (2 * np.pi) - np.pi
    return np.abs(delta)


def component_rmse(error):
    valid = np.isfinite(error)
    return np.sqrt(np.mean(error[valid] ** 2)) if valid.any() else np.nan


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
    for key in ("n_train_final","fmax_refit","refit_kind","refit_fit_s","refit_map_s",
                "f_max_before", "n_fit", "n_fmax_extra", "fmax_mode", "fmax_budget", "fmax_limit",
                "fmax_check_ratio", "fmax_pilot_n", "fmax_change_pct", "fmax_status", "fmax_checkpoint",
                "option", "scan_mode", "function_name", "var_threshold", "threshold_info", "threshold_policy", "policy_name", "final_threshold",
                "error_reference", "target_ratio", "dynamic_rate", "antenna", "n_reference_extra", "phase_info",
                "regression_model", "model_name", "rbf_configs", "center_check", "center_mode", "center_name", "center_info", "pilot_fraction", "rbf_pilot_tuning", "timing", "compute_s"):
        if key in result:
            summary[key] = result[key]
    if result["has_ground_truth"]:
        for key in ("f_max_truth", "truth_frequency_note", "f_max_delta", "f_max_relative_error_pct",
                    "rmse_final_grid", "rmse_k10", "ensemble_rmse", "ensemble_rmse_k10",
                    "unmeasured_rmse_k10", "reconstruction_rmse", "reconstruction_rmse_k10",
                    "n_reference_extra_k10", "n_measured_on_k10", "k10_note"):
            if key in result:
                summary[key] = result[key]
        if "unmeasured_rmse" in result:
            summary["unmeasured_rmse"] = result["unmeasured_rmse"]
            summary["stage_rmse"] = [h["rmse"] for h in result["history"]]
    return summary


def _format_fmax(measured, truth, unit, fraction, has_truth, measured_note=None, truth_note=None):
    def hz(value, note):
        if value is None:
            return "산출 불가" + (f" ({note})" if note else "")
        return f"{value:.6f} {unit}"
    parts = [f"측정값 기반 f_max = {hz(measured, measured_note)}"]
    if has_truth:
        parts.append(f"정답 기반 f_max = {hz(truth, truth_note)}")
        if measured is not None and truth is not None and truth > 0:
            parts.append(f"절대 상대오차 {100*abs(measured-truth)/truth:.2f}%")
    parts.append(f"누적 에너지 {fraction:.2%}")
    return "  |  ".join(parts)


def format_fmax_stats(stats):
    """한 조합의 주파수 추정값과 정답 기준값을 표시합니다."""
    return _format_fmax(stats["f_max"], stats.get("f_max_truth"),
                        "cycles/m" if stats.get("antenna") else "cycles/unit",
                        stats["energy_fraction"], stats.get("has_ground_truth", False),
                        stats.get("frequency_note"), stats.get("truth_frequency_note"))


def format_measurement_stats(stats):
    final_grid = stats.get("final_grid")
    grid_k10 = stats["grid_k10"]
    k_ref = stats["oversampling_factor"]
    lines = []
    antenna = stats.get("antenna")
    if antenna:
        freq = antenna["frequency_hz"] / 1e9
        if "label" in antenna:
            lines.append(f"{antenna['label']} 모의 측정  |  {freq:g} GHz")
            detail = antenna["detail"]
        elif antenna["kind"] == "array":
            rows, cols = antenna["shape"]
            theta, phi = antenna["steer_deg"]
            lines.append(f"배열 안테나 모의 측정  |  {rows}행 × {cols}열  |  {freq:g} GHz"
                         f"  |  소자 간격 {antenna['spacing_m']*1000:.3f} mm  |  조향 θ={theta:g}°, φ={phi:g}°")
            detail = f"소자당 전류 모멘트 {antenna['moment_am']:g} A·m"
        elif antenna["kind"] == "dipole":
            lines.append(f"단일 다이폴 모의 측정  |  y 방향  |  {freq:g} GHz")
            detail = f"전류 모멘트 {antenna['moment_am']:g} A·m"
        else:
            width, height = antenna["size_m"]
            lines.append(f"직사각형 개구면 안테나 모의 측정  |  폭 {width:g} m × 높이 {height:g} m  |  {freq:g} GHz")
            detail = f"개구면 진폭 {antenna['field_v_m']:g} V/m"
        lines.append(f"기준 중심 {antenna['center_m']} m  |  측정면 z={antenna['z_m']:g} m"
                     f"  |  {detail}  |  Ey (V/m)")
    if "x_range" in stats:
        x0, x1 = stats["x_range"]
        y0, y1 = stats["y_range"]
        dx, dy = stats["spacing"]
        unit = " (m)" if antenna else ""
        lines.append(f"측정 범위{unit}  x=[{x0}, {x1}], y=[{y0}, {y1}]  |  dx={dx:.8g}, dy={dy:.8g}")
    if "var_threshold" in stats:
        var_unit = " (V/m)²" if antenna else ""
        label = "초기점 자동" if stats.get("threshold_info",{}).get("mode")=="auto" else "고정"
        lines.append(f"초기 임계값  {stats['var_threshold']:.7g}{var_unit}  ({label}, VAR_THRESHOLD)")
        if "final_threshold" in stats:
            lines.append(f"임계값 정책  {stats['policy_name']}  |  7단계 적용값  {stats['final_threshold']:.7g}{var_unit}")
    lines.append(format_fmax_stats(stats))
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
    else:
        difference = stats["n_avoided"]
        label = "회피" if difference >= 0 else "기준 초과"
        lines.append(f"k={k_ref} 비교용 균일 격자  {grid_k10['nx']:,} × {grid_k10['ny']:,} = {grid_k10['total']:,}점")
        lines.append(f"실제 측정비율 {grid_k10['measurement_ratio']:.4%}"
                     f"  |  k={k_ref} 기준 측정 회피율 {grid_k10['avoidance_ratio']:.4%}"
                     f"  |  {label} {abs(difference):,}점")
    if stats.get("has_ground_truth"):
        lines.append("")
        unit = " V/m" if antenna else ""

        def fmt(value, suffix=unit):
            return f"{value:.6g}{suffix}" if value is not None else "산출 불가"

        def append_errors(label, total, scores, unseen, restored):
            lines.append(f"{label}  |  전체 예측 RMSE {fmt(total)}  |  복원 RMSE {fmt(restored)}")
            for name, score in scores.items():
                label = "Amplitude" if antenna and name == "Value" else name
                suffix = " rad" if name == "Phase" else unit
                line = f"  {label}  |  전체 예측 RMSE {fmt(score, suffix)}"
                if unseen is not None:
                    line += f"  |  미측정점 RMSE {fmt(unseen[name], suffix)}"
                lines.append(line)

        append_errors("최종 격자", stats.get("rmse_final_grid"), stats["ensemble_rmse"],
                      stats.get("unmeasured_rmse"), stats.get("reconstruction_rmse"))
        if stats.get("rmse_k10") is not None:
            append_errors(f"k={k_ref} 격자", stats["rmse_k10"], stats["ensemble_rmse_k10"],
                          stats["unmeasured_rmse_k10"], stats["reconstruction_rmse_k10"])
            lines.append(f"  k={k_ref} 격자와 일치하는 실측점 {stats['n_measured_on_k10']:,}점"
                         f"  |  검증용 추가 계산 {stats['n_reference_extra_k10']:,}점 (측정 수에서 제외)")
        elif "k10_note" in stats:
            lines.append(f"k={k_ref} 격자 RMSE 산출 불가  |  {stats['k10_note']}")
    return "\n".join(lines)

def plot_frequency_diagnostics(scan):
    """재측정 없이 원래 점, 주파수 점검점, 각 주파수보다 높은 성분의 에너지를 표시합니다."""
    from matplotlib.ticker import FuncFormatter
    fig, (a,b) = plt.subplots(1,2,figsize=(12.6,5.45),gridspec_kw={"width_ratios":[1,1.42]},
                             layout="constrained")
    g = scan["grid"]
    before = np.zeros(g.shape,bool)
    pos = scan["coords"][:scan["n_fit"]]
    before[tuple(pos.T)] = True
    extra = scan["mask"] & ~before
    teal, brown, ink = "#007B74", "#C05421", "#1F344C"
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=9,colors=ink)
        for side in ("bottom","left"):
            ax.spines[side].set_color("#A7B7C8")
        ax.grid(color="#E2E9EE",linewidth=.65)
    for m,color,label in ((before,"#526D8E","Initial training"),(extra,brown,"Frequency checks")):
        if m.any():
            xy = g.xy(np.argwhere(m))
            a.scatter(*xy.T,s=max(2,min(12,15000/len(xy))),color=color,alpha=.88,
                      linewidths=0,label=f"{label}   {len(xy):,}",rasterized=True)
    a.set(xlabel="x",ylabel="y")
    a.set_box_aspect(1)
    a.margins(.035)
    a.legend(frameon=True,edgecolor="none",loc="upper left",fontsize=9,framealpha=.95,markerscale=1.4)
    a.set_title("Measurement locations",loc="left",pad=10,color=ink,weight="bold")
    b.set_title("Energy above each spatial frequency",loc="left",pad=10,color=ink,weight="bold")
    frac = scan["energy_fraction"]
    threshold = 100*(1-frac)
    lower = min(.04,threshold/8) if threshold else .001
    cuts = []
    def line(field, name, color, style):
        try:
            freq, energy = _radial_energy(field,*g.lengths)
        except FrequencyUnavailable:
            return
        cut = freq[np.searchsorted(energy,frac*energy[-1])]
        cuts.append(cut)
        ends = np.r_[np.flatnonzero(np.diff(freq)),len(freq)-1]
        tail = np.maximum(100*(1-energy[ends]/energy[-1]),lower*.1)
        b.step(freq[ends],tail,where="post",color=color,ls=style,lw=2.1,
               label=f"{name}    {cut:.3f}")
        if threshold:
            b.scatter(cut,threshold,facecolor=color,edgecolor="white",s=50,lw=.8,zorder=4)
    if scan["has_ground_truth"] and scan["f_max_truth"] is not None:
        line(scan["ground_truth"],"Reference",ink,"--")
    for m,method,cut,name,col in ((before,"linear",scan["f_max_before"],"Original",brown),
                                (scan["mask"],"cubic",scan["f_max"],"Updated",teal)):
        if cut is None or (method=="cubic" and not scan["fmax_mode"]):
            continue
        field = _interpolate_field(m,scan["measured"][m],*g.lengths,scan["energy_fraction"],method)
        line(field,name,col,"-")
    if cuts:
        b.set_yscale("log")
        b.set_ylim(lower,115)
        b.set_xlim(0,1.55*max(cuts))
        b.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f"{x:g}%"))
        if threshold:
            b.axhline(threshold,color="#63788C",ls=":",lw=1.5,zorder=1)
        b.legend(title=f"f_max at {frac:.2%} energy",loc="upper right",frameon=False,fontsize=9)
    else:
        b.text(.5,.5,"No AC component",ha="center",transform=b.transAxes)
    b.set_xlabel("Spatial frequency  (cycles/m)" if scan.get("antenna") else "Spatial frequency  (cycles/unit)")
    b.set_ylabel("Fraction of non-DC energy")
    fig.suptitle(f"Function {scan['option']}   /   {scan['model_name']}   /   {g.ny} x {g.nx}",
                 fontsize=14,color=ink,weight="bold")
    return fig



REFIT_LABELS = {0:"미사용", 1:"전체 재학습", 2:"적응형 재학습"}


def _check_refit(choice, compare):
    if not _integer(choice) or choice not in REFIT_LABELS:
        raise ValueError("FMAX_REFIT는 0, 1, 2 중에서 지정하세요.")
    if not isinstance(compare, bool):
        raise ValueError("COMPARE_REFIT은 True 또는 False여야 합니다.")


def _refit_kind(scan, requested):
    if not requested or not scan["n_fmax_extra"]:
        return 0
    # 측정 중 사용한 점검 기준으로만 커널을 고릅니다. 정답과 함수 번호는 사용하지 않습니다.
    if (requested == 2 and scan["regression_model"] == 2 and
            (scan["fmax_check_ratio"] or 0.) > .05 and scan["history"][0]["stride"] >= 4):
        return 2
    return 1


def _fit_with_probes(scan, kind, want_members):
    """원래 학습 순서와 묶음별 점검 순서를 사용합니다. 측정기나 참조 함수 호출은 없습니다."""
    start = perf_counter()
    hist = scan["history"]
    rc = np.vstack([h["fit_coords"] for h in hist]+hist[-1]["fmax_groups"])
    if (len(rc)!=scan["n_measured"] or not scan["mask"][tuple(rc.T)].all()
            or len(np.unique(rc,axis=0))!=len(rc)):
        raise RuntimeError("재학습 좌표와 실측점 집합이 다릅니다.")
    grid, stride = scan["grid"], hist[0]["stride"]
    model = _new_ensemble(grid,scan["phase_info"],scan["regression_model"],stride,scan["rbf_configs"])
    if kind == 2:
        model.scales = tuple(b for b in (1.,.25,.0625) if stride*b >= 1.)
    model.fit(rc,scan["measured"][tuple(rc.T)],stage=7)
    fitted = perf_counter()
    maps = model.predict_full_map(grid.shape,return_members=want_members)
    if not np.isfinite(maps[0]).all() or not np.isfinite(maps[1]).all():
        raise FloatingPointError("재학습 결과가 유한하지 않습니다.")
    recon = maps[0].copy()
    recon[scan["mask"]] = scan["measured"][scan["mask"]]
    done = perf_counter()
    return dict(model=model,prediction=maps[0],variance=maps[1],reconstruction=recon,
                members=maps[3] if want_members else None,fit_s=fitted-start,
                map_s=done-fitted,refit_s=done-start)


def _apply_probe_refit(scan, requested, keep_before, want_members):
    kind = _refit_kind(scan, requested)
    scan.update(fmax_refit=int(requested),refit_kind=kind,n_train_final=scan["n_fit"],
                refit_fit_s=0.,refit_map_s=0.)
    scan["timing"]["refit"] = 0.
    if not kind:
        return
    if keep_before:
        scan["_before_refit"] = (scan["model"],scan["prediction"])
    out = _fit_with_probes(scan, kind, want_members)
    scan.update(model=out["model"],prediction=out["prediction"],variance=out["variance"],
                reconstruction=out["reconstruction"],n_train_final=scan["n_measured"],
                refit_fit_s=out["fit_s"],refit_map_s=out["map_s"])
    if want_members:
        scan["members"] = out["members"]
    scan["history"][-1].update(ensemble_mean=out["prediction"],mu_map=out["reconstruction"],
                               var_map=out["variance"])
    scan["timing"]["refit"] = out["refit_s"]


def _compare_refits(scan, basis, enabled):
    """하나의 고정된 측정 기록에서 회귀 선택만 바꿉니다. 각 행의 시간은 해당 선택의 독립 실행 비용입니다."""
    chosen = scan.get("refit_kind",0)
    component_time = scan["compute_s"]-scan["timing"]["k10"]-scan["timing"].get("refit",0.)
    options = (0,1,2) if scan["regression_model"]==2 else (0,1)
    cache, records = {}, []
    for requested in options:
        kind = _refit_kind(scan,requested)
        if kind not in cache:
            if kind == chosen:
                common = scan["common_k10"]
                secs = scan["timing"].get("refit",0.)
                scores = scan.get("ensemble_rmse",{})
                unseen = scan.get("unmeasured_rmse",{})
                fit_s, map_s = scan.get("refit_fit_s",0.),scan.get("refit_map_s",0.)
            else:
                if kind == 0:
                    net, pred = scan["_before_refit"]
                    fit_s = map_s = secs = 0.
                else:
                    fitted = _fit_with_probes(scan,kind,scan["mode"]=="complex" and scan["has_ground_truth"])
                    net, pred = fitted["model"],fitted["prediction"]
                    fit_s, map_s, secs = fitted["fit_s"],fitted["map_s"],fitted["refit_s"]
                    del fitted
                # 공통 좌표에서 이 모델로 새로 예측합니다. 다른 모델의 k=10 캐시는 재사용하지 않습니다.
                arm = dict(scan,model=net,prediction=pred,grid_k10=None,prediction_k10=None)
                common = _on_reference_grid(arm,basis,enabled)
                scores,unseen = (_component_scores(pred,scan["ground_truth"],scan["mask"])
                                 if scan["has_ground_truth"] else ({},{}))
                del arm,net,pred
            spec = scan["grid_k10"] or {}
            cache[kind] = dict(option=scan["option"],function=scan["function_name"],model=scan["model_name"],
                scan_mode=scan["scan_mode"],value_type=scan["mode"],center=scan["center_name"],
                policy=scan["policy_name"],refit_kind=kind,applied=("미사용","기존 커널·전체점","다중 폭 RBF·전체점")[kind],
                n_fit=scan["n_fit"],n_fmax_extra=scan["n_fmax_extra"],measured=scan["n_measured"],
                n_train_final=scan["n_measured"] if kind else scan["n_fit"],
                f_max=scan["f_max"],fmax_check_ratio=scan["fmax_check_ratio"],
                own_nx=spec.get("nx"),own_ny=spec.get("ny"),
                own_avoidance_pct=100*spec["avoidance_ratio"] if spec else None,
                common_basis=basis["model_name"],common_nx=common["nx"],common_ny=common["ny"],
                common_avoidance_pct=100*common["avoidance"] if common["avoidance"] is not None else None,
                final_nx=scan["grid"].nx,final_ny=scan["grid"].ny,
                final_avoidance_pct=100*scan["final_grid"]["avoidance_ratio"],
                base_compute_s=component_time,refit_fit_s=fit_s,refit_map_s=map_s,refit_s=secs,
                common_predict_s=common["seconds"],compute_s=component_time+secs+(common["seconds"] or 0.),
                acquisition_s=scan["timing"]["acquisition"])
            for prefix,values in (("common",common["scores"] or {}),("final",scores),("unmeasured",unseen)):
                for label,key in (("Amplitude","amplitude_rmse"),("Phase","phase_rmse_rad"),("Value","value_rmse")):
                    cache[kind][prefix+"_"+key]=values.get(label)
        records.append(dict(cache[kind],fmax_refit=requested,requested=REFIT_LABELS[requested]))
    return records


def predict_k10(scan):
    """최종 앙상블을 같은 물리 영역의 k=10 격자에 적용합니다. 측정과 학습은 이미 끝났습니다."""
    if scan.get("prediction_k10") is not None:
        return scan["prediction_grid_k10"], scan["prediction_k10"]
    spec = scan["grid_k10"]
    if spec is None:
        return None, None

    source = scan["grid"]
    shape = (spec["ny"], spec["nx"])
    target = ScanGrid(shape, source.x_range, source.y_range, prediction_only=True)
    if target.shape == source.shape:
        return target, scan["prediction"].copy()

    if isinstance(scan["model"], MultiRBFEnsemble):
        return target, scan["model"].predict_grid(shape)
    # 두 축의 양 끝이 같으므로, 아래 식은 (y-y0)/dy, (x-x0)/dx와 같습니다.
    # 정수로 반올림하지 않습니다. 거리 계산 시 학습에 사용한 dx, dy가 한 번 적용됩니다.
    rows = np.arange(target.ny) * (source.ny - 1) / (target.ny - 1)
    cols = np.arange(target.nx) * (source.nx - 1) / (target.nx - 1)
    mean = np.empty(shape, dtype=scan["prediction"].dtype)
    batch = 32768  # 비교 격자가 클 때도 이웃 검색용 임시 배열의 크기를 제한합니다.
    for start in range(0, mean.size, batch):
        stop = min(start + batch, mean.size)
        r, c = np.divmod(np.arange(start, stop), target.nx)
        queries = np.column_stack((rows[r], cols[c]))
        mean.flat[start:stop] = scan["model"].predict_points(queries)[0]
    return target, mean


def _fill_reference(scan, reader, independent=False):
    """별도 정답이 있으면 측정한 점까지 모두 정답 함수에서 읽습니다."""
    truth = np.empty_like(scan["measured"]) if independent else scan["measured"].copy()
    grid = scan["grid"]
    unknown = np.arange(truth.size) if independent else np.flatnonzero(~scan["mask"])
    for start in range(0, len(unknown), 32768):
        positions = unknown[start:start + 32768]
        row, col = np.divmod(positions, grid.nx)
        truth.flat[positions] = reader(grid.x[col], grid.y[row])
    if not np.isfinite(truth).all():
        raise ValueError("검증용 정답에 유한하지 않은 값이 있습니다.")
    return truth


def _rmse(prediction, truth):
    """실수와 복소수에 공통인 전체 격자 오차입니다."""
    return float(np.sqrt(np.mean(np.abs(prediction - truth) ** 2)))


def _component_scores(prediction, truth, measured_mask):
    """같은 성분 정의와 위상차 규칙을 두 격자에 적용합니다."""
    predicted = image_components(prediction)
    scores, unseen = {}, {}
    for name, reference in image_components(truth).items():
        err = component_error(predicted[name], reference, name)
        for table, values in ((scores, err), (unseen, err[~measured_mask])):
            score = component_rmse(values)
            table[name] = float(score) if np.isfinite(score) else None
    return scores, unseen


def _score_scan(scan, truth):
    """단계별 복원 오차와 최종 회귀 평균의 오차를 구분합니다."""
    scan["ground_truth"] = truth
    # 검증 전용. 기존 정답 배열을 재사용하며 측정 좌표, 모델, k=10 기준, 계산 시간은 바꾸지 않습니다.
    try:
        reference_f = estimate_ground_truth_f_max(truth, *scan["lengths"], scan["energy_fraction"])
        note = None
    except FrequencyUnavailable as exc:
        reference_f, note = None, str(exc)
    measured_f = scan["f_max"]
    delta = measured_f-reference_f if measured_f is not None and reference_f is not None else None
    scan.update(f_max_truth=reference_f, truth_frequency_note=note, f_max_delta=delta,
                f_max_relative_error_pct=100*abs(delta)/reference_f if delta is not None and reference_f else None)
    for record in scan["history"]:
        record["rmse"] = _rmse(record["mu_map"], truth)
    if scan["mode"] == "complex":
        scan["history"][-1]["component_std"] = component_spreads(scan.pop("members"))
    scores, unseen = _component_scores(scan["prediction"], truth, scan["mask"])
    scan.update(rmse_final_grid=_rmse(scan["prediction"], truth),
                reconstruction_rmse=scan["history"][-1]["rmse"],
                ensemble_rmse=scores, unmeasured_rmse=unseen)


def _common_axes(source_count, target_count):
    """두 축의 양 끝이 같으므로 간격 수의 최대공약수로 공통 좌표를 정확히 판별합니다."""
    intervals = int(np.gcd(source_count - 1, target_count - 1))
    i = np.arange(intervals + 1)
    return i * ((source_count - 1) // intervals), i * ((target_count - 1) // intervals)


def _reference_k10(scan, target, reader):
    """공통 좌표의 정답은 재사용하고 나머지는 해당 함수에 비교 격자의 실제 좌표를 전달합니다."""
    source = scan["grid"]
    if target.shape == source.shape:
        return scan["ground_truth"], scan["mask"], 0
    sy, ty = _common_axes(source.ny, target.ny)
    sx, tx = _common_axes(source.nx, target.nx)
    src_idx, tgt_idx = np.ix_(sy, sx), np.ix_(ty, tx)
    truth = np.full(target.shape, np.nan, dtype=scan["ground_truth"].dtype)
    truth[tgt_idx] = scan["ground_truth"][src_idx]
    measured = np.zeros(target.shape, dtype=bool)
    measured[tgt_idx] = scan["mask"][src_idx]

    extra = 0
    for start in range(0, truth.size, 32768):
        block = truth.ravel()[start:start + 32768]
        missing = np.flatnonzero(np.isnan(block))
        if not missing.size:
            continue
        row, col = np.divmod(start + missing, target.nx)
        values = reader(target.x[col], target.y[row])
        if not np.isfinite(values).all():
            raise ValueError("k=10 격자 정답에 유한하지 않은 값이 있습니다.")
        block[missing] = values
        extra += int(missing.size)
    return truth, measured, extra


def _evaluate_k10(scan, reader, enabled):
    """학습 완료 후 한 번만 예측합니다. 정답을 읽는 경로는 검증 모드에서만 실행합니다."""
    start = perf_counter()
    target, mean = predict_k10(scan) if enabled else (None, None)
    if "timing" in scan:
        scan["timing"]["k10"] = perf_counter()-start if target is not None else 0.
    scan.update(prediction_grid_k10=target, prediction_k10=mean)
    if not scan["has_ground_truth"]:
        return
    if target is None:
        reason = scan["frequency_note"] if enabled else "비교 격자 예측을 껐습니다."
        scan.update(ground_truth_k10=None, rmse_k10=None, ensemble_rmse_k10=None,
                    unmeasured_rmse_k10=None, reconstruction_rmse_k10=None,
                    n_reference_extra_k10=0, n_measured_on_k10=None, k10_note=reason)
        return

    truth, measured, extra = _reference_k10(scan, target, reader)
    scores, unseen = _component_scores(mean, truth, measured)
    # 공통 실측 위치의 복원값은 관측값입니다. 독립 정답과 다를 수 있습니다.
    reconstruction = mean.copy()
    sy, ty = _common_axes(scan["grid"].ny, target.ny)
    sx, tx = _common_axes(scan["grid"].nx, target.nx)
    observed = scan["measured"][np.ix_(sy, sx)]
    reconstruction[np.ix_(ty, tx)] = np.where(measured[np.ix_(ty, tx)], observed, mean[np.ix_(ty, tx)])
    scan.update(ground_truth_k10=truth, measured_mask_k10=measured,
                n_reference_extra_k10=extra, n_measured_on_k10=int(measured.sum()),
                rmse_k10=_rmse(mean, truth), ensemble_rmse_k10=scores,
                unmeasured_rmse_k10=unseen, reconstruction_rmse_k10=_rmse(reconstruction, truth),
                k10_note=None)


def _run_numbered(grid, scan_mode, option, value_type, reader, antenna,
                  base_stride, var_threshold, energy_fraction, compute_k10, phase_correction,
                  regression_model, rbf_configs, center_check, threshold_cost, roughness_guard,
                  threshold_policy,dynamic_rate,target_ratio,center_mode,pilot_fraction,rbf_pilot_tuning,
                  function_name=None, truth_reader=None, fmax_refit=0, compare_refit=False, fmax_mode=0, fmax_budget=2048,
                  scan_order=0, order_scope="all", scan_center=None, turn_spacing=None):
    known = scan_mode == 1
    function_name = function_name or FUNCTION_NAMES[option]
    independent = known and truth_reader is not None
    reference = (truth_reader if independent else reader) if known else None
    print(f"\n{CENTER_NAMES[center_mode] if center_check else '중심 점검 끔'}  |  {POLICY_NAMES[threshold_policy]}  |  {MODEL_NAMES[regression_model]}  |  {option}번 {function_name}  |  {SCAN_MODES[scan_mode]}  |  {value_type}"
          f"  |  {grid.ny:,}행 × {grid.nx:,}열")

    def acquire(stage, coords):
        if not len(coords):
            return []
        try:
            return reader(*grid.xy(coords).T)
        except Exception as exc:
            raise RuntimeError(f"{option}번 {stage}단계 측정 중단. {exc}") from exc

    def report(h):
        print(f"  {h['stage']}단계  |  보폭 {h['stride']:2d}  |  후보 {h['candidates']:6,d}"
              f"  |  분산 기준 생략 {h['skipped']:6,d}  |  추가 점검 {h['checked']:,}  |  재검사 제외 {h['rejected_after_pilot']:,}  |  신규 {h['new_measured']:5,d}"
              f"  |  누적 {h['cum_measured']:6,d}"
              f"  |  T {h['var_threshold']:.5g} → {h['next_threshold']:.5g}")

    # 두 모드의 학습·후보 선정·주파수 추정에는 같은 측정값만 들어갑니다.
    read_log = getattr(reader, "_scan_reads", None)
    offset = 0 if read_log is None else len(read_log)
    scan = run_adaptive_stages(grid, value_type, base_stride, var_threshold, acquire,
                               scan_order=scan_order, order_scope=order_scope, scan_center=scan_center, turn_spacing=turn_spacing,
                               on_stage=report, return_members=known and value_type == "complex",
                               phase_correction=phase_correction, regression_model=regression_model,
                               rbf_configs=rbf_configs, center_check=center_check,
                               threshold_cost=threshold_cost, roughness_guard=roughness_guard,
                               threshold_policy=threshold_policy, dynamic_rate=dynamic_rate, target_ratio=target_ratio,
                               center_mode=center_mode,pilot_fraction=pilot_fraction,rbf_pilot_tuning=rbf_pilot_tuning)
    _update_frequencies(scan, acquire, fmax_mode, fmax_budget, energy_fraction)
    _apply_probe_refit(scan, fmax_refit, compare_refit, known and value_type=="complex")
    # 하나의 장비를 공유한 조합에서는 캐시에서 얻은 요청을 실제 호출 내역에서 제외합니다.
    scan["sensor_coords_xy"] = (scan["coords_xy"].copy() if read_log is None
                                else np.asarray(read_log[offset:], dtype=float).reshape(-1,2))
    scan["fresh_reads"] = len(scan["sensor_coords_xy"])
    print(f"  측정 경로  |  {scan['order_name']}  |  {order_scope}  |  신규 읽기 {scan['fresh_reads']:,}점")
    cal = scan["threshold_info"]
    print(f"  분산 임계값  |  {cal['mode']}  |  {cal['threshold']:.8g}  |  {cal['note']}")
    if cal["mode"]=="auto":
        print(f"  임계값 교정  |  초기 {cal['n_initial']}점  |  가상 중간점 {cal['n_midpoints']}점  |  "
              f"분산 {cal['mapped_variance']:.6g} + 변동 보정 {cal['roughness_variance']:.6g}  |  "
              f"{scan['timing']['calibration']:.4f} s")
    info = scan["phase_info"]
    if phase_correction:
        print(f"  위상 모델  |  {PHASE_NAMES[info['selected']]}  |  초기 {info['n_initial']:,}점  |  {info['note']}")
        if info["cv_rmse"]:
            print("  초기점 CV RMSE  |  " + "  ·  ".join(
                f"{PHASE_NAMES[k]} {v:.6g}" for k, v in info["cv_rmse"].items()))
    scan.update(scan_mode=int(scan_mode), option=option, function_name=function_name,
                has_ground_truth=known, independent_reference=independent,
                source="measurement" if independent else ("simulation" if known else "read_one"),
                energy_fraction=energy_fraction,
                n_acquired=scan["n_measured"], n_reference_extra=0)
    if antenna is not None:
        scan["antenna"] = scan["history"][-1]["antenna"] = antenna
    print(f"  회귀 {scan['n_fit']:,}점 + 주파수 점검 {scan['n_fmax_extra']:,}점 | {scan['fmax_status']}")
    print(f"  재학습 요청 {REFIT_LABELS[fmax_refit]} | 적용 {scan['refit_kind']} | 최종 학습 {scan['n_train_final']:,}점")
    if known:
        scan["n_reference_extra"] = int(scan["mask"].size - (0 if independent else scan["n_measured"]))
        print(f"  검증용 추가 계산 {scan['n_reference_extra']:,}점  |  적응형 측정 수에서 제외")
        _score_scan(scan, _fill_reference(scan, reference, independent))
        print("  단계별 RMSE  " + "  ·  ".join(f"{h['stage']}단계 {h['rmse']:.5g}" for h in scan["history"]))
    print("  7단계 종료 후  |  " + format_fmax_stats(scan))
    _evaluate_k10(scan, reference, compute_k10)
    scan["compute_s"] = sum(value for key,value in scan["timing"].items() if key!="acquisition")
    print(f"  계산 {scan['compute_s']:.4f} s  |  측정 함수 {scan['timing']['acquisition']:.4f} s")
    if known:
        other = f"{scan['rmse_k10']:.6g}" if scan["rmse_k10"] is not None else "산출 불가"
        print(f"  전체 예측 RMSE  |  최종 격자 {scan['rmse_final_grid']:.6g}  |  k=10 격자 {other}")
    return scan


def run_selected(scan_mode, option, value_type, shape=DEFAULT_SHAPE, *, x_range=None, y_range=None,
                 base_stride=None, var_threshold=4.5e-4, energy_fraction=0.99, settings=None,
                 custom_function=None, compute_k10=True, phase_correction=0,
                 regression_model=1, rbf_configs=None, center_check=False, threshold_cost=2., roughness_guard=3.,
                 threshold_policy=1, dynamic_rate=.5, target_ratio=1.,
                 center_mode=1, pilot_fraction=.25, rbf_pilot_tuning=False, _sources=None,
                 scan_order=0, order_scope="all", scan_center=None, turn_spacing=None, fmax_mode=0, fmax_budget=2048,
            fmax_refit=0, _compare_refit=False):
    """1 = 정답 검증, 2 = 순수 측정. 항상 {번호: 결과}를 반환합니다.

    var_threshold="auto"는 초기 실측만으로 교정합니다. 숫자는 초기값입니다.
    threshold_policy=1은 초기 기준 고정, 2는 오차 기반 갱신입니다.
    option=0은 1~4번을 실행합니다. 5번 사용 시 custom_function(x, y)을 전달하세요.
    phase_correction은 0 없음, 1 평면파, 2 구면파, 3 2차 다항식, 4 초기점 자동 선택입니다.
    compute_k10=True이면 k=10 격자에도 예측하고, 검증 모드에서만 해당 정답과 비교합니다.
    5번 정답 검증은 두 격자의 좌표를 평가하므로 실물 장비는 순수 측정으로 연결하세요.
    """
    if not _integer(scan_mode) or scan_mode not in SCAN_MODES:
        raise ValueError("SCAN_MODE는 1(정답 검증) 또는 2(순수 측정)입니다.")
    if not isinstance(compute_k10, bool):
        raise ValueError("compute_k10에는 True 또는 False를 지정하세요.")
    phase_correction = check_phase_option(phase_correction)
    regression_model = check_regressor(regression_model)
    if regression_model == 2:
        rbf_configs = rbf_settings(rbf_configs)
    options = selected_options(option, _sources)
    if value_type not in MODES:
        raise ValueError('VALUE_TYPE은 "real" 또는 "complex"로 지정하세요.')
    check_centers(center_mode,pilot_fraction,rbf_pilot_tuning)
    threshold_policy = check_policy(threshold_policy,dynamic_rate,target_ratio)
    var_threshold = check_threshold(var_threshold,threshold_cost,roughness_guard)
    _check_refit(fmax_refit, _compare_refit)
    _check_fmax(fmax_mode, fmax_budget)
    for key, value in (("ENERGY_FRACTION", energy_fraction),):
        if (isinstance(value, bool) or not isinstance(value, (float, int, np.floating, np.integer))
                or not np.isfinite(value)):
            raise ValueError(f"{key}에 유한한 실수를 입력하세요.")
    if not 0 < energy_fraction <= 1:
        raise ValueError("ENERGY_FRACTION은 0 초과 1 이하여야 합니다.")
    grid = ScanGrid(shape, x_range, y_range)
    stride = grid.initial_stride(base_stride)
    # 전체 목록을 먼저 검사해 잘못된 뒤쪽 설정으로 인한 불필요한 측정을 피합니다.
    if _sources is None:
        _sources = {n: (*make_reader(grid, n, value_type, settings=settings,
                                     custom_function=custom_function), FUNCTION_NAMES[n], None)
                    for n in options}
    return {
        n: _run_numbered(grid, scan_mode, n, value_type, *_sources[n][:2], stride,
                         var_threshold, float(energy_fraction), compute_k10, phase_correction,
                         regression_model, rbf_configs, center_check, threshold_cost, roughness_guard,
                         threshold_policy,dynamic_rate,target_ratio,center_mode,pilot_fraction,rbf_pilot_tuning,
                         fmax_refit=fmax_refit,compare_refit=_compare_refit,
                         fmax_mode=fmax_mode, fmax_budget=fmax_budget,
                         function_name=_sources[n][2], truth_reader=_sources[n][3],
                         scan_order=scan_order, order_scope=order_scope, scan_center=scan_center, turn_spacing=turn_spacing)
        for n in options
    }


def _on_reference_grid(item, baseline, enabled):
    """학습이 끝난 두 모델을 같은 물리 좌표에서 비교합니다. 원래 모델별 추정치는 보존합니다."""
    ref = baseline["grid_k10"]
    own = item["grid_k10"]
    if ref is None:
        return dict(nx=None,ny=None,avoidance=None,scores=None,seconds=None,rmse=None)
    nx,ny = ref["nx"],ref["ny"]
    out = dict(nx=nx,ny=ny,avoidance=1-item["n_measured"]/(nx*ny),
               scores=None,rmse=None,seconds=None)
    if not enabled:
        return out
    if own and (ny,nx)==(own["ny"],own["nx"]):
        pred = item["prediction_k10"]
        out["seconds"] = item["timing"]["k10"]
    else:
        target = dict(item,grid_k10=ref,prediction_k10=None)
        start = perf_counter()
        _,pred = predict_k10(target)
        out["seconds"] = perf_counter()-start
    if item["has_ground_truth"]:
        truth = baseline["ground_truth_k10"]
        out["rmse"] = _rmse(pred,truth)
        parts = image_components(pred)
        scores = {}
        for name,values in image_components(truth).items():
            result = component_rmse(component_error(parts[name],values,name))
            scores[name] = float(result) if np.isfinite(result) else None
        out["scores"] = scores
    return out


def run_models(scan_mode, option, value_type, shape=DEFAULT_SHAPE, *, regression_model=0,
               x_range=None, y_range=None, base_stride=None, var_threshold=0.0045,
               energy_fraction=0.99, settings=None, custom_function=None, compute_k10=True,
               phase_correction=4, rbf_configs=None, center_check=False, threshold_cost=2., roughness_guard=3.,
                 threshold_policy=1, dynamic_rate=.5, target_ratio=1.,
                 center_mode=1, pilot_fraction=.25, rbf_pilot_tuning=False,
                 scan_order=0, order_scope="all", scan_center=None, turn_spacing=None, fmax_mode=0, fmax_budget=2048,
            fmax_refit=0):
    """반환값 runs[모델 번호][함수 번호]. 0은 두 모델, 1은 KNN, 2는 RBF입니다."""
    choice = check_regressor(regression_model, allow_both=True)
    models = (1,2) if choice==0 else (choice,)
    if 2 in models:
        rbf_configs = rbf_settings(rbf_configs)
    numbers = selected_options(option)
    grid = ScanGrid(shape,x_range,y_range)
    reader = custom_function
    if 5 in numbers and choice==0 and callable(custom_function):
        reader = _cached_measure(custom_function)
    runs = {}
    for model in models:
        runs[model] = run_selected(scan_mode, numbers, value_type, grid.shape,
            scan_order=scan_order, order_scope=order_scope, scan_center=scan_center, turn_spacing=turn_spacing,
            x_range=grid.x_range,y_range=grid.y_range,base_stride=base_stride,
            fmax_refit=fmax_refit,fmax_mode=fmax_mode,fmax_budget=fmax_budget,
            var_threshold=var_threshold,energy_fraction=energy_fraction,settings=settings,
            custom_function=reader,compute_k10=compute_k10,phase_correction=phase_correction,
            regression_model=model,rbf_configs=rbf_configs,center_check=center_check,
                               threshold_cost=threshold_cost, roughness_guard=roughness_guard,
                               threshold_policy=threshold_policy, dynamic_rate=dynamic_rate, target_ratio=target_ratio,
                               center_mode=center_mode,pilot_fraction=pilot_fraction,rbf_pilot_tuning=rbf_pilot_tuning)
    _assign_common({threshold_policy:runs},numbers,compute_k10)
    return runs


def _assign_common(cases, numbers, enabled):
    """먼저 선택된 유효 격자 하나를 모델과 정책 조합 전체에 적용합니다."""
    for number in numbers:
        group=[data[number] for models in cases.values() for data in models.values()]
        baseline=next((s for s in group if s["grid_k10"]),group[0])
        union=int(np.logical_or.reduce([s["mask"] for s in group]).sum())
        for item in group:
            common = _on_reference_grid(item,baseline,enabled)
            common.update(basis_center=baseline["center_name"],basis=baseline["model_name"], basis_policy=baseline["policy_name"],
                          compute_s=item["compute_s"]-item["timing"]["k10"]+(common["seconds"] or 0.))
            item.update(n_union=union,common_k10=common)


def run_experiments(scan_mode, option, value_type, shape=DEFAULT_SHAPE, *, center_mode=0, threshold_policy=2,
                 center_check=True,pilot_fraction=.25,rbf_pilot_tuning=False,
                 regression_model=0, var_threshold="auto", dynamic_rate=.5, target_ratio=1.,
                 x_range=None,y_range=None,custom_function=None,compute_k10=True,**kwargs):
    """실험[중심 방식][임계값 방식][모델][함수]. 정답은 학습 후에만 사용합니다."""
    check_centers(center_mode,pilot_fraction,rbf_pilot_tuning,both=True)
    modes=(1,2) if center_mode==0 and center_check else (center_mode or 1,)
    code=check_policy(threshold_policy,dynamic_rate,target_ratio,allow_both=True)
    policies=(1,2) if code==0 else (code,)
    model_code=check_regressor(regression_model,allow_both=True)
    models=(1,2) if model_code==0 else (model_code,)
    grid=ScanGrid(shape,x_range,y_range)
    numbers=selected_options(option, kwargs.get("_sources"))
    if 2 in models:
        rbf_settings(kwargs.get("rbf_configs"))
    # 검증용 정답은 각 경로의 학습이 끝나고 따로 생성합니다. 실측은 좌표별로 한 번만 읽습니다.
    reader=custom_function
    if "_sources" not in kwargs and scan_mode==2 and 5 in numbers and callable(custom_function) and len(models)*len(policies)*len(modes)>1:
        reader = _cached_measure(custom_function)
    cases = {(c,p):{} for c in modes for p in policies}
    for (c,p),runs in cases.items():
        for m in models:
            runs[m]=run_selected(scan_mode,numbers,value_type,grid.shape,regression_model=m,
                x_range=grid.x_range,y_range=grid.y_range,var_threshold=var_threshold,
                threshold_policy=p,dynamic_rate=dynamic_rate,target_ratio=target_ratio,
                center_check=center_check,center_mode=c,pilot_fraction=pilot_fraction,
                rbf_pilot_tuning=rbf_pilot_tuning,custom_function=reader,compute_k10=compute_k10,**kwargs)
    _assign_common(cases,numbers,compute_k10)
    return {c:{p:cases[c,p] for p in policies} for c in modes}


def run_centers(scan_mode,option,value_type,shape=DEFAULT_SHAPE,*,threshold_policy=2,**kwargs):
    """한 임계값 정책의 결과를 [중심 방식][모델][함수]로 반환합니다."""
    if threshold_policy==0:
        raise ValueError("임계값까지 비교할 때는 run_experiments를 사용하세요.")
    results=run_experiments(scan_mode,option,value_type,shape,threshold_policy=threshold_policy,**kwargs)
    return {c:group[threshold_policy] for c,group in results.items()}


def run_policies(scan_mode, option, value_type, shape=DEFAULT_SHAPE, *, threshold_policy=0,
                 regression_model=0, var_threshold="auto", dynamic_rate=.5, target_ratio=1.,
                 x_range=None,y_range=None,custom_function=None,compute_k10=True,**kwargs):
    """cases[임계값 방식][모델][함수]. 0 비교, 1 초기 고정, 2 동적 조정."""
    c=kwargs.pop("center_mode",1)
    check_centers(c,kwargs.get("pilot_fraction",.25),kwargs.get("rbf_pilot_tuning",False))
    kwargs.setdefault("center_check",False)
    return run_experiments(scan_mode,option,value_type,shape,center_mode=c,threshold_policy=threshold_policy,
        regression_model=regression_model,var_threshold=var_threshold,dynamic_rate=dynamic_rate,
        target_ratio=target_ratio,x_range=x_range,y_range=y_range,custom_function=custom_function,
        compute_k10=compute_k10,**kwargs)[c]


def policy_rows(cases):
    rows=[r for models in cases.values() for r in comparison_rows(models)]
    order=list(next(iter(next(iter(cases.values())).values())))
    return sorted(rows,key=lambda r:(order.index(r["option"]),r["model"],r["threshold_policy"]))


def stage_rows(cases):
    out=[]
    for p,models in cases.items():
        for m,group in models.items():
            for num,r in group.items():
                for h in r["history"]:
                    record=dict(option=num, function=r["function_name"], model=r["model_name"],
                                scan_order=r["scan_order"], order_scope=r["order_scope"], pilot_count=h["pilot_count"],
                                pilot_spacing=h["pilot_spacing"], batch_spacing=h["batch_spacing"],
                                center=r["center_name"],rbf_bank=r["center_info"]["bank"],policy=r["policy_name"],stage=h["stage"],new=h["new_measured"],
                                n_fmax_extra=h.get("n_fmax_extra",0),cumulative=h["cum_measured"], threshold_used=h["var_threshold"] if h["stage"]>1 else None,
                                next_threshold=h["next_threshold"] if h["stage"]<7 else None,
                                feedback_n=h["feedback_n"],feedback_source=h["feedback_source"],
                                error_ratio=h["error_ratio"])
                    for name in ("value","amplitude","phase"):
                        record["prior_"+name+"_rmse"]=h["prior_rmse"].get(name)
                        record["feedback_"+name+"_rmse"]=h["feedback_rmse"].get(name)
                        record["target_"+name]=r["error_reference"].get(name)
                    out.append(record)
    return out


def comparison_rows(runs):
    """공통 k=10, 개별 k=10, 최종 격자 오차와 단계별 소요 시간을 한 행에 모읍니다."""
    rows=[]
    for number in next(iter(runs.values())):
        for model, group in runs.items():
            s = group[number]
            t, own, com = s["timing"], s["grid_k10"] or {}, s["common_k10"]
            cal = s["threshold_info"]
            def pct(key):
                return 100*cal[key] if cal[key] is not None else None
            row = dict(option=number, function=s["function_name"], model=s["model_name"],
                       scan_order=s["scan_order"],order_scope=s["order_scope"],fresh_reads=s["fresh_reads"],
                       scan_center_x=s["scan_center"][0],scan_center_y=s["scan_center"][1],
                       turn_spacing=s["turn_spacing"],
                       center_mode=s["center_mode"],center=s["center_name"],pilot_fraction=s["pilot_fraction"],
                       pilot=s["center_info"]["pilot"],centers_total=s["center_info"]["total"],
                       centers_stage2=s["center_info"]["selected"],centers_final=s["center_info"]["final"],
                       pilot_ratio=s["center_info"]["ratio"],rbf_pilot_tuning=s["rbf_pilot_tuning"],
                       rbf_bank=s["center_info"]["bank"],common_basis_center=com["basis_center"],
                       scan_mode=s["scan_mode"], value_type=s["mode"], phase=PHASE_NAMES[s["phase_info"]["selected"]],
                       threshold_policy=s["threshold_policy"], policy=s["policy_name"],
                       final_threshold=s["final_threshold"],feedback_s=t["feedback"],
                       dynamic_rate=s["dynamic_rate"],target_ratio=s["target_ratio"],
                       common_basis_policy=com["basis_policy"],
                       threshold_mode=cal["mode"], var_threshold=s["var_threshold"],
                       threshold_cost=cal["cost"], roughness_guard=cal["guard"],
                       calibration_s=t["calibration"], cv_folds=cal["n_folds"], cv_nmid=cal["n_midpoints"],
                       cv_selected_pct=pct("cv_fraction"), cv_captured_pct=pct("captured_loss"),
                       cv_gain=cal["cv_gain"], cv_cutoff=cal["cv_cutoff"],
                       mapped_variance=cal["mapped_variance"], roughness_variance=cal["roughness_variance"],
                       threshold_fallback=cal["fallback"], threshold_note=cal["note"],
                       cv_amplitude_rmse=cal["cv_rmse"].get("amplitude"),
                       cv_phase_rmse_rad=cal["cv_rmse"].get("phase"), cv_value_rmse=cal["cv_rmse"].get("value"),
                       initial=s["phase_info"]["n_initial"], measured=s["n_measured"], union_measured=s["n_union"],
                       common_basis=com["basis"], common_nx=com["nx"], common_ny=com["ny"],
                       common_avoidance_pct=100*com["avoidance"] if com["avoidance"] is not None else None,
                       compute_s=com["compute_s"], phase_selection_s=t["phase"], fit_s=t["fit"],
                       grid_predict_s=t["predict"], candidate_s=t["selection"]+t["feedback"],
                       selection_only_s=t["selection"], frequency_s=t["frequency"],
                       common_predict_s=com["seconds"], acquisition_s=t["acquisition"],
                       own_compute_s=s["compute_s"], own_predict_s=t["k10"], own_fmax=s["f_max"],
                       fmax_refit=s["fmax_refit"],refit_kind=s["refit_kind"],n_train_final=s["n_train_final"],
                       refit_s=t["refit"],refit_fit_s=s["refit_fit_s"],refit_map_s=s["refit_map_s"],
                       fmax_mode=s["fmax_mode"],fmax_before=s["f_max_before"],n_fit=s["n_fit"],
                       n_fmax_extra=s["n_fmax_extra"],fmax_status=s["fmax_status"],fmax_limit=s["fmax_limit"],
                       fmax_check_ratio=s["fmax_check_ratio"],fmax_change_pct=s["fmax_change_pct"],
                       truth_fmax=s.get("f_max_truth"), fmax_delta=s.get("f_max_delta"),
                       fmax_relative_error_pct=s.get("f_max_relative_error_pct"),
                       fmax_unit="cycles/m" if s.get("antenna") else "cycles/unit",
                       energy_fraction=s["energy_fraction"], frequency_note=s["frequency_note"],
                       truth_frequency_note=s.get("truth_frequency_note"),
                       own_nx=own.get("nx"), own_ny=own.get("ny"),
                       own_avoidance_pct=100*s["avoidance_ratio"] if own else None,
                       final_nx=s["grid"].nx, final_ny=s["grid"].ny,
                       final_avoidance_pct=100*s["final_grid"]["avoidance_ratio"])
            for label, scores, rmse in [("common",com["scores"],com["rmse"]),
                                        ("own",s.get("ensemble_rmse_k10"),s.get("rmse_k10")),
                                        ("final",s.get("ensemble_rmse"),s.get("rmse_final_grid"))]:
                scores = scores or {}
                row[label+"_rmse"] = rmse
                row[label+"_amplitude_rmse"] = scores.get("Amplitude")
                row[label+"_phase_rmse_rad"] = scores.get("Phase")
                row[label+"_value_rmse"] = scores.get("Value")
            rows.append(row)
    return rows


def save_comparison(rows, path):
    import csv
    with open(path,"w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


from pathlib import Path
from contextlib import nullcontext, redirect_stdout
from io import StringIO


def iter_scans(runs_by_mode):
    """모드, 중심 방식, 임계값 정책, 모델, 함수 번호, 결과를 순서대로 반환합니다."""
    for mode, centers in runs_by_mode.items():
        for c, policies in centers.items():
            for p, models in policies.items():
                for m, functions in models.items():
                    for n, item in functions.items():
                        yield mode, c, p, m, n, item


def _save_arrays(item, path):
    """측정 데이터와 격자 좌표를 저장합니다. 정답이 없는 경우 정답 항목은 저장하지 않습니다."""
    arrays = {name:item[name] for name in ("mask","measured","coords","coords_xy","stages",
                                          "prediction","reconstruction","variance")}
    arrays["refit_s"]=item["timing"]["refit"]
    for k in ("fmax_refit","refit_kind","n_train_final","n_fit","n_fmax_extra","fmax_mode","fmax_budget","fmax_limit","fmax_status","fmax_pilot_n",
              "fmax_check_ratio","fmax_change_pct","f_max_before","fmax_checkpoint"):
        arrays[k]=item[k] if item[k] is not None else np.nan
    arrays["fmax_coords"]=item["coords"][item["n_fit"]:]
    arrays["energy_fraction"]=item["energy_fraction"]
    arrays["f_max"]=np.nan if item["f_max"] is None else item["f_max"]
    if item["has_ground_truth"]:
        for key in ("f_max_truth","f_max_delta","f_max_relative_error_pct"):
            arrays[key]=np.nan if item[key] is None else item[key]
    arrays.update(x=item["grid"].x,y=item["grid"].y,
                  scan_order=item["scan_order"],order_scope=item["order_scope"],scan_center=item["scan_center"],
                  turn_spacing=item["turn_spacing"] if item["turn_spacing"] is not None else np.nan,
                  sensor_coords_xy=item["sensor_coords_xy"],pilot_counts=[h["pilot_count"] for h in item["history"]],
                  new_points=[h["new_measured"] for h in item["history"]],
                  total_points=[h["cum_measured"] for h in item["history"]])
    if item.get("prediction_k10") is not None:
        target=item["prediction_grid_k10"]
        arrays.update(x_k10=target.x,y_k10=target.y,prediction_k10=item["prediction_k10"])
    if item["has_ground_truth"]:
        arrays["ground_truth"]=item["ground_truth"]
        if item.get("ground_truth_k10") is not None:
            arrays["ground_truth_k10"]=item["ground_truth_k10"]
    np.savez_compressed(path,**arrays)


def run_all(scan_mode=0, option="all", value_type="complex", shape=(513,513), *,
            regression_model=0, center_mode=2, threshold_policy=2, center_check=True,
            pilot_fraction=.25, rbf_pilot_tuning=True, phase_correction=4,
            base_stride=None, var_threshold="auto", dynamic_rate=.5, target_ratio=1.,
            threshold_cost=2., roughness_guard=3., rbf_configs=None,
            x_range=None, y_range=None, settings=None, energy_fraction=.99,
            custom_function=None, device_function=None, compute_k10=True,
            function_modes=None, functions=None,
            scan_order=0, order_scope="all", scan_center=None, turn_spacing=None,
            verbose=True, csv_path=None, stage_csv_path=None, data_dir=None, fmax_mode=0, fmax_budget=2048,
            fmax_refit=0, compare_refit=False, refit_csv_path=None):
    """모드 0은 가능한 양쪽 실행, 1은 정답 검증, 2는 순수 측정입니다.

    function_modes={1:1, 2:2, 3:0}으로 개별 모드를 우선 지정합니다.
    functions={101: formula, 102: {"measure": sensor}, 103: {"measure": obs, "truth": ref}}
    반환값의 experiments[모드][중심][정책][모델][함수]에 각 결과가 있습니다.
    """
    shape = resolve_grid_shape(shape)
    plans = _plan_sources(scan_mode, option, function_modes, functions,
                          ScanGrid(shape, x_range, y_range), value_type,
                          settings, custom_function, device_function)
    _check_refit(fmax_refit,compare_refit)
    paths=[Path(p).resolve() for p in (csv_path,stage_csv_path,refit_csv_path) if p]
    if len(paths)!=len(set(paths)):
        raise ValueError("비교표, 단계 기록, 재학습 표는 서로 다른 파일로 저장하세요.")
    if refit_csv_path and not compare_refit:
        raise ValueError("재학습 표를 저장할 때는 COMPARE_REFIT=True로 지정하세요.")
    refit_rows=[]
    # 순수 측정은 정답 함수 없이 먼저 수행합니다. 검증에도 독립된 모델을 학습합니다.
    all_runs = {}
    comparison, stage_log = [], []
    for mode, sources in plans.items():
        options = tuple(sources)
        if verbose:
            print(f"\n▶ {SCAN_MODES[mode]} · 각 조합 7단계 · 함수 {list(options)}",flush=True)
        with (nullcontext() if verbose else redirect_stdout(StringIO())):
            group=run_experiments(mode,options,value_type,shape,
                scan_order=scan_order, order_scope=order_scope, scan_center=scan_center, turn_spacing=turn_spacing,
                regression_model=regression_model,center_mode=center_mode,threshold_policy=threshold_policy,
                center_check=center_check,pilot_fraction=pilot_fraction,rbf_pilot_tuning=rbf_pilot_tuning,
                phase_correction=phase_correction,base_stride=base_stride,var_threshold=var_threshold,
                dynamic_rate=dynamic_rate,target_ratio=target_ratio,threshold_cost=threshold_cost,
                roughness_guard=roughness_guard,rbf_configs=rbf_configs,x_range=x_range,y_range=y_range,
                settings=settings,energy_fraction=energy_fraction,_sources=sources,
                fmax_mode=fmax_mode,fmax_budget=fmax_budget,
                fmax_refit=fmax_refit,_compare_refit=compare_refit,
                compute_k10=compute_k10)
        all_runs[mode]=group
        if compare_refit:
            for number in options:
                same=[models[m][number] for policies in group.values() for models in policies.values()
                      for m in models]
                basis=next((s for s in same if s["grid_k10"]),same[0])
                for s in same:
                    refit_rows.extend(_compare_refits(s,basis,compute_k10))
                    s.pop("_before_refit",None)
        for c,policies in group.items():
            for p,models in policies.items():
                for row in comparison_rows(models):
                    comparison.append(dict(row,scan_name=SCAN_MODES[mode],stages_completed=7))
                for row in stage_rows({p:models}):
                    stage_log.append(dict(row,scan_mode=mode,scan_name=SCAN_MODES[mode],center_mode=c,
                                          threshold_policy=p,rbf_pilot_tuning=bool(rbf_pilot_tuning)))
    checks=[]
    for mode,c,p,m,n,item in iter_scans(all_runs):
        h=item["history"]
        if ([r["stage"] for r in h]!=list(range(1,8)) or
            sum(r["new_measured"] for r in h)!=item["n_measured"] or
            item["n_measured"]!=int(item["mask"].sum())):
            raise RuntimeError("단계별 신규 측정 수와 최종 실측점 집계가 일치하지 않습니다.")
        if mode==2 and any(k in item for k in ("ground_truth","ground_truth_k10","rmse_k10","rmse_final_grid")):
            raise RuntimeError("순수 측정 결과에 정답 관련 데이터가 포함됐습니다.")
        if mode==2 and n in plans.get(1, {}):
            other=all_runs[1][c][p][m][n]
            checks.append(dict(option=n,model=item["model_name"],center=item["center_name"],
                policy=item["policy_name"],same_coordinates=bool(np.array_equal(item["coords"],other["coords"])),
                same_stages=bool(np.array_equal(item["stages"],other["stages"])),
                same_prediction=bool(np.allclose(item["prediction"],other["prediction"],rtol=1e-9,atol=1e-12))))
    comparison.sort(key=lambda r:(r["scan_mode"],r["option"],r["model"],r["threshold_policy"],r["center_mode"]))
    stage_log.sort(key=lambda r:(r["scan_mode"],r["option"],r["model"],r["threshold_policy"],r["center_mode"],r["stage"]))
    refit_rows.sort(key=lambda r:(r["scan_mode"],r["option"],r["model"],r["center"],r["policy"],r["fmax_refit"]))
    for path,rows in ((csv_path,comparison),(stage_csv_path,stage_log),(refit_csv_path,refit_rows)):
        if path:
            Path(path).parent.mkdir(parents=True,exist_ok=True)
            save_comparison(rows,path)
    if data_dir:
        dest=Path(data_dir)
        dest.mkdir(parents=True,exist_ok=True)
        for mode,c,p,m,n,item in iter_scans(all_runs):
            name=f"mode{mode}_function{n}_model{m}_center{c}_policy{p}.npz"
            _save_arrays(item,dest/name)
    return dict(experiments=all_runs,comparison=comparison,refit_comparison=refit_rows,stage_log=stage_log,mode_checks=checks,
                plan={mode:list(sources) for mode,sources in plans.items()})


def run_configured(**overrides):
    """상단 설정을 사용하며 인자로 지정한 값만 이번 실행에 적용합니다."""
    configuration=dict(scan_mode=SCAN_MODE,option=OPTION,function_modes=FUNCTION_MODES,functions=FUNCTIONS,
        value_type=VALUE_TYPE,shape=GRID_SHAPE,
        scan_order=SCAN_ORDER, order_scope=ORDER_SCOPE, scan_center=SCAN_CENTER, turn_spacing=TURN_SPACING,
        regression_model=REGRESSION_MODEL,center_mode=CENTER_MODE,threshold_policy=THRESHOLD_POLICY,
        x_range=X_RANGE,y_range=Y_RANGE,base_stride=INITIAL_STRIDE,var_threshold=VAR_THRESHOLD,
        phase_correction=PHASE_CORRECTION,rbf_configs=RBF_MEMBERS,dynamic_rate=DYNAMIC_RATE,
        target_ratio=TARGET_RATIO,threshold_cost=THRESHOLD_COST,roughness_guard=ROUGHNESS_GUARD,
        center_check=CENTER_CHECK,pilot_fraction=PILOT_FRACTION,rbf_pilot_tuning=RBF_PILOT_TUNING,
        fmax_refit=FMAX_REFIT,compare_refit=COMPARE_REFIT,refit_csv_path=REFIT_CSV_PATH,
        energy_fraction=ENERGY_FRACTION,fmax_mode=FMAX_MODE,fmax_budget=FMAX_BUDGET,
        settings=antenna_settings(),custom_function=CUSTOM_FUNCTION,device_function=DEVICE_FUNCTION,
        compute_k10=PREDICT_K10,verbose=VERBOSE,csv_path=CSV_PATH,stage_csv_path=STAGE_CSV_PATH,
        data_dir=DATA_DIR)
    configuration.update(overrides)
    if configuration['custom_function'] is example_function and configuration['value_type'] != VALUE_TYPE:
        requested = configuration['value_type']
        configuration['custom_function'] = lambda x,y: example_function(x,y,requested)
    return run_all(**configuration)


def label_phase_scale(colorbar):
    colorbar.set_ticks(
        [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], labels=[r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
    )


def draw_component(ax, data, name, *, normalized=False, grid=None, limits=None):
    """위상은 순환 색상, 다른 성분은 실제 값 범위 또는 명시한 공통 범위로 그립니다."""
    if name == "Phase":
        style = dict(cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi)
    else:
        style = dict(cmap="viridis")
        if limits is not None:
            style.update(vmin=limits[0], vmax=limits[1])
        elif normalized:
            style.update(vmin=0.0, vmax=1.0)
    grid = grid or ScanGrid(data.shape)
    return grid.imshow(ax, data, **style)


def _shared_limits(name, *arrays):
    """정답과 예측 또는 단계별 결과를 한 색상 척도로 비교합니다."""
    if name == "Phase":
        return -np.pi, np.pi
    return min(a.min() for a in arrays), max(a.max() for a in arrays)


def _measurement_detail(count, grid, *, complete=True):
    total = grid.nx * grid.ny
    detail = f"{count:,} / {total:,} input grid points"
    if complete:
        ratio = count / total
        detail += f"\n{ratio:.4%} measured  ·  {1 - ratio:.4%} avoided"
    return detail


def _stage_color(stage):
    colors = ["#8294a6", "#155b8b", "#609cc6", "#098879", "#8557ad", "#bd8218", "#525d95", "#d54818"]
    return colors[int(stage) % len(colors)]


def plot_measured_points(measured_mask, stage_history):
    grid = stage_history[0]["grid"]
    count = np.count_nonzero(measured_mask)
    fig, ax = plt.subplots(figsize=(9.6, 7.5), constrained_layout=True)
    for h in stage_history:
        pts = grid.xy(h["new_coords"])
        ax.scatter(*pts.T, s=2.5, linewidths=0, color=_stage_color(h["stage"]),
                   label=f"Stage {h['stage']}  ({len(pts):,})")
    grid.set_axes(ax, ticks=5 if grid.aspect_ratio < 1 else 7)
    unit = " (m)" if stage_history[-1].get("antenna") else ""
    ax.set(xlabel="x" + unit, ylabel="y" + unit)
    ax.set_title(f"Measured points\n{_measurement_detail(count, grid)}", fontsize=12, pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), markerscale=5, labelspacing=0.8, frameon=False)
    return fig


def draw_measured_points(ax, coords, stages, grid, *, complete=True):
    """최종 격자 위에 측정점을 표시하고 측정 완료 시 그 격자 기준의 두 비율을 표시합니다."""
    grid = grid if isinstance(grid, ScanGrid) else ScanGrid(grid)
    xy = grid.xy(coords)
    detail = _measurement_detail(len(coords), grid, complete=complete)
    ax.set_title(f"Measured points\n{detail}", fontsize=11, pad=10)
    grid.set_axes(ax)
    ax.grid(False)
    size = np.clip(19000 / max(1, len(coords)), 0.35, 24)
    if stages is None:
        ax.scatter(*xy.T, s=size, linewidths=0, color="#176994")
        return
    for stage in np.unique(stages):
        pts = xy[stages == stage]
        label = f"S{stage}" if stage else "Prior"
        ax.scatter(*pts.T, s=size, linewidths=0, color=_stage_color(stage), label=f"{label} ({len(pts):,})")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0), borderaxespad=3.6,
              frameon=False, fontsize=9, markerscale=6 / np.sqrt(size), columnspacing=0.8, handletextpad=0.1)


def antenna_caption(antenna):
    common = f"{antenna['frequency_hz']/1e9:g} GHz  ·  z = {antenna['z_m']:g} m"
    if "caption" in antenna:
        return f"{antenna['caption']}  ·  {common}"
    if antenna["kind"] == "array":
        rows, cols = antenna["shape"]
        theta, phi = antenna["steer_deg"]
        return f"{rows} × {cols} dipole array  ·  {common}  ·  θ = {theta:g}°, φ = {phi:g}°"
    if antenna["kind"] == "dipole":
        return f"Single Hertzian dipole  ·  {common}"
    width, height = antenna["size_m"]
    return f"Rectangular aperture  ·  {width:g} × {height:g} m  ·  {common}"


def field_label(name):
    return r"$\arg(E_y)$ (rad)" if name == "Phase" else r"$|E_y|$ (V/m)"


def _component_label(name, antenna):
    if antenna:
        return field_label(name)
    return {"Value": "Value", "Amplitude": "Amplitude", "Phase": "Phase (rad)"}[name]


def show_measurement_results(result):
    """전체 예측 이미지와 측정점 분포를 같은 좌표계에 표시합니다."""
    grid = result["grid"]
    components = image_components(result["prediction"])
    cols = len(components) + 1
    fig, axes = plt.subplots(
        1, cols, figsize=(12, 7.3) if cols == 2 else (16, 6.6),
        sharex=True, sharey=True, constrained_layout=True,
    )
    antenna = result.get("antenna")
    if antenna:
        fig.set_figheight(fig.get_figheight() + 0.9)
        fig.suptitle(antenna_caption(antenna), fontsize=13, weight="bold", color="#17334b")
    # 가로로 긴 격자에서도 x축 이름 아래에 색상 막대가 들어갈 공간을 확보합니다.
    bar_scale = max(1.0, grid.display_ratio)
    for ax, (name, data) in zip(axes[:-1], components.items()):
        im = draw_component(ax, data, name, grid=grid)
        scale_ax = ax.inset_axes([0, -0.20 * bar_scale, 1, 0.03 * bar_scale])
        bar = fig.colorbar(im, cax=scale_ax, orientation="horizontal", label=_component_label(name, antenna))
        if name == "Phase":
            label_phase_scale(bar)
        kind = "amplitude" if antenna and name == "Value" else name.lower()
        ax.set_title(f"Predicted {kind}\n{grid.nx:,} × {grid.ny:,} points", fontsize=12, pad=10)
    draw_measured_points(axes[-1], result["coords"], result["stages"], grid)
    axes[0].set_ylabel("y (m)" if antenna else "y")
    for ax in axes:
        ax.set_xlabel("x (m)" if antenna else "x")
        ax.spines[:].set_linewidth(0.6)
    return fig


def _rmse_caption(error, name, antenna):
    score = component_rmse(error)
    unit = " rad" if name == "Phase" else (" V/m" if antenna else "")
    return f"RMSE {score:.4g}{unit}" if np.isfinite(score) else "RMSE unavailable"


def plot_ground_truth_and_ensemble_mean(ground_truth, stage_history):
    """전체 픽셀의 앙상블 평균과 정답을 성분별로 같은 색상 척도로 비교합니다."""
    final = stage_history[-1]
    grid, antenna = final["grid"], final.get("antenna")
    truth = image_components(ground_truth)
    predicted = image_components(final["ensemble_mean"])
    fig, axes = plt.subplots(
        len(truth), 2, squeeze=False,
        figsize=(12, (1.55 + 4.8 / max(1.0, grid.display_ratio)) * len(truth)),
        sharex=True, sharey=True, constrained_layout=True,
    )
    if antenna:
        fig.suptitle(antenna_caption(antenna), fontsize=13, weight="bold", color="#17334b")
    for row, (name, reference) in enumerate(truth.items()):
        limits = _shared_limits(name, reference, predicted[name])
        error = component_error(predicted[name], reference, name)
        kind = "Amplitude" if antenna and name == "Value" else name
        panels = [
            (reference, "Ground truth", f"{grid.nx:,} × {grid.ny:,} points"),
            (predicted[name], final.get("model_name","Multi-KNN")+" mean", _rmse_caption(error, name, antenna)),
        ]
        for ax, (data, title, detail) in zip(axes[row], panels):
            im = draw_component(ax, data, name, limits=limits, grid=grid)
            ax.set_title(f"{kind} · {title}\n{detail}", fontsize=12, pad=10)
            ax.spines[:].set_linewidth(0.6)
        axes[row, 0].set_ylabel("y (m)" if antenna else "y")
        bar = fig.colorbar(im, ax=axes[row], pad=0.025, shrink=0.9, label=_component_label(name, antenna))
        if name == "Phase":
            label_phase_scale(bar)
    for ax in axes[-1]:
        ax.set_xlabel("x (m)" if antenna else "x")
    return fig


def plot_k10_prediction(scan, target, mean):
    """k=10 격자의 예측값만 표시합니다. 측정점은 입력 격자 그림에서 확인합니다."""
    components = image_components(mean)
    count = len(components)
    ratio = target.display_ratio
    panel_width = np.clip(5.4 * np.sqrt(ratio), 4.0, 7.0)
    fig, axes = plt.subplots(
        1, count, squeeze=False, sharey=True, constrained_layout=True,
        figsize=((panel_width + 1.35) * count, panel_width / ratio + 1.75),
    )
    factor = scan["grid_k10"]["k"]
    source = "With ground truth" if scan["has_ground_truth"] else "Without ground truth"
    mode = scan["mode"].capitalize()
    fig.suptitle(f"k={factor:g}  ·  {scan.get('model_name', 'Multi-KNN')} prediction", weight="bold", fontsize=16, color="#17334b")
    antenna = scan.get("antenna")
    caption = f"{mode}  ·  {source}  ·  {scan['n_measured']:,} measurements reused"
    if antenna:
        caption = antenna_caption(antenna) + "\n" + caption
    fig.supxlabel(caption, fontsize=10, color="#435a6d")

    for ax, (name, data) in zip(axes[0], components.items()):
        im = draw_component(ax, data, name, grid=target)
        label = _component_label(name, antenna)
        title = f"{label} · {target.nx:,} × {target.ny:,} points"
        if scan.get("ensemble_rmse_k10") is not None:
            score = scan["ensemble_rmse_k10"][name]
            unit = " rad" if name == "Phase" else (" V/m" if antenna else "")
            title += f"\nRMSE {score:.6g}{unit}" if score is not None else "\nRMSE unavailable"
        ax.set_title(title, fontsize=12, pad=10)
        ax.set_xlabel("x (m)" if antenna else "x")
        ax.spines[:].set_linewidth(0.6)
        bar = fig.colorbar(im, cax=ax.inset_axes([1.035, 0, 0.04, 1]))
        bar.outline.set_linewidth(0.6)
        if name == "Phase":
            label_phase_scale(bar)
    axes[0, 0].set_ylabel("y (m)" if antenna else "y")
    return fig


def plot_k10_comparison(scan, component):
    """위는 최종 격자, 아래는 k=10 격자입니다. 각 행에 정답, 회귀 평균, 절대 오차를 그립니다."""
    if not scan.get("has_ground_truth") or scan.get("ground_truth_k10") is None:
        raise ValueError("두 격자를 비교하려면 정답 검증 모드에서 k=10 예측을 실행하세요.")
    grids = (scan["grid"], scan["prediction_grid_k10"])
    pairs = ((scan["ground_truth"], scan["prediction"]),
             (scan["ground_truth_k10"], scan["prediction_k10"]))
    names = ("Amplitude", "Phase") if np.iscomplexobj(pairs[0][0]) else ("Value",)
    if component not in names:
        raise ValueError("표시할 성분을 선택하세요. " + ", ".join(names))

    rows = []
    for grid, (truth, mean) in zip(grids, pairs):
        if grid is None or mean is None or truth.shape != grid.shape or mean.shape != grid.shape:
            raise ValueError("각 격자의 정답과 예측 배열 크기를 확인하세요.")
        ref = image_components(truth)[component]
        pred = image_components(mean)[component]
        # 복원 맵에 덮어쓴 실측값은 사용하지 않습니다. 위상은 최소 각도 차이로 비교합니다.
        rows.append((ref, pred, component_error(pred, ref, component)))

    phase = component == "Phase"
    antenna = scan.get("antenna")
    kind = "Amplitude" if antenna and component == "Value" else component
    unit = " rad" if phase else (" V/m" if antenna else "")
    axis_unit = " (m)" if antenna else ""
    # 격자별 배열을 그대로 두고, 수치에 대응하는 색과 물리 좌표의 표시 범위만 통일합니다.
    limits = _shared_limits(component, rows[0][0], rows[0][1], rows[1][0], rows[1][1])
    upper = np.pi if phase else max(float(row[2].max()) for row in rows)
    if phase and scan.get("phase_info", {}).get("selected"):
        # 보정 후 오차가 작을 때 암부에 묻히지 않도록 두 행을 같은 범위로 확대합니다.
        peak = max(float(np.max(row[2], where=np.isfinite(row[2]), initial=0.)) for row in rows)
        if 0 < peak < np.pi / 4:
            upper = max(peak, 1e-10)
    notes = [antenna_caption(antenna)] if antenna else []
    if phase and any(not np.isfinite(row[2]).all() for row in rows):
        notes.append("Gray indicates undefined phase at zero amplitude")

    # 두 행의 좌표축과 색상 막대가 정렬되도록 인치 단위로 간격을 정합니다.
    source = grids[0]
    ratio = np.clip(source.lengths[0] / source.lengths[1], 0.5, 3.0)
    panel_w, gap, left = 4.18, 0.44, 2.45
    panel_h, row_gap = panel_w / ratio, 0.47
    width = left + 3 * panel_w + 2 * gap + 0.28
    footer = 0.32 if notes else 0.
    bottom = 1.32 + footer
    height = bottom + 2 * panel_h + row_gap + 1.04
    fig, axes = plt.subplots(2, 3, figsize=(width, height), layout="none")
    fig.subplots_adjust(left=left / width, right=1 - 0.28 / width, bottom=bottom / height,
                        top=1 - 1.04 / height, wspace=gap / panel_w, hspace=row_gap / panel_h)
    navy = "#17334b"
    fig.suptitle(f"{kind}  ·  Final grid and k=10 grid", fontsize=16, weight="bold",
                 color=navy, y=1 - 0.13 / height, va="top")
    for col, title in enumerate(("Ground truth", scan.get("model_name","Multi-KNN")+" prediction", "Absolute error")):
        axes[0, col].set_title(title, color=navy, weight="semibold", fontsize=13, pad=10)

    for i, (grid, row) in enumerate(zip(grids, rows)):
        for j, (ax, data) in enumerate(zip(axes[i], row)):
            ax.set_facecolor("#d5dbe1")
            if j < 2:
                draw_component(ax, data, component, limits=limits, grid=grid)
            else:
                grid.imshow(ax, data, cmap="inferno", vmin=0, vmax=upper if upper > 0 else 1.)
            # 픽셀 중심과 격자 고유의 간격은 유지합니다. 양 끝의 동일한 좌표를 맞춥니다.
            ax.set(xlim=source.x_range, ylim=source.y_range[::-1], aspect="auto")
            ax.spines[:].set_linewidth(0.6)
            ax.tick_params(labelsize=9, labelleft=(j == 0))
            if i == 1:
                ax.set_xlabel("x" + axis_unit)
        axes[i, 0].set_ylabel("y" + axis_unit)
        center = bottom + panel_h / 2 + (1 - i) * (panel_h + row_gap)
        score = component_rmse(row[2])
        detail = f"{score:.6g}{unit}" if np.isfinite(score) else "Unavailable"
        label = "Final grid" if i == 0 else "k=10 grid"
        for offset, text, size, color, weight in (
            (0.43, label, 13, navy, "bold"),
            (0.15, f"{grid.nx:,} × {grid.ny:,}", 11, "#435a6d", "normal"),
            (-0.23, "RMSE", 10, "#536778", "semibold"),
            (-0.47, detail, 10.5, "#0d706b", "semibold"),
        ):
            fig.text(0.89 / width, (center + offset) / height, text, ha="center", va="center",
                     weight=weight, fontsize=size, color=color)

    for col, label in enumerate((_component_label(component, antenna),
                                 _component_label(component, antenna), "Absolute error" + unit)):
        x0 = left + col * (panel_w + gap)
        cax = fig.add_axes([x0 / width, (0.53 + footer) / height, panel_w / width, 0.14 / height])
        bar = fig.colorbar(axes[1, col].images[0], cax=cax, orientation="horizontal")
        bar.ax.tick_params(labelsize=9)
        bar.outline.set_linewidth(0.5)
        bar.set_label(label, fontsize=10.5)
        if phase and col < 2:
            label_phase_scale(bar)
        elif phase and upper == np.pi:
            bar.set_ticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi],
                          labels=["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
        elif col == 2 and upper == 0:
            bar.set_ticks([0])
    if notes:
        fig.text(0.5, 0.055 / height, "  ·  ".join(notes), fontsize=10,
                 color="#435a6d", va="bottom", ha="center")
    return fig


def plot_k10_figures(scan):
    """검증에서는 두 격자를 같은 그림에 표시하고, 순수 측정에서는 k=10 예측만 표시합니다."""
    mean = scan.get("prediction_k10")
    if mean is None:
        return
    if not scan["has_ground_truth"]:
        yield "Prediction", plot_k10_prediction(scan, scan["prediction_grid_k10"], mean)
        return
    for name in (("Amplitude", "Phase") if np.iscomplexobj(mean) else ("Value",)):
        yield name, plot_k10_comparison(scan, name)


def plot_scan_results(ground_truth, measured_mask, stage_history, last_stats):
    """정답, 복원, 절대 오차와 측정 단계별 변화를 표시합니다."""
    final = stage_history[-1]
    grid, antenna = final["grid"], final.get("antenna")
    truth = image_components(ground_truth)
    recon = image_components(final["mu_map"])
    rows = len(truth) + 1
    row_height = 1.8 + 3.5 / max(1.0, grid.display_ratio)
    fig, axes = plt.subplots(rows, 3, figsize=(16, row_height * rows), constrained_layout=True)
    for row, (name, reference) in enumerate(truth.items()):
        limits = _shared_limits(name, reference, recon[name])
        kind = _component_label(name, antenna)
        for ax, data, label in zip(axes[row, :2], (reference, recon[name]), ("Ground truth", "Reconstruction")):
            im = draw_component(ax, data, name, limits=limits, grid=grid)
            ax.set_title(f"{label} · {kind}")
            bar = fig.colorbar(im, ax=ax, fraction=0.046)
            if name == "Phase":
                label_phase_scale(bar)
        error = component_error(recon[name], reference, name)
        ax = axes[row, 2]
        im = grid.imshow(ax, error, cmap="inferno", vmin=0)
        ax.set_title(f"Absolute error · {kind}\n{_rmse_caption(error, name, antenna)}")
        fig.colorbar(im, ax=ax, fraction=0.046)

    points_ax, complexity_ax, ax_curve = axes[-1]
    grid.imshow(points_ax, next(iter(truth.values())), cmap="gray", alpha=0.35)
    for h in stage_history:
        pts = grid.xy(h["new_coords"])
        if len(pts):
            size = 18 if h["stage"] == 1 else max(1.5, 9 - h["stage"])
            marker = "s" if h["stage"] == 1 else "."
            points_ax.scatter(*pts.T, s=size, color=_stage_color(h["stage"]), marker=marker,
                              label=f"S{h['stage']} ({len(pts):,})", alpha=0.85)
    count = int(np.sum(measured_mask))
    points_ax.set_title(f"Measured points\n{count:,} points · {count / ground_truth.size:.1%} of input grid")
    points_ax.legend(loc="upper right", fontsize=7, markerscale=1.4, framealpha=0.85)
    complexity = grid.imshow(complexity_ax, last_stats["complexity_map"], cmap="magma")
    complexity_ax.set_title("Sampling complexity\n4th derivative + local 2D FFT")
    fig.colorbar(complexity, ax=complexity_ax, fraction=0.046)
    for ax in axes.flat:
        if ax is not ax_curve:
            ax.set(xlabel="x (m)" if antenna else "x", ylabel="y (m)" if antenna else "y")

    stages = [h["stage"] for h in stage_history]
    cum_pct = [100.0 * h["cum_measured"] / ground_truth.size for h in stage_history]
    rmses = [h["rmse"] for h in stage_history]
    ax_rmse = ax_curve.twinx()
    ax_curve.bar(stages, cum_pct, color="steelblue", alpha=0.65, width=0.55)
    ax_rmse.plot(stages, rmses, "o-", color="crimson", linewidth=2.2, markersize=7)
    ax_curve.set_xlabel("Scan stage")
    ax_curve.set_ylabel("Measured points (%)", color="steelblue")
    ax_rmse.set_ylabel("RMSE (V/m)" if antenna else "RMSE", color="crimson")
    ax_curve.set_xticks(stages)
    ax_curve.set_title("Input grid coverage vs. reconstruction RMSE")
    ax_curve.grid(True, linestyle="--", alpha=0.4)
    return fig


def plot_error_vs_ensemble_std(ground_truth, measured_mask, stage_history, n_bins=20):
    """미측정 위치에서 성분별 절대 오차와 앙상블 표준편차를 비교합니다."""
    final = stage_history[-1]
    if measured_mask.all():
        print("모든 픽셀을 측정하여 비교할 미측정 픽셀이 없습니다.")
        return
    truth = image_components(ground_truth)
    prediction = image_components(final["ensemble_mean"])
    spreads = (
        final["component_std"] if np.iscomplexobj(ground_truth) else {"Value": np.sqrt(np.maximum(final["var_map"], 0.0))}
    )
    fig, axes = plt.subplots(
        len(truth), 2, squeeze=False, figsize=(12, 5 * len(truth)), constrained_layout=True
    )
    fig.suptitle(
        f"Error vs Sigma  ·  Final grid {measured_mask.shape[1]} × {measured_mask.shape[0]}  ·  Stage {final['stage']}",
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
        plot_component_spread(ax, trend, sigma[keep], error[keep], name, n_bins, antenna=final.get("antenna"))

    return fig


def plot_component_spread(ax, trend, sigma, error, name, n_bins, *, antenna=None):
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
    if antenna and name != "Phase":
        label = "진폭 (V/m)"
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
    unit = " (rad)" if name == "Phase" else (" (V/m)" if antenna else "")
    if antenna and name != "Phase":
        prefix = "Amplitude · "
        ylabel = "Absolute amplitude error (V/m)"
    ax.scatter(sigma, error, s=6, linewidths=0, alpha=0.27, color="#166798", rasterized=True)
    ax.set_title(f"{prefix}Unmeasured pixels (n = {error.size:,})", loc="left", pad=10)
    ax.text(0.97, 0.95, f"Pearson r = {r_text}", transform=ax.transAxes, ha="right", va="top")
    ax.set_xlabel(r"Ensemble standard deviation $\sigma$" + unit)

    trend.set_title(f"{prefix}Error by standard deviation ({len(mae)} groups)", loc="left", pad=10)
    if len(mean_sigma) == 1:
        trend.vlines(mean_sigma, low, high, color="#76B6DB", lw=4, label="10th–90th percentile")
    else:
        trend.fill_between(mean_sigma, low, high, color="#BADDEB", alpha=0.72, label="10th–90th percentile")
    trend.plot(mean_sigma, mae, "o-", color="#066283", ms=4, lw=2, label="Mean absolute error")
    trend.set_xlabel(r"Mean $\sigma$ in each group" + unit)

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


def plot_stage_progression(ground_truth, stage_history):
    """각 성분별로 7단계 복원과 정답을 같은 척도에 표시합니다."""
    grid, antenna = stage_history[-1]["grid"], stage_history[-1].get("antenna")
    components = [image_components(h["mu_map"]) for h in stage_history]
    for name, reference in image_components(ground_truth).items():
        height = 2.0 + 6.8 / max(1.0, grid.display_ratio)
        fig, axes = plt.subplots(2, 4, figsize=(16, height), constrained_layout=True)
        limits = _shared_limits(name, reference, *(fields[name] for fields in components))
        label = _component_label(name, antenna)
        fig.suptitle(f"Reconstruction by stage · {label}", fontsize=15, fontweight="bold")
        for ax, h, fields in zip(axes.flat, stage_history, components):
            data = fields[name]
            draw_component(ax, data, name, limits=limits, grid=grid)
            pts = grid.xy(h["new_coords"])
            if len(pts):
                ax.scatter(*pts.T, s=3.5, c="red", alpha=0.7)
            pct = 100.0 * h["cum_measured"] / ground_truth.size
            score = _rmse_caption(component_error(data, reference, name), name, antenna)
            ax.set_title(
                f"Stage {h['stage']} · stride {h['stride']} · +{len(pts):,} pts\n"
                f"{pct:.1f}% of input grid · {score}", fontsize=9.5,
            )
            ax.axis("off")
        ax_gt = axes.flat[-1]
        im = draw_component(ax_gt, reference, name, limits=limits, grid=grid)
        ax_gt.set_title("Ground truth")
        ax_gt.axis("off")
        bar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01, label=label)
        if name == "Phase":
            label_phase_scale(bar)
        yield name, fig


def main():
    """명령행은 기본 설정으로 실행하며 지정한 옵션만 바꿉니다."""
    import argparse
    parser=argparse.ArgumentParser(description="7단계 측정 · Multi-KNN / Multi-RBF")
    parser.add_argument("--scan-mode",type=int,choices=(0,1,2),default=SCAN_MODE,help="0 가능한 두 모드, 1 검증, 2 순수 측정")
    parser.add_argument("--scan-order",type=int,choices=(0,1,2),default=SCAN_ORDER,help="0 기존, 1 동심원, 2 나선형")
    parser.add_argument("--order-scope",choices=("all","centers"),default=ORDER_SCOPE)
    parser.add_argument("--scan-center",nargs=2,type=float,metavar=("X","Y"),default=SCAN_CENTER)
    parser.add_argument("--turn-spacing",type=float,default=TURN_SPACING)
    parser.add_argument("--route-stage",type=int,choices=range(1,8),default=ROUTE_STAGE)
    parser.add_argument("--model",type=int,choices=(0,1,2),default=REGRESSION_MODEL,help="0 둘 다, 1 Multi-KNN, 2 Multi-RBF")
    parser.add_argument("--option",nargs="+",default=OPTION,help="all 전체, 0 내장 1~4, 또는 함수 번호 한 개 이상")
    parser.add_argument("--function-modes",nargs="+",metavar="N=M",help="함수별 모드 예시 1=1 2=2 3=0")
    parser.add_argument("--value-type",choices=("real","complex"),default=VALUE_TYPE)
    parser.add_argument("--shape",nargs=2,type=int,metavar=("NY","NX"),default=GRID_SHAPE)
    parser.add_argument("--center-mode",type=int,choices=(0,1,2),default=CENTER_MODE)
    parser.add_argument("--threshold-policy",type=int,choices=(0,1,2),default=THRESHOLD_POLICY)
    parser.add_argument("--fmax-refit",type=int,choices=(0,1,2),default=FMAX_REFIT)
    parser.add_argument("--compare-refit",action=argparse.BooleanOptionalAction,default=COMPARE_REFIT)
    parser.add_argument("--fmax-mode",type=int,choices=(0,1,2),default=FMAX_MODE)
    parser.add_argument("--fmax-budget",type=int,default=FMAX_BUDGET)
    parser.add_argument("--energy-fraction",type=float,default=ENERGY_FRACTION,help="f_max의 누적 에너지 비율 (0 초과 1 이하)")
    parser.add_argument("--plots",action=argparse.BooleanOptionalAction,default=SHOW_PLOTS)
    parser.add_argument("--error-vs-sigma",action=argparse.BooleanOptionalAction,default=SHOW_ERROR_VS_SIGMA,
                        help="정답 검증의 미측정점 오차와 앙상블 표준편차 그림 저장")
    parser.add_argument("--tune-rbf",action=argparse.BooleanOptionalAction,default=RBF_PILOT_TUNING)
    parser.add_argument("--output",type=Path,default=Path("results_retrain"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    option=args.option[0] if isinstance(args.option,list) and len(args.option)==1 else args.option
    modes = dict(FUNCTION_MODES)
    try:
        if isinstance(option, list):
            option = [int(n) for n in option]
        elif isinstance(option, str) and option.lower() != "all":
            option = int(option)
        if args.function_modes:
            modes = {}
            for pair in args.function_modes:
                n, mode = map(int, pair.split("="))
                if n in modes:
                    parser.error(f"{n}번 함수의 모드가 중복되었습니다.")
                modes[n] = mode
    except ValueError:
        parser.error("함수 번호와 모드를 확인하세요. 예시 --option 1 2 3 --function-modes 1=1 2=2 3=0")
    report=run_configured(fmax_refit=args.fmax_refit,compare_refit=args.compare_refit,
           refit_csv_path=(REFIT_CSV_PATH or args.output/"refit_comparison.csv") if args.compare_refit else None,
           fmax_mode=args.fmax_mode,fmax_budget=args.fmax_budget,
           energy_fraction=args.energy_fraction,scan_mode=args.scan_mode,function_modes=modes,regression_model=args.model,option=option,
           scan_order=args.scan_order,order_scope=args.order_scope,scan_center=args.scan_center,turn_spacing=args.turn_spacing,
           value_type=args.value_type,shape=args.shape,center_mode=args.center_mode,
           threshold_policy=args.threshold_policy,rbf_pilot_tuning=args.tune_rbf,
           csv_path=CSV_PATH or args.output/"comparison.csv",stage_csv_path=STAGE_CSV_PATH or args.output/"stages.csv",
           data_dir=DATA_DIR or args.output/"data")
    if report["refit_comparison"]:
        print("\n재학습 비교 · 공통 k=10")
        for rec in report["refit_comparison"]:
            err = [f"{k}={rec[k]:.6g}" for k in ("common_amplitude_rmse","common_phase_rmse_rad","common_value_rmse")
                   if rec[k] is not None]
            rate=rec["common_avoidance_pct"]
            print(rec["scan_mode"],rec["option"],rec["model"],rec["fmax_refit"],rec["applied"],
                  rec["measured"],"점",f"{rate:.2f}%" if rate is not None else "—",
                  *err,f"{rec['compute_s']:.3f}초")
    print("\n공통 k=10 격자 기준")
    for r in report["comparison"]:
        a=r["common_avoidance_pct"]
        pct=f"{a:.2f}%" if a is not None else "산출 불가"
        print(r["scan_name"], r["option"], r["model"], r["center"], r["policy"], r["measured"],"점",pct,
              f"{r['compute_s']:.3f}초")
        print(f"  기존 {r['n_fit']}점 + 주파수 점검 {r['n_fmax_extra']}점 | 최종 학습 {r['n_train_final']}점 | 기존 선형 {r['fmax_before']} | {r['fmax_status']}")
        print("  "+_format_fmax(r["own_fmax"],r["truth_fmax"],r["fmax_unit"],r["energy_fraction"],
                                 r["scan_mode"]==1,r["frequency_note"],r["truth_frequency_note"]))
        if r["scan_mode"]==1:
            for key in ("amplitude_rmse","phase_rmse_rad","value_rmse"):
                value=r["common_"+key]
                if value is not None:
                    print("  ",key,f"{value:.7g}")
    if report["mode_checks"]:
        save_comparison(report["mode_checks"],args.output/"mode_checks.csv")
    if args.plots:
        for mode,c,p,m,n,item in iter_scans(report["experiments"]):
            if PLOT_OPTIONS is not None and n not in selected_options(PLOT_OPTIONS, FUNCTIONS):
                continue
            prefix=f"mode{mode}_function{n}_model{m}_center{c}_policy{p}"
            def save_plot(fig,tag):
                if fig is None:
                    return
                fig.savefig(args.output/f"{prefix}_{tag}.png",dpi=120,bbox_inches="tight")
                plt.close(fig)
            route_stage = args.route_stage or (2 if args.order_scope=="centers" else 1)
            save_plot(plot_scan_routes(item, route_stage),"routes")
            if SHOW_FMAX_DIAGNOSTICS:
                save_plot(plot_frequency_diagnostics(item),"frequency")
            if item["has_ground_truth"]:
                save_plot(plot_measured_points(item["mask"],item["history"]),"points")
                if item.get("prediction_k10") is None:
                    save_plot(plot_ground_truth_and_ensemble_mean(item["ground_truth"],item["history"]),"final")
                data=(item["ground_truth"],item["mask"],item["history"])
                if args.error_vs_sigma:
                    save_plot(plot_error_vs_ensemble_std(*data),"uncertainty")
                if DETAIL_ANALYSIS:
                    save_plot(plot_scan_results(*data,item["last_stats"]),"process")
                    for tag,fig in plot_stage_progression(data[0],data[2]):
                        save_plot(fig,"stages_"+str(tag))
            else:
                save_plot(show_measurement_results(item),"measurement")
            if item.get("prediction_k10") is not None:
                for name,fig in plot_k10_figures(item):
                    save_plot(fig,"k10_"+name)
    print("결과 폴더",args.output.resolve())


if __name__=="__main__":
    main()
