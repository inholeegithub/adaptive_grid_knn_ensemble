"""Seven-stage adaptive scanning or single-stage full-grid acquisition. Requires Python 3.10 or later.

python scan_7stage_retrain.py --full-grid --scan-order raster --option 5 --shape 282 282 --scan-mode 2
python scan_7stage_retrain.py --full-grid --scan-order spiral --option 5 --shape 90 160 --scan-mode 2
python scan_7stage_retrain.py --scan-order 2 --option all --scan-mode 0 --model 0
python scan_7stage_retrain.py --option 1 2 3 --function-modes 1=1 2=2 3=0 --shape 65 65
python scan_7stage_retrain.py --scan-mode 2 --model 2 --option 13
python scan_7stage_retrain.py --signal-mode auto --option 7 --value-type real
python scan_7stage_retrain.py --signal-mode auto_once --option 7 --value-type real
python scan_7stage_retrain.py --joint-stopping stagewise_by_mode --signal-mode low_frequency --option 7 --value-type real
python scan_7stage_retrain.py --joint-stopping stagewise_by_mode --signal-mode high_frequency --option 9 --value-type complex
python scan_7stage_retrain.py --joint-stopping stagewise_by_mode --signal-mode defect --option 5 --value-type complex
python scan_7stage_retrain.py --joint-stopping stagewise_optimized --signal-mode defect --option 5 --value-type complex
Register instruments under "measure" in FUNCTIONS. See scan_7stage_retrain.ipynb for examples.
Importing this module does not start a scan. Call run_configured or run_all to begin.
"""
from __future__ import annotations
# 1. Inputs and scan modes
OPTION = 2                   # One ID, a list of IDs, "all" including custom functions, or 0 for IDs 1-5
# OPTION = [6, 7, 8, 9, 10, 11, 12]   # All electric field models
# OPTION = [1, 2, 3, 4, 5]     # All synthetic test signals
# OPTION = [6, 12]                  # Compare the ideal array with an array with feed errors
SCAN_MODE = 1                # 0 both where available / 1 validation / 2 measurement only
RASTER_SCAN = False          # True measures the entire grid in Stage 1. SCAN_ORDER selects the path.
FUNCTION_MODES = {}          # Per-function overrides, e.g. {1: 1, 2: 2, 3: 0, 4: 1, 5: 2}
VALUE_TYPE = "complex"       # "real" for a scalar or "complex" for amplitude and phase
# Reference counts on a unit span, including both endpoints.
# Columns are real and complex. Each value is ceil(40 * historical f99) + 1.
K20_SIDES = {
    1: (948, 915),
    2: (1700, 1359),
    3: (796, 1479),
    4: (410, 165),
    5: (554, 563),
    6: (243, 240),
    7: (90, 233),
    8: (145, 200),
    9: (559, 204),
    10: (90, 233),
    11: (179, 215),
    12: (243, 243),
    13: (90, 90),
}
GRID_SHAPE = "k20"           # Scale the interval count on each axis, or set a fixed (ny, nx).
F_PRIOR = None               # Prior bandwidth in cycles per physical unit. None uses K20_SIDES.

X_RANGE = (0.0, 1.0)
Y_RANGE = (0.0, 1.0)
INITIAL_STRIDE = None        # None for automatic spacing or a positive integer stride

# Acquisition order. Point selection and training order stay the same.
SCAN_ORDER = 0               # 0 original / 1 "rings" / 2 "spiral" / 3 "raster". Full-grid order 0 is raster.
ORDER_SCOPE = "all"          # Adaptive scans only. Use "all" for every batch or "centers" for cell centers.
SCAN_CENTER = None           # Physical coordinates (x, y). Defaults to the midpoint of the scan area.
TURN_SPACING = None          # Radial increment per turn or ring width. None selects it automatically.
SHOW_ROUTE = True            # Show paths from stored coordinates without additional measurements.
ROUTE_STAGE = None           # None selects a stage automatically. Choose 1-7 to display a specific stage.

# 2. Regression and phase correction
REGRESSION_MODEL = 0         # 0 compare both models / 1 Multi-KNN / 2 Multi-RBF
REGRESSION_SCALING = "isotropic"  # Preserve physical aspect ratio. Also accepts "minmax" and "standard".
PHASE_CORRECTION = 4         # 0 off / 1 plane wave / 2 spherical wave / 3 quadratic / 4 automatic
RBF_MEMBERS = [(0.70, 1e-5), (0.85, 1e-6), (1.00, 1e-5),
               (1.12, 1e-4), (1.25, 1e-3)]
RBF_PILOT_TUNING = True      # Select adaptive Multi-RBF kernel settings using pilot errors.

# 3. Cell-center measurements
CENTER_CHECK = True          # Set to False to skip extra cell-center checks.
CENTER_MODE = 2              # 0 compare both methods / 1 batch / 2 adaptive
PILOT_FRACTION = 0.25        # Fraction of centers to measure first, in (0, 1]

# 4. Variance threshold
VAR_THRESHOLD = "auto"       # "auto" for initial calibration or a numeric threshold
THRESHOLD_POLICY = 2         # 0 compare both policies / 1 fixed initial threshold / 2 dynamic updates at each stage
DYNAMIC_RATE = 0.5           # Update rate in (0, 1]
TARGET_RATIO = 1.0           # Target RMSE as a multiple of the initial validation RMSE
THRESHOLD_COST = 2.0         # Cost weight for additional measurements
ROUGHNESS_GUARD = 3.0        # Correction factor for high-frequency variations

# 5. Predictions and output
FMAX_REFIT = 2               # 0 no refit / 1 refit on all points / 2 adaptive refit with multiple RBF widths as needed
COMPARE_REFIT = True         # Compare errors and costs for all refit options using the same measurements.
REFIT_CSV_PATH = None        # Set a path such as "refit_comparison.csv" to save the comparison table.
FMAX_MODE = 2                # 0 linear interpolation / 1 cubic without extra measurements / 2 adaptive frequency probes
SHOW_FMAX_DIAGNOSTICS = True # Plot measurement locations and residual energy versus frequency.
# The reference is unknown until the scan finishes. Recheck both denominators afterwards.
JOINT_CONTROL = True        # Combine spectral convergence and out-of-sample errors in adaptive mode.
JOINT_CUBIC = "hybrid"       # Alternatives: "make_interp_spline", "RectBivariateSpline"
JOINT_SMOOTHING = "qr"       # Noise branch only. Alternatives: "svd" (Fourier basis), "direct_svd" (measured grid).
JOINT_REUSE = True           # Reuse the frequency order and final predictions in Hybrid.
JOINT_EARLY_LOCAL = True    # Check local convergence one stage earlier.
JOINT_ADAPTIVE_ORDER = False # Set True to select cubic or quintic transfer on fresh probes.
ADAPTIVE_STAGE3_GRID = False  # From Stage 3, reassess the spacing before each new global grid.
NEXT_GRID_OVERSAMPLING = 2.0  # Use up to 1 / this factor of the proposed Nyquist frequency to identify low bandwidth.
JOINT_ERROR = .003          # Relative L2 threshold on fresh check points.
SIGNAL_MODE = "legacy"       # Joint Scan only. Also "auto", "auto_once", "low_frequency", "high_frequency" or "defect".
# "auto" checks for missed defects as new readings arrive. "auto_once" freezes the Stage 2 decision.
JOINT_STOPPING = "low_noise_only"  # Also "baseline", "strict", "adaptive", "adaptive_spatial" or a stagewise rule below.
# Stagewise rules: "stagewise" (shared), "stagewise_by_mode" (examples), "stagewise_optimized" (fitted).
# Each row holds (ordinary, secondary) prediction NRMSE limits as fractions. 0.001 means 0.1%.
# Stage 1 fits the pilot. Secondary limits cover confirmation, broad-spectrum checks and smoothing.
# "continuous_noise" uses this schedule and adapts spectral shrinkage and the corrected stopping limit.
# "stagewise" uses this common schedule for all signals.
STAGE_TOLERANCES = {
    2: (.001, None),  # Pilot verification only (0.1%).
    3: (.003, .010),
    4: (.003, .010),
    5: (.003, .010),
    6: (.003, .010),
    7: (.003, .010),
}

# Set JOINT_STOPPING = "stagewise_by_mode" and choose SIGNAL_MODE = "auto" or a key below.
# These editable examples are starting values. Only eligible stages can stop a scan.
STAGE_TOLERANCES_BY_MODE = {
    "low_frequency": {   # Try OPTION = 7 with VALUE_TYPE = "real"
        2: (.0010, None),   # Pilot verification only.
        3: (.0030, .0060),
        4: (.0040, .0070),
        5: (.0050, .0080),
        6: (.0060, .0090),
        7: (.0075, .0100),
    },
    "high_frequency": {  # Try OPTION = 9 with VALUE_TYPE = "complex"
        3: (.0010, .0030),
        4: (.0015, .0040),
        5: (.0020, .0050),
        6: (.0025, .0060),
        7: (.0030, .0075),
    },
    "defect": {          # Try OPTION = 5 with VALUE_TYPE = "complex"
        4: (.0010, .0020),  # First possible check for a broad spectrum with early local stopping.
        5: (.0015, .0030),
        6: (.0020, .0040),
        7: (.0030, .0050),
    },
}

# Select "stagewise_optimized" with a manual SIGNAL_MODE or "auto". Limits are fractions.
# Manual modes use matched_train, fitted on 300 synthetic fields shared by both models and data types.
OPTIMIZED_STAGE_TOLERANCES_BY_MODE = {
    "low_frequency": {
        2: (0.0090, None),
        3: (0.0060, 0.0060),
        4: (0.0040, 0.0070),
        5: (0.0050, 0.0080),
        6: (0.0060, 0.0090),
        7: (0.0075, 0.0100),
    },
    "high_frequency": {
        3: (0.0010, 0.0090),
        4: (0.0100, 0.0100),
        5: (0.0100, 0.0100),
        6: (0.0025, 0.0060),
        7: (0.0030, 0.0075),
    },
    "defect": {
        4: (0.0010, 0.0015),
        5: (0.0040, 0.0040),
        6: (0.0100, 0.0100),
        7: (0.0030, 0.0050),
    },
}

# Automatic routing uses auto_train. The Stage 2 pilot limit also controls additional screening.
OPTIMIZED_AUTO_STAGE_TOLERANCES_BY_MODE = {
    "low_frequency": {
        2: (0.0025, None),
        3: (0.0001, 0.0001),
        4: (0.0050, 0.0050),
        5: (0.0001, 0.0001),
        6: (0.0060, 0.0060),
        7: (0.0075, 0.0100),
    },
    "high_frequency": {
        3: (0.0010, 0.0100),
        4: (0.0005, 0.0005),
        5: (0.0001, 0.0100),
        6: (0.0001, 0.0001),
        7: (0.0030, 0.0075),
    },
    "defect": {
        4: (0.0010, 0.0015),
        5: (0.0040, 0.0040),
        6: (0.0100, 0.0100),
        7: (0.0030, 0.0050),
    },
}

LOW_NOISE_THRESHOLD_BY_TYPE = {"real": .004, "complex": .005}  # Stage 2 noise RMS / pilot RMS.
ADAPTIVE_TOLERANCE_BY_TYPE = {"real": .0075, "complex": .003}
ADAPTIVE_TOLERANCE = None    # None selects by data type. A fraction overrides both defaults for adaptive stopping.
BUDGET_CONTROL = True       # False removes the cumulative reading cap while keeping Joint Scan active.
MIN_AVOIDANCE = .50
TARGET_AVOIDANCE = .60
PROBE_RESERVE = .10
INITIAL_LIMIT = 100
EARLY_STOPPING = True
FMAX_REL_TOL = .02
NRMSE_TARGET = .01
IMPROVEMENT_TOL = .01
PATIENCE = 2
FMAX_ERROR_LIMIT = .05
UNSEEN_TARGET = .02
FMAX_BUDGET = 2048           # Maximum check probes per configuration (legacy mode also caps at 1%)
ENERGY_FRACTION = 0.99       # Cumulative energy fraction for measured and ground-truth f_max, in (0, 1]
PREDICT_K10 = True           # Predict on the k=10 grid and compute its RMSE when ground truth is available.
SHOW_PLOTS = True            # Plot measured points, thresholds, predictions and validation results for both grids.
PLOT_OPTIONS = None          # None for all selected functions or [8] for function 8 only
SHOW_ERROR_VS_SIGMA = True   # Compare absolute error with ensemble spread at unmeasured final-grid points in validation mode.
DETAIL_ANALYSIS = False       # True computes and reports image changes. SHOW_PLOTS controls figure output.
CSV_PATH = None              # Example path "scan_comparison.csv"
STAGE_CSV_PATH = None        # Example path "scan_stages.csv"
DATA_DIR = None              # Save measurements and predictions per configuration as .npz files, e.g. in "scan_data".
VERBOSE = False              # Set to False to suppress progress messages for individual stages.


# Example formula for function 13. Available in both validation and measurement-only modes.
def example_function(x, y, value_type=None):
    kind = VALUE_TYPE if value_type is None else value_type
    return x + 2*y if kind == "real" else complex(x + 2*y, x - y)

CUSTOM_FUNCTION = example_function
DEVICE_FUNCTION = None   # Assign the instrument callback, e.g. DEVICE_FUNCTION = my_reader

# Example instrument connection. Adapt the readout call to match your instrument.
# def my_reader(x, y):
#     amplitude, phase_rad = instrument.measure(x, y)
#     return amplitude * np.exp(1j * phase_rad)
# DEVICE_FUNCTION = my_reader

# Register functions by ID. Reusing an ID from 1 to 13 replaces that built-in function.
# Register a formula as a callable. For hardware, use {"measure": my_reader}.
FUNCTIONS = {}
# def f101(x, y):
#     return x*y if VALUE_TYPE == "real" else complex(x*y, x-y)
# FUNCTIONS[101] = f101
# FUNCTIONS[102] = {"name": "Instrument A", "measure": my_reader}                 # No ground truth
# FUNCTIONS[103] = {"name": "Instrument B", "measure": sensor_b, "truth": ref_b}  # Separate ground truth


# Functions 6–12 use a source plane at z=0 and scan points (x, y, SCAN_Z_M) in meters.
FREQUENCY_HZ = 2.45e9         # Transmit frequency (Hz)
SCAN_Z_M = 0.50               # Perpendicular distance from the antenna to the scan plane (m)

# Functions 6 and 12 use a planar array with individually phased elements.
ARRAY_SHAPE = (8, 8)          # Element counts (rows along y, columns along x)
ARRAY_CENTER_M = (0.5, 0.5)   # Array center (x, y)
SPACING_LAMBDA = 0.5          # Element spacing in wavelengths
STEER_DEG = (0.0, 0.0)        # Steering angles (polar angle from +z, azimuth from +x toward +y)
ELEMENT_MOMENT_AM = 2.0e-5    # Current moment per element I0 * length (A m)

# Function 7 uses a single y-directed dipole in free space.
DIPOLE_CENTER_M = (0.5, 0.5)  # Dipole position (x, y)
DIPOLE_MOMENT_AM = 2.0e-4     # Dipole current moment I0 * length (A m)

# Function 8 uses a uniformly illuminated, y-polarized rectangular aperture with a broadside beam.
APERTURE_CENTER_M = (0.5, 0.5) # Aperture center (x, y)
APERTURE_SIZE_M = (0.30, 0.18) # Aperture width along x and height along y (m)
APERTURE_FIELD_V_M = 1.0       # Aperture field amplitude (V/m) at zero phase

# Function 9 uses two y-polarized waves in the xz plane with x referenced to APERTURE_CENTER_M[0].
PLANE_ANGLES_DEG = (-18.0, 32.0)  # Positive angles run from +z toward +x.
PLANE_FIELDS_V_M = (1.0, 0.82)    # Amplitude of each plane wave (V/m)
PLANE_PHASE_DEG = 35.0            # Initial phase offset of the second wave (degrees)

# Functions 10 and 11 share the aperture center and amplitude of function 8.
GUIDE_SIZE_M = (0.08636, 0.04318) # Waveguide width a and height b (m)
DISK_RADIUS_M = 0.20              # Radius of the focused aperture (m)
FOCUS_M = 0.50                    # Design focal distance from the aperture (m)

# Function 12 modifies the feeds of array 6 using (one-based row, column, amplitude ratio, phase shift in degrees).
ARRAY_FAULTS = ((2, 5, 0.0, 0.0), (6, 3, 0.55, 70.0))  # Use () to match function 6.

# Functions 2–5 use normalized coordinates. Vary each shift by up to +/-0.05 to test other locations.
TEST_SHIFT_XY = (0.0, 0.0)        # Offset (dx, dy) for all simulated defects and patterns
DEFECT_SCALE = 1.0                # Defect width multiplier for functions 2 and 5. Smaller defects are harder to detect.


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
    """Return endpoint-inclusive grid counts as (rows, columns). Prompt at runtime if grid is None."""
    if grid is None:
        rows, cols = DEFAULT_SHAPE
        grid = input(f"Grid size (rows, columns) [{rows}, {cols}] > ").strip() or DEFAULT_SHAPE
    if isinstance(grid, str):
        fields = grid.lower().replace("×", ",").replace("x", ",").split(",")
        try:
            grid = tuple(int(field) for field in fields)
        except ValueError:
            raise ValueError("Enter the row and column counts as two numbers, e.g. 257, 257.") from None
        if len(grid) == 1:
            grid = grid[0]
    if isinstance(grid, (int, np.integer)):
        grid = (grid, grid)
    if not (isinstance(grid, (list, tuple)) and len(grid) == 2
            and all(isinstance(n, (int, np.integer)) and n >= min_points for n in grid)):
        raise ValueError(f"Both grid dimensions must be integers of at least {min_points}.")
    return tuple(map(int, grid))


def _axis_limits(name, limits, length):
    """Interpret legacy length-only arguments as intervals starting at zero."""
    if limits is None:
        limits = (0.0, 1.0 if length is None else length)
    elif length is not None:
        raise ValueError(f"Specify either the range or the length of the {name} axis.")
    try:
        if isinstance(limits, (str, bytes)):
            raise ValueError
        start, stop = map(float, limits)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Enter the {name}-axis range as (start, end).") from None
    if not np.isfinite(stop - start) or stop <= start:
        raise ValueError(f"The {name}-axis endpoints must be finite and start must be less than end.")
    return start, stop


class ScanGrid:
    """Map array indices (row, column) to physical coordinates (x, y), including both endpoints."""

    def __init__(self, shape, x_range=None, y_range=None, *, Lx=None, Ly=None, prediction_only=False,
                 regression_scaling=None, raster_scan=False):
        self.shape = resolve_grid_shape(shape, min_points=2 if prediction_only or raster_scan else 3)
        self.ny, self.nx = self.shape
        self.x_range = _axis_limits("x", x_range, Lx)
        self.y_range = _axis_limits("y", y_range, Ly)
        x0, x1 = self.x_range
        y0, y1 = self.y_range
        self.lengths = (x1 - x0, y1 - y0)
        self.intervals = np.array([self.ny - 1, self.nx - 1])
        self.intervals.setflags(write=False)
        self.regression_scaling = REGRESSION_SCALING if regression_scaling is None else regression_scaling
        if not isinstance(self.regression_scaling, str) or self.regression_scaling not in ("minmax", "standard", "isotropic"):
            raise ValueError('REGRESSION_SCALING must be "minmax", "standard" or "isotropic".')
        self.dx = (x1 - x0) / (self.nx - 1)
        self.dy = (y1 - y0) / (self.ny - 1)
        self.x = np.linspace(x0, x1, self.nx)
        self.y = np.linspace(y0, y1, self.ny)
        if not (np.all(np.diff(self.x) > 0) and np.all(np.diff(self.y) > 0)):
            raise ValueError("Adjacent grid points are indistinguishable over this range. Check the units and grid size.")
        self.x.setflags(write=False)
        self.y.setflags(write=False)

    def to_unit(self, x, y):
        """Map physical (x, y) to dimensionless (u, v) without clipping."""
        return ((np.asarray(x) - self.x[0]) / self.lengths[0],
                (np.asarray(y) - self.y[0]) / self.lengths[1])

    def from_unit(self, u, v):
        """Recover the physical (x, y) axes or point coordinates."""
        return (self.x[0] + np.asarray(u) * self.lengths[0],
                self.y[0] + np.asarray(v) * self.lengths[1])

    def unit_rc(self, coords):
        """Map integer or fractional (row, column) indices directly to (v, u)."""
        return np.asarray(coords, dtype=float) / self.intervals

    def unit_axes(self, axes):
        return tuple(a / n for a, n in zip(axes, self.intervals))

    def offsets(self, coords):
        """Physical offsets in array order, independent of the origin."""
        return np.asarray(coords, dtype=float) * (self.dy, self.dx)

    def output_grid(self, shape):
        return ScanGrid(shape, self.x_range, self.y_range, prediction_only=True,
                        regression_scaling=self.regression_scaling)

    def stage_shape(self, base, *, budget=None):
        """Target a common pitch on both axes, with cap for a small pilot or a limited budget."""
        spans = np.asarray(self.lengths[::-1])
        counts = (base - 1) * (spans / spans.min())
        nearest = np.rint(counts)
        counts = np.where(abs(counts - nearest) <= 4 * np.spacing(counts), nearest, counts)
        cap = self.intervals
        if budget is not None and np.prod(np.minimum(cap, np.ceil(counts))+1) > budget:
            if budget < 16:
                raise ValueError("At least 16 points are required for a two-axis spline.")
            low, high = 0., 1.
            for _ in range(40):
                mid = (low + high) / 2
                test = np.clip(np.ceil(mid * counts), 3, cap)
                if np.prod(test + 1) <= budget:
                    low = mid
                else:
                    high = mid
            counts = np.maximum(3, np.ceil(low * counts))
        return tuple(map(int, np.minimum(cap, np.ceil(counts)) + 1))

    def xy(self, coords):
        rows, cols = np.asarray(coords).T
        return np.column_stack((self.x[cols], self.y[rows]))

    def check_positions(self, records, coords):
        """Check that any recorded physical coordinates match the current grid indices."""
        for name, expected, step in zip(("x", "y"), self.xy(coords).T, (self.dx, self.dy)):
            if name in records.dtype.names:
                tolerance = np.minimum(step / 4, step * 1e-7 + 4 * np.abs(np.spacing(expected)))
                if not np.all(np.abs(records[name] - expected) <= tolerance):
                    raise ValueError(f"The recorded {name} coordinates do not match the specified scan range or grid.")

    def metadata(self):
        return dict(shape=self.shape, x_range=self.x_range, y_range=self.y_range,
                    lengths=self.lengths, spacing=(self.dx, self.dy), regression_scaling=self.regression_scaling)

    @property
    def extent(self):
        # Align imshow pixel centers with measurement coordinates, with row 0 at y0.
        return (self.x[0] - self.dx / 2, self.x[-1] + self.dx / 2,
                self.y[-1] + self.dy / 2, self.y[0] - self.dy / 2)

    @property
    def aspect_ratio(self):
        return self.lengths[0] / self.lengths[1]

    @property
    def display_ratio(self):
        # Limit the figure size, while keeping equal physical scale on the axes.
        return np.clip(self.aspect_ratio, 0.5, 3.0)

    def set_axes(self, ax, ticks=5):
        # Keep the image pixel centers at their measured locations, but crop the half-pixel margins.
        ax.set(xlim=self.x_range, ylim=self.y_range[::-1], aspect="equal")
        ax.set(xlabel="x", ylabel="y")
        ax.set_xticks(np.linspace(*self.x_range, min(ticks, self.nx)))
        ax.set_yticks(np.linspace(*self.y_range, min(ticks, self.ny)))

    def imshow(self, ax, data, **style):
        image = ax.imshow(data, origin="upper", extent=self.extent, interpolation="nearest", **style)
        self.set_axes(ax)
        return image

    def indices(self, x, y):
        """Return the (row, column) indices of the nearest final-grid point to a physical location."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if not (np.all((self.x[0] <= x) & (x <= self.x[-1])) and
                np.all((self.y[0] <= y) & (y <= self.y[-1]))):
            raise ValueError("The coordinates lie outside the specified scan range.")
        u, v = self.to_unit(x, y)
        row = np.rint(v * (self.ny - 1)).astype(int)
        col = np.rint(u * (self.nx - 1)).astype(int)
        return row, col

    def initial_stride(self, stride=None):
        if stride is None:
            return max(1, min(32, (min(self.shape) - 1) // 8))
        if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or not 1 <= stride < min(self.shape):
            raise ValueError("The initial stride must be a positive integer smaller than the shorter grid dimension.")
        return int(stride)


def synthetic_samples(grid, row, col, *, mode="real", noise_std=0.005, seed=42):
    """Evaluate function 1 only at requested coordinates. Noise at each point is independent of scan order."""
    row, col = np.broadcast_arrays(row, col)
    X = col / (grid.nx - 1)
    Y = row / (grid.ny - 1)

    # (a) Smooth low-frequency background with a nearly zero fourth derivative
    smooth_bg = 0.25 * np.sin(np.pi * X) * np.cos(np.pi * Y) + 0.15 * X

    # (b) Sharp circular step that produces a strong fourth derivative
    r_mesa = np.sqrt((X - 0.32) ** 2 + (Y - 0.35) ** 2)
    sharp_mesa = 0.55 / (1.0 + np.exp((r_mesa - 0.14) / 0.008))

    # (c) Local high-frequency interference pattern for detection by the local FFT
    env_fringe = np.exp(-((X - 0.70) ** 2 + (Y - 0.68) ** 2) / (2.0 * 0.11**2))
    high_freq_fringe = 0.45 * env_fringe * np.cos(2.0 * np.pi * 22.0 * (X * 0.8 + Y * 0.6))

    # (d) Narrow peaks and localized defects
    defect1 = 0.65 * np.exp(-((X - 0.72) ** 2 + (Y - 0.25) ** 2) / (2.0 * 0.018**2))
    defect2 = -0.50 * np.exp(-((X - 0.25) ** 2 + (Y - 0.75) ** 2) / (2.0 * 0.022**2))

    field = smooth_bg + sharp_mesa + high_freq_fringe + defect1 + defect2
    if noise_std > 0:
        # Seed the noise by coordinate to reproduce each value without generating unmeasured samples.
        def noise_key(r, c):
            if r == int(r) and c == int(c):
                return [seed, int(r), int(c)]
            # Use continuous coordinates between grid points and retain the original seeds at integer indices.
            return [seed, 1, round(float(r) * 2**32), round(float(c) * 2**32), 1]

        noise = np.fromiter(
            (np.random.default_rng(noise_key(r, c)).normal(0, noise_std)
             for r, c in zip(row.flat, col.flat)), dtype=float, count=row.size,
        )
        field = field + noise.reshape(row.shape)
    # Use a fixed amplitude range so that scaling does not require extrema at unmeasured locations.
    field = np.clip((field + 0.65) / 1.60, 0., 1.)
    if mode == "real":
        return field
    if mode != "complex":
        raise ValueError('Select "real" or "complex" as the measurement type.')

    phase = (
        2 * np.pi * (0.85 * X - 0.4 * Y)
        + 0.8 * np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y)
        + 1.5 * np.exp(-((X - 0.72) ** 2 + (Y - 0.25) ** 2) / (2 * 0.055**2))
        + 0.6 * env_fringe * np.sin(2 * np.pi * 22 * (0.8 * X + 0.6 * Y))
    )
    return field * np.exp(1j * phase)


def generate_synthetic_target(size=DEFAULT_SHAPE, noise_std=0.005, seed=42, mode="real"):
    """Generate the synthetic signal only when the full grid is explicitly requested."""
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
    """Subdivide the rectangular aperture and use eight-point Gauss-Legendre quadrature on each interval."""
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
    """Integrate the polar area element rho drho dphi with radial Gauss-Legendre and periodic azimuthal quadrature."""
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
    """Apply complex feed factors to selected array elements using one-based row and column indices."""
    if not isinstance(faults, (tuple,list)):
        raise ValueError("Set ARRAY_FAULTS to a list of (row, column, amplitude ratio, phase shift) tuples.")
    changed = set()
    for entry in faults:
        if not isinstance(entry, (tuple,list)) or len(entry) != 4:
            raise ValueError("Each feed change must have the form (row, column, amplitude ratio, phase shift).")
        row, col, gain, angle = entry
        if not all(isinstance(k,(int,np.integer)) and not isinstance(k,bool) and 1 <= k <= dim
                   for k,dim in zip((row,col),feed.shape)):
            raise ValueError("ARRAY_FAULTS rows and columns must start at 1 and lie within ARRAY_SHAPE.")
        if (row,col) in changed:
            raise ValueError("ARRAY_FAULTS lists the same element more than once.")
        if any(not isinstance(k,(float,int,np.integer,np.floating)) or isinstance(k,bool)
               or not np.isfinite(k) for k in (gain,angle)) or gain < 0:
            raise ValueError("The amplitude ratio must be finite and nonnegative, and the phase shift must be finite.")
        changed.add((row,col))
        feed[row-1,col-1] *= gain * np.exp(1j*np.deg2rad(angle))


def make_antenna(option, value_type, settings=None):
    """Return the reader and settings for functions 6–12. Evaluate the field only at requested coordinates."""
    if not isinstance(option, (int, np.integer)) or option not in (6, 7, 8, 9, 10, 11, 12):
        raise ValueError("Select electric field ID from 6 to 12.")
    if value_type not in ("real", "complex"):
        raise ValueError('Set VALUE_TYPE to "real" or "complex".')
    cfg = DEFAULT_ANTENNA.copy()
    if settings is not None:
        unknown = set(settings).difference(cfg)
        if unknown:
            raise ValueError("Unknown antenna settings " + ", ".join(sorted(map(str, unknown))))
        cfg.update(settings)

    def finite(v):
        return (isinstance(v, (float, int, np.integer, np.floating))
                and not isinstance(v, bool) and np.isfinite(v))

    def positive(name):
        v = cfg[name]
        if not finite(v) or v <= 0:
            raise ValueError(f"{name} must be a finite positive real number.")
        return float(v)

    def pair(name):
        p = cfg[name]
        if not isinstance(p, (list, tuple)) or len(p) != 2 or not all(map(finite, p)):
            raise ValueError(f"{name} requires two finite real numbers.")
        return tuple(map(float, p))

    f, z = positive("FREQUENCY_HZ"), positive("SCAN_Z_M")
    wavelength = c0 / f
    beta = 2 * pi / wavelength
    info = dict(frequency_hz=f, z_m=z)

    if option in (6, 12):
        # Element positions and feed phases for the planar array
        shape = cfg["ARRAY_SHAPE"]
        if (not isinstance(shape, (tuple, list)) or len(shape) != 2
                or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in shape)):
            raise ValueError("ARRAY_SHAPE must contain positive integer row and column counts.")
        rows, cols = map(int, shape)
        center, steering = pair("ARRAY_CENTER_M"), pair("STEER_DEG")
        if not 0 <= steering[0] <= 90:
            raise ValueError("The first angle in STEER_DEG must be between 0 and 90 degrees from +z.")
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
        if option == 12:
            faults = cfg["ARRAY_FAULTS"]
            _element_faults(feed, faults)
            info.update(kind="faulty_array", faults=tuple(map(tuple,faults)), label="Planar array with feed errors",
                        caption=f"{rows} × {cols} array with {len(faults)} feed changes",
                        detail=f"{rows} rows × {cols} columns · {len(faults)} feed changes · steering {steering}°")
    elif option == 7:
        # Single infinitesimal dipole along y
        sx, sy = pair("DIPOLE_CENTER_M")
        moment = positive("DIPOLE_MOMENT_AM")
        feed = 1j * beta * (mu_0 * c0) * moment / (4 * pi)
        info.update(kind="dipole", center_m=(sx, sy), moment_am=moment)
    elif option == 9:
        cx, cy = pair("APERTURE_CENTER_M")
        angles, amplitudes = pair("PLANE_ANGLES_DEG"), pair("PLANE_FIELDS_V_M")
        phi = cfg["PLANE_PHASE_DEG"]
        if max(map(abs,angles)) >= 90 or min(amplitudes) < 0 or not finite(phi):
            raise ValueError("Function 9 requires incidence angles strictly between -90 and 90 degrees, nonnegative amplitudes and a finite phase offset.")
        angle = np.deg2rad(angles)
        kx = beta*np.sin(angle)
        feed = np.asarray(amplitudes)*np.exp(1j*(np.deg2rad([0.,phi])-beta*z*np.cos(angle)))
        info.update(kind="plane_pair", center_m=(cx,cy), angles_deg=angles, fields_v_m=amplitudes,
                    phase_deg=float(phi), label="Two-plane-wave interference", caption="Two coherent plane waves",
                    detail=f"Incidence angles {angles}° · amplitudes {amplitudes} V/m · initial phase offset {phi:g}°")
    elif option == 10:
        cx, cy = pair("APERTURE_CENTER_M")
        size = pair("GUIDE_SIZE_M")
        a,b = size
        if not a > b > 0:
            raise ValueError("GUIDE_SIZE_M must satisfy width a > height b > 0.")
        if f <= c0/(2*a):
            raise ValueError(f"For function 10, use a frequency above the TE10 cutoff of {c0/(2*a)/1e9:.6g} GHz.")
        amplitude = positive("APERTURE_FIELD_V_M")
        u,v,area = _aperture_nodes(size, wavelength, z)
        area = area * np.cos(pi*u/a)
        info.update(kind="te10",center_m=(cx,cy),size_m=size,field_v_m=amplitude,cutoff_hz=c0/(2*a),
                    label="Rectangular waveguide (TE10)", caption="Open waveguide (TE10)",
                    detail=f"Width {a:g} m · height {b:g} m · peak TE10 amplitude {amplitude:g} V/m")
    elif option == 11:
        cx, cy = pair("APERTURE_CENTER_M")
        radius,focus = positive("DISK_RADIUS_M"), positive("FOCUS_M")
        amplitude = positive("APERTURE_FIELD_V_M")
        u,v,area = _focused_disk_nodes(radius,focus,wavelength,z)
        info.update(kind="focused_disk",center_m=(cx,cy),radius_m=radius,focus_m=focus,
                    field_v_m=amplitude,label="Focused circular aperture",caption="Focused circular aperture",
                    detail=f"Radius {radius:g} m · design focal distance {focus:g} m · amplitude {amplitude:g} V/m")
    else:
        # Quadrature nodes and area weights for a uniformly illuminated rectangular aperture
        cx, cy = pair("APERTURE_CENTER_M")
        size = pair("APERTURE_SIZE_M")
        if min(size) <= 0:
            raise ValueError("Both dimensions in APERTURE_SIZE_M must be positive.")
        amplitude = positive("APERTURE_FIELD_V_M")
        u, v, area = _aperture_nodes(size, wavelength, z)
        info.update(kind="aperture", center_m=(cx, cy), size_m=size, field_v_m=amplitude)

    def field(x, y):
        # The first axis indexes observation points. The other two index array elements or aperture nodes.
        if option == 9:
            return np.sum(feed * np.exp(-1j*kx*(x-cx)),axis=(1,2))
        if option in (8, 10, 11):
            r = np.sqrt((x - cx - u)**2 + (y - cy - v)**2 + z**2)
            kernel = (1 + 1j * beta * r) * np.exp(-1j * beta * r) / r**3
            return amplitude * z / (2 * pi) * np.sum(area * kernel, axis=(1, 2))
        # Project the radiation, induction and quasi-static fields onto y using the exp(+j omega t) convention.
        dx, dy = x - sx, y - sy
        r = np.sqrt(dx**2 + dy**2 + z**2)
        cos2 = (dy / r)**2
        q = 1 / (1j * beta * r)
        projection = (3 * cos2 - 1) * (q + q**2) - (1 - cos2)
        return np.sum(feed * np.exp(-1j * beta * r) * projection / r, axis=(1, 2))

    # Reduce the observation batch size as the number of elements or quadrature nodes increases.
    n_sources = area.size if option in (8, 10, 11) else np.size(feed)
    batch = max(1, 131072 // n_sources)

    def evaluate_xy(x, y):
        """Return the amplitude or complex field at one point or at matching x and y coordinate arrays."""
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (x, y)):
            raise ValueError("x and y must contain finite real coordinates and have the same shape.")
        xx, yy = x.astype(float, copy=False).ravel(), y.astype(float, copy=False).ravel()
        out = np.empty(x.size, dtype=float if value_type == "real" else complex)
        for start in range(0, x.size, batch):
            sl = slice(start, start + batch)
            ey = field(xx[sl, None, None], yy[sl, None, None])
            out[sl] = np.abs(ey) if value_type == "real" else ey
        return out.item() if x.ndim == 0 else out.reshape(x.shape)

    return evaluate_xy, info


# Both modes use the same function IDs and coordinate system.

def _benchmark_reader(grid, number, value_type, settings):
    """Normalize physical coordinates and evaluate functions 2–5 only at the requested locations."""
    cfg = dict(DEFAULT_ANTENNA)
    if settings is not None:
        unknown = set(settings).difference(cfg)
        if unknown:
            raise ValueError("Unknown settings " + ", ".join(sorted(map(str, unknown))))
        cfg.update(settings)
    shift = np.asarray(cfg["TEST_SHIFT_XY"])
    if shift.shape != (2,) or shift.dtype.kind not in "iuf" or not np.isfinite(shift).all():
        raise ValueError("TEST_SHIFT_XY requires two finite real numbers.")
    scale = cfg["DEFECT_SCALE"]
    if (not isinstance(scale, (int, float, np.integer, np.floating))
            or isinstance(scale, bool) or not np.isfinite(scale) or scale <= 0):
        raise ValueError("DEFECT_SCALE must be positive.")

    def read_xy(x, y):
        x, y = np.broadcast_arrays(x, y)
        if any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (x, y)):
            raise ValueError("x and y must be finite real coordinates.")
        u, v = grid.to_unit(x, y)
        u, v = u - shift[0], v - shift[1]
        tau = 2 * np.pi
        def bump(cx, cy, width):
            return np.exp(-0.5 * (((u-cx)/width)**2 + ((v-cy)/width)**2))

        if number == 2:
            # A thin diagonal crack with tapered ends, two distinct pinholes and a smooth background
            along = 0.8*(u-.48) + 0.6*(v-.48)
            across = -0.6*(u-.48) + 0.8*(v-.48)
            crack = np.exp(-.5*(across/(.0065*scale))**2 - (along/.38)**12)
            spots = .9*bump(.235,.722,.013*scale) + bump(.753,.256,.007*scale)
            amp = .68 + .11*np.sin(tau*u)*np.cos(tau*v) - .46*crack - .47*spots
            phase = tau*(.45*u-.24*v) + 1.5*crack - 1.2*spots
        elif number == 3:
            # The local chirp has an instantaneous x frequency of 3 + 20 u cycles per span.
            win = np.exp(-((u-.5)/.48)**8 - ((v-.5)/.235)**4)
            arg = tau*(3*u + 10*u*u + 3*v + 2*(v-.5)**2)
            amp = .50 + .09*np.cos(tau*v) + .36*win*np.cos(arg)
            phase = tau*(.6*v-.15*u) + 1.25*win*np.sin(arg)
        elif number == 4:
            # Opposite phase windings with complex values that vanish exactly at both cores
            a = (u-.3125) + 1j*(v-.4375)
            b = (u-.6875) - 1j*(v-.5625)
            z = (.78 + .12*np.sin(tau*v)) * np.exp(1j*tau*(.7*u-.2*v))
            for w in (a, b):
                z = z * w / np.sqrt(np.abs(w)**2 + .061**2)
            value = np.abs(z) if value_type == "real" else z
            return value.item() if value.ndim == 0 else value
        else:
            # Equal-contrast peaks and depressions of different sizes test whether small defects go undetected.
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
    1: 'Synthetic signal',
    2: 'Diagonal crack and pinholes',
    3: 'Localized spatial chirp',
    4: 'Phase vortex pair',
    5: 'Multiscale defects',
    6: 'Planar antenna array',
    7: 'Single dipole antenna',
    8: 'Rectangular aperture antenna',
    9: 'Two-plane-wave interference',
    10: 'Rectangular waveguide (TE10)',
    11: 'Focused circular aperture',
    12: 'Planar array with feed errors',
    13: 'User-defined function',
}
BUILTIN_OPTIONS = (1, 2, 3, 4, 5)
SCAN_MODES = {1: "Validation", 2: "Measurement only"}


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


from collections.abc import Mapping


def selected_options(option, functions=None):
    """Use 'all' for all registered IDs or 0 for the original built-in functions 1 through 5."""
    functions = {} if functions is None else functions
    if not isinstance(functions, Mapping) or any(not _integer(n) or n < 1 for n in functions):
        raise ValueError("Each key in FUNCTIONS must be a positive integer ID.")
    available = set(FUNCTION_NAMES).union(functions)
    if isinstance(option, str) and option.strip().lower() == "all":
        return tuple(sorted(map(int, available)))
    if _integer(option) and option == 0:
        return BUILTIN_OPTIONS
    items = option if isinstance(option, (tuple, list)) else [option]
    if not items or any(not _integer(n) or n not in available for n in items):
        raise ValueError(f"Set OPTION to an ID from {sorted(available)}, a list of IDs, 0 or 'all'.")
    if len(set(items)) != len(items):
        raise ValueError("OPTION contains duplicate function IDs.")
    return tuple(map(int, items))


def _cached_measure(measure):
    """Cache readings by coordinate for a single function ID within one run."""
    cache = {}
    def get(x, y):
        if (x, y) not in cache:
            cache[x, y] = measure(x, y)
            get._scan_reads.append((x, y))
        return cache[x, y]
    get._scan_reads = []
    return get


def _plan_sources(scan_mode, option, function_modes, functions, grid, value_type,
                  settings, custom_function, device_function, *, raster_scan=False):
    """Check IDs, modes, measurement callbacks and ground truth functions before taking any readings."""
    def measurement_reader(function, number):
        source = function if raster_scan else _cached_measure(function)
        return _custom_reader(source, value_type, number)

    if not _integer(scan_mode) or scan_mode not in (0, 1, 2):
        raise ValueError("Set SCAN_MODE to 0 (both), 1 (validation) or 2 (measurement only).")
    if value_type not in MODES:
        raise ValueError('Set VALUE_TYPE to "real" or "complex".')
    functions = {} if functions is None else functions
    modes = {} if function_modes is None else function_modes
    options = selected_options(option, functions)
    if not isinstance(modes, Mapping):
        raise ValueError("Set FUNCTION_MODES to a dictionary of the form {function_id: mode}.")
    for n, mode in modes.items():
        if not _integer(n) or (n not in FUNCTION_NAMES and n not in functions):
            raise ValueError(f"FUNCTION_MODES contains an unregistered function ID {n!r}.")
        if not _integer(mode) or mode not in (0, 1, 2):
            raise ValueError(f"Choose mode 0, 1 or 2 for function {n}.")
    if device_function is not None:
        if options != (13,) or modes.get(13, scan_mode) != 2 or 13 in functions:
            raise ValueError("DEVICE_FUNCTION requires function 13 alone in measurement-only mode. Use FUNCTIONS for multiple sources.")
        if not callable(device_function):
            raise TypeError("Assign a callable measurement function to DEVICE_FUNCTION.")
        functions = {**functions, 13: {"name":"Measurement device", "measure":device_function}}
    if custom_function is None:
        custom_function = lambda x, y: example_function(x, y, value_type)
    plans = {2: {}, 1: {}}
    for n in options:
        requested = int(modes.get(n, scan_mode))
        name = FUNCTION_NAMES.get(n, f"User-defined function {n}")
        antenna = truth_reader = None
        has_reference = True
        if n not in functions:
            reader, antenna = make_reader(grid[n] if isinstance(grid,dict) else grid, n, value_type, settings=settings,
                                          custom_function=custom_function)
            if n == 13 and requested != 1:
                # Avoid repeated calls to function 13 in measurement-only mode.
                pure_reader = measurement_reader(custom_function, n)
            else:
                pure_reader = reader
        else:
            entry = functions[n]
            name = f"User-defined function {n}"
            if callable(entry):
                # A simulated function can be evaluated on the entire grid.
                reader = _custom_reader(entry, value_type, n)
                pure_reader = measurement_reader(entry, n)
            else:
                if not isinstance(entry, Mapping) or set(entry) - {"measure", "truth", "name"}:
                    raise ValueError(f"Register function {n} as a callable or a mapping with measure and optional truth and name entries.")
                name = entry.get("name", name)
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"The name of function {n} must be a nonempty string.")
                measure = entry.get("measure")
                if not callable(measure):
                    raise ValueError(f"Assign a measurement callback to the measure entry for function {n}.")
                # Keep validation references out of the instrument reading cache.
                reader = pure_reader = measurement_reader(measure, n)
                reference = entry.get("truth")
                has_reference = reference is not None
                if requested != 2 and has_reference and (not raster_scan or reference is not measure):
                    truth_reader = _custom_reader(reference, value_type, n, role="ground truth")
        if requested == 1 and not has_reference:
            raise ValueError(f"Function {n} lacks ground truth. Supply a truth callback or choose mode 2.")
        if requested in (0, 2):
            plans[2][n] = (pure_reader, antenna, name, None)
        if requested in (0, 1) and has_reference:
            plans[1][n] = (reader, antenna, name, truth_reader)
    return {m: entries for m, entries in plans.items() if entries}


def _custom_reader(function, value_type, number=13, role="measurement"):
    """Call the user function once per physical coordinate pair without a preliminary type check."""
    if not callable(function):
        raise ValueError(f"Function {number} requires a callable {role} function.")

    def evaluate_xy(x, y):
        x, y = np.broadcast_arrays(x, y)
        out = np.empty(x.shape, dtype=complex if value_type == "complex" else float)
        for i, (xi, yi) in enumerate(zip(x.flat, y.flat)):
            try:
                value = np.asarray(function(float(xi), float(yi)))
                if value.ndim or value.dtype.kind not in "iufc" or not np.isfinite(value):
                    raise ValueError("Return a single finite number.")
                if np.iscomplexobj(value) != (value_type == "complex"):
                    raise ValueError(f"The measured value does not match the requested type {value_type}.")
                out.flat[i] = value.item()
            except Exception as exc:
                raise RuntimeError(f"Function {number} failed during {role} at (x={xi}, y={yi}). {exc}") from exc
        return out.item() if out.ndim == 0 else out
    evaluate_xy._scan_reads = getattr(function, "_scan_reads", None)
    return evaluate_xy


def make_reader(grid, option, value_type, *, settings=None, custom_function=None):
    """Prepare the selected function and antenna metadata without reading any observation points."""
    if not _integer(option) or option not in FUNCTION_NAMES:
        raise ValueError("Select a single measurement function ID from 1 to 13.")
    if value_type not in MODES:
        raise ValueError('Set VALUE_TYPE to "real" or "complex".')
    if option == 1:
        def synthetic(x, y):
            # Preserve the original indices at grid points and retain fractional coordinates between them.
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            row, col = grid.indices(x, y)
            row = np.where(y == grid.y[row], row, (y - grid.y[0]) / grid.dy)
            col = np.where(x == grid.x[col], col, (x - grid.x[0]) / grid.dx)
            value = synthetic_samples(grid, row, col, mode=value_type)
            return value.item() if value.ndim == 0 else value
        return synthetic, None
    if option == 13:
        return _custom_reader(custom_function, value_type), None
    if option in (2, 3, 4, 5):
        return _benchmark_reader(grid, option, value_type, settings)
    return make_antenna(option, value_type, settings)


def antenna_settings():
    return {key: globals()[key] for key in DEFAULT_ANTENNA}


def read_one(x, y, option=None):
    """Read the signal directly at a single selected point."""
    numbers = selected_options(OPTION if option is None else option, FUNCTIONS)
    if len(numbers) != 1:
        raise ValueError("Specify a single ID, e.g. read_one(x, y, option=3).")
    if DEVICE_FUNCTION is not None and selected_options(OPTION, FUNCTIONS) != (13,):
        raise ValueError("Use DEVICE_FUNCTION only for function 13 alone in measurement-only mode.")
    n = numbers[0]
    plans = _plan_sources(SCAN_MODE, n, FUNCTION_MODES, FUNCTIONS,
                          input_grid(n, VALUE_TYPE, GRID_SHAPE), VALUE_TYPE,
                          antenna_settings(), CUSTOM_FUNCTION, DEVICE_FUNCTION)
    reader = next(iter(plans.values()))[n][0]
    return reader(x, y)


class RegressionCoordinates:
    """Use one fitted coordinate transform for training and prediction, in (row, column) order."""

    def __init__(self, grid, train):
        self.grid = grid
        self.method = grid.regression_scaling
        lengths = np.asarray(grid.lengths[::-1])
        self.shift = np.zeros(2)
        if self.method == "standard":
            offsets = grid.offsets(train)
            self.shift = offsets.mean(axis=0)
            scale = offsets.std(axis=0)
            constant = np.ptp(offsets, axis=0) == 0
            self.shift[constant] = offsets[0, constant]
            scale[constant] = 1.
        elif self.method == "isotropic":
            scale = np.full(2, lengths.max())
        else:
            scale = lengths
        self.scale = scale
        self.unit_square = self.method == "minmax" or (self.method == "isotropic" and lengths[0] == lengths[1])
        self.low = -self.shift / scale
        self.high = (lengths - self.shift) / scale
        self.step = np.array([grid.dy, grid.dx]) / scale

    def transform(self, rc):
        if self.unit_square:
            return self.grid.unit_rc(rc)
        return (self.grid.offsets(rc) - self.shift) / self.scale

    def transform_xy(self, xy):
        """Map physical (x, y) positions to regression coordinates in the same axis order."""
        origin = (self.grid.x[0], self.grid.y[0])
        return (np.asarray(xy, dtype=float) - origin - self.shift[::-1]) / self.scale[::-1]

    def inverse_xy(self, features_xy):
        """Map regression coordinates in (x, y) order back to physical positions."""
        origin = (self.grid.x[0], self.grid.y[0])
        return np.asarray(features_xy, dtype=float) * self.scale[::-1] + self.shift[::-1] + origin


class FastKNNEnsemble:
    """
    A KNN regression ensemble with different neighbor counts, distance exponents and bootstrap fractions.
    Call fit() after adding measurements at each stage to retrain the entire ensemble.
    Use predict_full_map() to estimate the mean (mu) and variance (var) across the full 2D grid.
    """

    def __init__(self, random_seed: int = 42, *, grid=None, spacing=(1.0, 1.0)):
        dx, dy = spacing
        if not all(np.isfinite(d) and d > 0 for d in (dx, dy)):
            raise ValueError("KNN grid spacings dx and dy must be positive.")
        self.grid = grid
        self._step_yx = np.array([dy, dx])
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
        coords = np.asarray(coords, dtype=float)
        if self.grid is not None:
            self.distance_tree = cKDTree(self.grid.offsets(coords))
            self.features = RegressionCoordinates(self.grid, coords)
            coords = self.features.transform(coords)
        else:
            coords = coords * self._step_yx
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
        rc = np.asarray(query_coords, dtype=float)
        query_coords = self.features.transform(rc) if self.grid is not None else rc * self._step_yx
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

            # Distance ratios keep weights independent of units. Only zero distance counts as an exact match.
            weights = np.divide(dists[:, :1], dists, out=np.ones_like(dists), where=dists > 0)
            weights **= m["power"]
            weights /= np.sum(weights, axis=1, keepdims=True)
            neighbor_vals = m["values"][idxs]
            preds[m_idx] = np.sum(weights * neighbor_vals, axis=1)

        mu = np.mean(preds, axis=0)
        var = np.var(preds, axis=0)
        if self.grid is not None:
            # The legacy acquisition policy needs physical distance, independent of the regression metric.
            min_dist_global = self.distance_tree.query(self.grid.offsets(rc), k=1)[0]
        if return_members:
            return mu, var, min_dist_global, preds
        return mu, var, min_dist_global

    def predict_full_map(self, shape: tuple, *, return_members=False):
        # Bound temporary neighbour arrays even for wide, densely sampled scan windows.
        ny, nx = shape
        size = ny * nx
        dtype = np.result_type(self.models[0]["values"].dtype, np.float64)
        mu, var, distance = np.empty(size, dtype=dtype), np.empty(size), np.empty(size)
        if return_members:
            members = np.empty((len(self.models), size), dtype=dtype)
        for start in range(0, size, 32768):
            end = min(start + 32768, size)
            rc = np.column_stack(np.divmod(np.arange(start, end), nx))
            result = self.predict_points(rc, return_members=return_members)
            mu[start:end], var[start:end], distance[start:end] = result[:3]
            if return_members:
                members[:, start:end] = result[3]
        maps = mu.reshape(shape), var.reshape(shape), distance.reshape(shape)
        if return_members:
            return (*maps, members.reshape(-1, ny, nx))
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

    # Correct the fourth derivative for spacing. Percentile normalization below cancels the common scale.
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
    """Use the root mean square of the two grid spacings as the representative step length."""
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

    # Pass complex data directly to the filters and FFT. Compute scores from magnitude and energy.
    d4_score = compute_4th_derivative_score(mu_map, sigma_smooth=sigma_s, spacing=spacing)
    fft_score = compute_local_fft_hf_score(mu_map, window_size=fft_win, stride=max(4, fft_win // 4),
                                          spacing=spacing)
    complexity_map = alpha * d4_score + (1.0 - alpha) * fft_score

    curr_stride = max(1, base_stride // (2 ** (stage - 1)))
    fine_stride = max(1, curr_stride // 2)

    candidate_mask = np.zeros((H, W), dtype=bool)

    # (A) Skip low-complexity regions on the current stage grid.
    keep_quantile = min(0.80, 0.30 + 0.08 * (stage - 2))
    stage_grid = np.zeros((H, W), dtype=bool)
    stage_grid[::curr_stride, ::curr_stride] = True
    thresh_stage = np.quantile(complexity_map[stage_grid], keep_quantile)
    candidate_mask |= stage_grid & (complexity_map >= thresh_stage)

    # (B) Use fine_stride one stage early in the top 12% of regions by complexity.
    if fine_stride < curr_stride:
        fine_grid = np.zeros((H, W), dtype=bool)
        fine_grid[::fine_stride, ::fine_stride] = True
        thresh_fine = np.quantile(complexity_map, 0.88)
        candidate_mask |= fine_grid & (complexity_map >= thresh_fine)

    adaptive_grid_candidates = candidate_mask & (~measured_mask)

    # (C) Apply the variance threshold with a correction for excessive KNN smoothing.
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


# Fit the reference phase using only the initial complex measurements and their coordinates.
PHASE_NAMES = {0: "No correction", 1: "Plane wave", 2: "Spherical wave", 3: "Quadratic", 4: "Automatic"}


def check_phase_option(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value not in PHASE_NAMES:
        raise ValueError("PHASE_CORRECTION must be an integer from 0 to 4.")
    return int(value)


def _phase_uv(grid, coords):
    # Fractional indices let us apply the same reference phase on the separate k=10 grid.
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
    """Fit phase differences between adjacent training points. KNN handles the common phase offset."""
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
    # Wrap phase differences across the discontinuity at ±π.
    design = uv if kind == 1 else _phase_poly(*uv.T)
    diff = design[j] - design[i]
    coef, _, rank, _ = np.linalg.lstsq(diff * weight[:, None], delta * weight, rcond=None)
    if rank < design.shape[1]:
        return None
    if kind != 2:
        return coef.tolist()

    # Initialize the sphere center from quadratic curvature, then fit the center, depth and signed wavenumber together.
    hessian = np.array([[2*coef[2], coef[3]], [coef[3], 2*coef[4]]])
    center = np.clip(-np.linalg.pinv(hessian) @ coef[:2], -1., 1.)
    curvature = coef[2] + coef[4]
    if abs(curvature) < 1e-9:
        return None
    def residual(params):
        phase = _phase_angle(2, params, uv)
        return weight * (phase[j] - phase[i] - delta)

    # Normalize all lengths by the longer side of the scan area.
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
    """Pair horizontal and vertical neighbors on the regular initial grid."""
    rows, ri = np.unique(coords[:, 0], return_inverse=True)
    cols, ci = np.unique(coords[:, 1], return_inverse=True)
    ids = np.full((len(rows), len(cols)), -1, dtype=int)
    ids[ri.ravel(), ci.ravel()] = np.arange(len(coords))
    links = np.column_stack((np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()],
                             np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]))
    return links[(links >= 0).all(axis=1)]


def _fit_subset(kind, uv, values, links, train):
    # Build the training subset first so all neighbor indices refer to that subset.
    loc = np.full(len(values), -1, dtype=int)
    loc[train] = np.arange(len(train))
    pairs = loc[links]
    pairs = pairs[(pairs >= 0).all(axis=1)]
    return _fit_phase(kind, uv[train], values[train], pairs)


def _phase_cv_score(kind, grid, coords, uv, values, links, folds):
    """Refit the phase reference and regressor on each training fold and score predictions in the original complex field."""
    error = np.empty(len(coords), dtype=float)
    for valid in folds:
        train = np.setdiff1d(np.arange(len(coords)), valid)
        params = _fit_subset(kind, uv, values, links, train)
        if params is None:
            return None
        wave = np.exp(1j * _phase_angle(kind, params, uv))
        knn = FastKNNEnsemble(random_seed=2026, grid=grid)
        knn.fit(coords[train], values[train]*wave[train].conj(), stage=1)
        pred = knn.predict_points(coords[valid])[0] * wave[valid]
        error[valid] = np.abs(pred - values[valid])
    score = np.sqrt(np.mean(error**2))
    return float(score) if np.isfinite(score) else None


def choose_phase(grid, coords, values, requested):
    """Choose once at stage 1 using only the initial samples, without ground truth or later measurements."""
    n = len(coords)
    info = dict(requested=requested, selected=0, n_initial=n, cv_rmse={},
                n_folds=0, parameters=[], note="", unavailable=[])
    if not requested or not np.iscomplexobj(values):
        info["note"] = "Real signals do not require phase correction." if requested else "Phase correction is disabled."
        return info
    if n < 12 or min(len(np.unique(a)) for a in coords.T) < 2:
        info["note"] = "Phase correction skipped because there are too few initial samples or too little coverage along one axis."
        return info
    if np.all(values == values[0]):
        info["note"] = "Phase correction skipped because the initial values are constant."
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
            info["note"] = "Phase correction skipped because the validation baseline is unavailable."
            return info
        lowest = min(scores.values())
        tol = np.finfo(float).eps * 32 * float(np.abs(values).max())
        selected = next(k for k in scores if scores[k] <= lowest + tol)
        info["note"] = "Selected the lowest complex RMSE in five-fold cross-validation on the initial samples."
    else:
        info["note"] = "Fitted the requested phase model to the initial samples."
    params = _fit_phase(selected, uv, values, links)
    if params is None:
        info["note"] = "Phase correction skipped because the initial samples could not determine the reference phase."
        return info
    info.update(selected=selected, parameters=params)
    return info


class PhaseKNNEnsemble(FastKNNEnsemble):
    """Fit phase-corrected values. Restore the original phase for predictions and all saved data."""
    def __init__(self, grid, info):
        super().__init__(random_seed=2026, grid=grid)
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
        # Multiplying every prediction at a location by the same unit phasor preserves the ensemble variance.
        out = mean * wave, var, dist
        return (*out, members * wave[None, :]) if return_members else out

    def predict_full_map(self, shape, *, return_members=False):
        maps = super().predict_full_map(shape, return_members=return_members)
        rc = np.indices(shape).reshape(2, -1).T
        self.kernel_mean = maps[0] * self.reference(rc).reshape(shape).conj()
        return maps


# Regression models and the Gaussian RBF ensemble
MODEL_NAMES = {1: "Multi-KNN", 2: "Multi-RBF"}
# (length scale relative to the initial grid spacing, regularization coefficient)
RBF_CONFIGS = ((0.70, 1e-5), (0.85, 1e-6), (1.00, 1e-5),
               (1.12, 1e-4), (1.25, 1e-3))


def check_regressor(choice, allow_both=False):
    ids = (0, 1, 2) if allow_both else (1, 2)
    if isinstance(choice, bool) or not isinstance(choice, (int, np.integer)) or choice not in ids:
        raise ValueError(f"REGRESSION_MODEL must be an integer in {ids}.")
    return int(choice)


def rbf_settings(configs=None):
    raw = np.asarray(RBF_CONFIGS if configs is None else configs, dtype=float)
    if (raw.ndim != 2 or raw.shape[1] != 2 or not np.isfinite(raw).all()
            or np.any(raw <= 0.) or len(np.unique(raw, axis=0)) < 2):
        raise ValueError("RBF requires at least two distinct pairs of positive, finite values (length scale, regularization coefficient).")
    return tuple((float(h), float(r)) for h, r in raw)


class MultiRBFEnsemble:
    """Fit real or complex Gaussian kernels to irregular samples and predict on a grid with axis-wise matrix products."""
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

    def _wave(self, rc):
        uv = _phase_uv(self.grid, rc)
        return np.exp(1j*_phase_angle(self.info["selected"], self.info["parameters"], uv))

    def _boxes(self, idx, lo, hi):
        # Recursively split the domain into overlapping regions to limit the size of dense matrices.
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
        self.features = RegressionCoordinates(self.grid, coords)
        self.coords = self.features.transform(coords)
        self.width = (self.stride / min(self.grid.intervals) if self.features.unit_square
                      else self.stride * max(self.features.step))
        self.n_samples = len(coords)
        self.tree = cKDTree(self.grid.offsets(coords))
        values = np.asarray(values)
        data = values*self._wave(coords).conj() if self.info["selected"] else values
        self.dtype = np.result_type(data.dtype, np.float64)
        self.patches = []
        for idx,lo,hi in self._boxes(np.arange(len(coords)),self.features.low,self.features.high):
            pts = self.coords[idx]
            rr, ir = np.unique(pts[:,0], return_inverse=True)
            cc, ic = np.unique(pts[:,1], return_inverse=True)
            width = self.width
            # Reuse the same measurement locations and initial phase at every scale.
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
        if lo[j]>self.features.low[j]:
            w *= np.clip((q-lo[j])/fade,0.,1.)
        if hi[j]<self.features.high[j]:
            w *= np.clip((hi[j]-q)/fade,0.,1.)
        return w

    def _axes(self, rows, cols):
        """Evaluate the same Gaussian sum with matrix products for queries on a grid."""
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
        q = self.features.transform(query_coords)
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
        members = self._field(pred/total,query_coords)
        dist = self.tree.query(self.grid.offsets(query_coords),k=1)[0]
        out = members.mean(0),members.var(0),dist
        return (*out,members) if return_members else out

    def predict_grid(self, shape, *, full=False, return_members=False):
        rows,cols = (np.linspace(lo,hi,n) for lo,hi,n in zip(self.features.low,self.features.high,shape))
        members = self._axes(rows,cols)
        rc_axes = (np.linspace(0., 1., n) for n in shape)
        coords = np.stack(np.meshgrid(*rc_axes,indexing="ij"),axis=-1).reshape(-1,2)
        if full:
            self.kernel_mean = members.mean(0)
        coords *= self.grid.intervals
        members = self._field(members,coords)
        if not full:
            return members.mean(0)
        distance = self.tree.query(self.grid.offsets(coords),k=1)[0].reshape(shape)
        out = members.mean(0),members.var(0),distance
        return (*out,members) if return_members else out

    def predict_full_map(self, shape, *, return_members=False):
        return self.predict_grid(shape,full=True,return_members=return_members)


# Calibrate the variance threshold using stage 1 measurements.
def check_threshold(value, cost=2., guard=3.):
    def finite(x):
        return (not isinstance(x, bool) and isinstance(x, (int, float, np.integer, np.floating))
                and np.isfinite(x))
    if not finite(cost) or cost <= 0 or not finite(guard) or guard < 0:
        raise ValueError("THRESHOLD_COST must be positive and ROUGHNESS_GUARD must be nonnegative. Both must be finite.")
    if isinstance(value, str) and value == "auto":
        return value
    if not finite(value) or value < 0:
        raise ValueError('VAR_THRESHOLD must be "auto" or a finite nonnegative number.')
    return float(value)


def _new_ensemble(grid, phase, model_id, stride, rbf_configs):
    if model_id == 2:
        return MultiRBFEnsemble(grid, phase, stride, rbf_configs)
    if phase["selected"]:
        return PhaseKNNEnsemble(grid, phase)
    return FastKNNEnsemble(random_seed=2026, grid=grid)


def _validation_loss(values, predicted):
    """Normalize the squared errors of each valid component to sum to one. Exclude phase at zero amplitude."""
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
        # Avoid giving large weights to channels whose errors are at numerical precision.
        if rmse > 1e-10*(1. if channel == "phase" else scale):
            parts.append(power/power.sum())
    return (np.mean(parts,axis=0) if parts else None), scores


def _best_variance_split(v, loss, cost):
    """Maximize the captured error fraction minus cost times the selected fraction. Keep equal variances together."""
    order = np.argsort(-v, kind="stable")
    sorted_v = v[order]
    cut = np.flatnonzero(np.r_[sorted_v[1:] != sorted_v[:-1], True])
    frac = np.r_[0., (cut+1)/len(v)]
    captured = np.r_[0., np.cumsum(loss[order])[cut]]
    gain = captured-cost*frac
    # Break ties at the earliest split to measure fewer points.
    pos = int(np.flatnonzero(gain >= gain.max()-1e-12)[0])
    return (float(frac[pos]), float(captured[pos]), float(gain[pos]),
            float(sorted_v[cut[pos-1]]) if pos else None)


def _initial_roughness(grid, coords, values, phase):
    """Return the median absolute mixed fourth difference after energy normalization along both axes."""
    axes = tuple(len(np.unique(c)) for c in coords.T)
    if min(axes)<5:
        return 0.
    if phase["selected"]:
        angle = _phase_angle(phase["selected"],phase["parameters"],_phase_uv(grid,coords))
        values = values*np.exp(-1j*angle)
    # The initial grid is in row-major order. The product of the L2 norms of [1,-4,6,-4,1] along both axes is 70.
    d = np.diff(np.diff(values.reshape(axes), n=4, axis=0),n=4,axis=1)/70.
    return float(np.median(np.abs(d)))


def calibrate_threshold(grid, coords, values, variance_map, phase, model_id, stride, rbf_configs,
                        requested, *, cost=2., guard=3.):
    """Use only initial coordinates, observations and their predicted variances. No measurement callback is needed."""
    n = len(coords)
    auto = requested == "auto"
    info = dict(mode="auto" if auto else "fixed", n_initial=n, n_folds=0, threshold=None,
                model=MODEL_NAMES[model_id], cost=float(cost) if auto else None,
                guard=float(guard) if auto else None, cv_rmse={}, cv_fraction=None,
                captured_loss=None, cv_gain=None, cv_cutoff=None, mapped_variance=None,
                roughness_variance=None, n_midpoints=0, fallback=False, note="")
    if not auto:
        info.update(threshold=float(requested), note="Using the specified variance threshold.")
        return info
    # Use virtual midpoints to estimate the variance scale without taking any measurements.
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
        return finish(0., "The initial scan already covered the entire grid.", True)
    if np.all(values==values[0]):
        return finish(0., "Initial values are constant. Using a small positive threshold at the scale of numerical error.", True)
    if n < 12 or min(map(len,axes)) < 2:
        return finish(np.median(mid), "Too few initial samples. Using the median midpoint variance.", True)
    if not np.isfinite(mid).all():
        raise ValueError("The initial model returned a nonfinite predicted variance at a midpoint.")
    # Exclude each validation fold from phase model selection, parameter estimation and ensemble fitting.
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
        raise ValueError("Threshold cross-validation produced a nonfinite prediction or variance.")
    loss, scores = _validation_loss(values,predicted)
    info.update(n_folds=len(folds), cv_rmse=scores, fold_phases=phase_folds)
    if loss is None or np.ptp(v)<=eps:
        return finish(mid.max(), "Validation errors or variance differences are negligible. Using the maximum midpoint variance.", True)
    fraction, captured, gain, raw = _best_variance_split(v,loss,cost)
    info.update(cv_fraction=fraction, captured_loss=captured, cv_gain=gain, cv_cutoff=raw)
    # Use quantiles to match the variance scale of held-out predictions to that of the full initial fit.
    mapped = float(np.quantile(mid,1.-fraction))
    if fraction == 0.:
        return finish(mapped, "No gain in cross-validation. Using the maximum midpoint variance.", True)
    return finish(mapped, "Ranked variances by cross-validation on the initial samples and mapped the cutoff to the midpoint variance scale.")


# Keep the initial threshold fixed or update it from each stage's errors.
POLICY_NAMES = {1: "Fixed", 2: "Dynamic"}


def check_policy(policy, rate=.5, target=1., *, allow_both=False):
    choices = (0,1,2) if allow_both else (1,2)
    if (isinstance(policy,bool) or not isinstance(policy,(int,np.integer))
            or policy not in choices):
        raise ValueError(f"THRESHOLD_POLICY must be one of {choices}.")
    for name,x in (("DYNAMIC_RATE",rate),("TARGET_RATIO",target)):
        if (isinstance(x,bool) or not isinstance(x,(int,float,np.integer,np.floating))
                or not np.isfinite(x) or x <= 0):
            raise ValueError(f"{name} must be a positive finite number.")
    if rate>1:
        raise ValueError("DYNAMIC_RATE must be at most 1.")
    return int(policy)


def _error_reference(calibration, initial, target):
    """Use the initial cross-validation errors or the square root of the variance threshold if calibration was skipped."""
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
    """Use only the current stage's errors to set the threshold for the next stage."""
    ratios = [errors[k]/v for k,v in reference.items() if k in errors and v>0]
    if not count or not ratios or current<=0:
        return current, None
    ratio = float(np.linalg.norm(ratios)/np.sqrt(len(ratios)))
    # Dampen updates for small samples and enforce the initial roughness floor and cumulative limits.
    eta = rate*count/(count+32.)
    factor = float(np.clip(np.exp(-2.*eta*np.log(np.clip(ratio,0.5,2.))),0.5,2.))
    initial = calibration["threshold"]
    lower = max(initial/4.,calibration["roughness_variance"] or 0.)
    return float(np.clip(current*factor,lower,4.*initial)), ratio


def _feedback(stage,coords,values,previous_mean,threshold,calibration,reference,
              policy,rate,center_check,stride,shape):
    """Score the mean before refitting. Track errors for all new points and the feedback subset separately."""
    out = dict(prior_rmse={}, feedback_rmse={}, feedback_n=0, feedback_source="none",
               error_ratio=None, next_threshold=threshold)
    if stage==1 or not len(coords):
        return out
    predicted = previous_mean[tuple(coords.T)]
    errors = _validation_loss(values,predicted)[1]
    out.update(prior_rmse=errors, feedback_rmse=errors,feedback_n=len(coords),feedback_source="new")
    if stage==2 and center_check and stride>1:
        # Include centers already selected for high variance and exclude incomplete edge cells.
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


CENTER_NAMES = {1:"Batch", 2:"Adaptive"}


def check_centers(mode, fraction, tune, *, both=False):
    valid = (0,1,2) if both else (1,2)
    if isinstance(mode,bool) or not isinstance(mode,(int,np.integer)) or mode not in valid:
        raise ValueError(f"CENTER_MODE must be one of {valid}.")
    if (isinstance(fraction,bool) or not isinstance(fraction,(int,float,np.integer,np.floating))
            or not 0 < fraction <= 1):
        raise ValueError("PILOT_FRACTION must be greater than 0 and at most 1.")
    if not isinstance(tune,bool):
        raise ValueError("RBF_PILOT_TUNING must be True or False.")


def _pilot_indices(ny,nx,fraction):
    """Alternate the preferred position across 2×2 blocks, including partial blocks at the edges."""
    i,j = np.indices((ny,nx)).reshape(2,-1)
    block = (i//2)*((nx+1)//2)+j//2
    priority = 2*((i+j//2)%2) + ((j+i//2)%2)
    order = np.lexsort((priority,block))
    first = np.r_[True,np.diff(block[order])!=0]
    layer = np.arange(len(order))-np.maximum.accumulate(np.where(first,np.arange(len(order)),0))
    # Spread samples across the domain when selecting only part of a layer of blocks.
    rng = np.random.default_rng(2026)
    pick = np.lexsort((rng.permutation(len(order)),layer))
    return np.sort(order[pick[:int(np.ceil(fraction*len(order)))]])


def _pilot_bank(grid, info, stride, configs, initial, z, pilot, observed, prior):
    """Compare pilot predictions from models fit to initial samples only. Switch only if every valid component has lower pilot RMSE."""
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
    """Recheck noncenter candidates after refitting and select centers by pilot error and variance."""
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
    # Check half of the remaining centers when the pilot error equals the initial cross-validation error.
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


SCAN_ORDER_NAMES = {0: "Original order", 1: "Concentric rings", 2: "Spiral", 3: "Raster"}
SCAN_ORDER_KEYS = ("original", "rings", "spiral", "raster")


def _scan_order_code(value, *, full_grid=False):
    """Resolve numeric or named paths, retaining the original adaptive order as a separate option."""
    if value is None:
        value = 3 if full_grid else 1
    if isinstance(value, str):
        name = value.strip().lower()
        if name in SCAN_ORDER_KEYS:
            value = SCAN_ORDER_KEYS.index(name)
        elif name in ("0", "1", "2", "3"):
            value = int(name)
    if not _integer(value) or value not in SCAN_ORDER_NAMES:
        raise ValueError('Set SCAN_ORDER to 0 ("original"), 1 ("rings"), 2 ("spiral") or 3 ("raster").')
    return 3 if full_grid and value == 0 else int(value)


def _check_route(grid, scan_order, order_scope, scan_center, turn_spacing):
    scan_order = _scan_order_code(scan_order)
    if not isinstance(order_scope, str) or order_scope not in ("all", "centers"):
        raise ValueError('ORDER_SCOPE must be "all" or "centers".')
    if scan_center is None:
        scan_center = (grid.x[0] + grid.lengths[0]/2, grid.y[0] + grid.lengths[1]/2)
    center = np.asarray(scan_center)
    if center.shape != (2,) or center.dtype.kind not in "iuf" or not np.all(np.isfinite(center)):
        raise ValueError("SCAN_CENTER must be None or a pair of finite coordinates (x, y).")
    x, y = map(float, center)
    if not (grid.x[0] <= x <= grid.x[-1] and grid.y[0] <= y <= grid.y[-1]):
        raise ValueError("SCAN_CENTER must lie within the scan area.")
    if turn_spacing is not None:
        step = np.asarray(turn_spacing)
        if step.ndim or step.dtype.kind not in "iuf" or not np.isfinite(step) or float(step) <= 0:
            raise ValueError("TURN_SPACING must be None or a positive finite number.")
        turn_spacing = float(step)
    return scan_order, (x, y), turn_spacing


def _route_indices(grid, coords, order, center, spacing, center_mask=None):
    """Reorder only the selected points. Return the visit order and the actual turn spacing."""
    perm = np.arange(len(coords))
    if order == 0 or len(coords) < 2:
        return perm, None
    slots = perm if center_mask is None else np.flatnonzero(center_mask[tuple(coords.T)])
    if len(slots) < 2:
        return perm, None
    selected = coords if center_mask is None else coords[slots]
    if order == 3:
        # A raster always returns to the leftmost selected column of the next row.
        rows, cols = selected.T
        perm[slots] = slots[np.lexsort((cols, rows))]
        return perm, None
    pts = grid.xy(selected)
    if spacing is None:
        if len(pts) == grid.nx * grid.ny:
            spacing = min(grid.dx, grid.dy)
        else:
            nearest = cKDTree(pts).query(pts, k=2)[0][:, 1]
            spacing = float(np.median(nearest))
    dx, dy = (pts - center).T
    r = np.hypot(dx, dy)
    a = np.mod(np.arctan2(dy, dx) / (2*np.pi), 1.0)
    # With row zero at the top of the plot, angles increase clockwise from the positive x-axis.
    # For the spiral, find the nearest turn satisfying r = spacing * (turn + a).
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scaled = r / spacing
    if not np.isfinite(scaled).all():
        raise ValueError("The route spacing is too small. Check TURN_SPACING and the coordinate units.")
    turn = np.floor(scaled + .5 - (a if order == 2 else 0.))
    # Start nearest the center. Break distance ties by the smallest angle from the positive x-axis.
    nearest = np.min(r)
    eps = 32 * np.finfo(float).eps * max(nearest, min(grid.dx, grid.dy))
    first = np.flatnonzero(r <= nearest + eps)
    start = first[np.argmin(a[first])]
    idx = np.lexsort((pts[:, 0], pts[:, 1], r, a, turn))
    idx = np.r_[start, idx[idx != start]]
    perm[slots] = slots[idx]
    return perm, spacing


def order_grid_points(grid, coords, scan_order=0, *, scan_center=None, turn_spacing=None):
    """Reorder a batch of (row, column) pairs without calling the instrument."""
    scan_order, center, spacing = _check_route(grid, scan_order, "all", scan_center, turn_spacing)
    coords = np.asarray(coords)
    if coords.size == 0 and coords.shape in ((0,), (0, 2)):
        return np.empty((0, 2), dtype=int)
    if (coords.ndim != 2 or coords.shape[1] != 2 or coords.dtype.kind not in "iu"
            or (coords < 0).any() or (coords >= np.asarray(grid.shape)).any()):
        raise ValueError("Supply coords as an array of valid integer (row, column) pairs.")
    if len(np.unique(coords, axis=0)) != len(coords):
        raise ValueError("Measurement coordinates must be unique.")
    indices, _ = _route_indices(grid, coords, scan_order, center, spacing)
    return coords[indices]


def _in_fit_order(values, perm):
    """Convert readings from visit order back to candidate selection order."""
    values = np.asarray(values)
    if values.shape != (len(perm),):
        raise ValueError("Each requested coordinate requires exactly one measurement.")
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


def _plot_dense_route(result):
    """Show every visit index and magnify consecutive moves near the start of the scan."""
    grid, coords, xy = result["grid"], result["coords"], result["coords_xy"]
    visit = np.empty(grid.shape, dtype=int)
    visit[tuple(coords.T)] = np.arange(1, len(coords)+1)
    fig, (ax, detail) = plt.subplots(1, 2, figsize=(12.5, 5.9), constrained_layout=True)
    image = grid.imshow(ax, visit, cmap="viridis")
    fig.colorbar(image, ax=ax, label="Visit number", shrink=.85)
    ax.scatter(*xy[0], s=76, color="#126648", edgecolors="white", clip_on=False, zorder=4)
    ax.scatter(*xy[-1], s=82, color="#CF392B", marker="X", edgecolors="white", clip_on=False, zorder=5)
    length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    ax.set_title(f"Full grid · path length {length:.4g}")

    # A visit outside the detail window breaks the path, even if it returns to the same row.
    window = np.minimum(grid.shape, 13)
    row, col = np.clip(coords[0] - window//2, 0, grid.shape - window)
    ny, nx = window
    indices = np.sort(visit[row:row+ny, col:col+nx], axis=None) - 1
    points = xy[indices]
    edges = np.flatnonzero(np.diff(indices) == 1)
    steps = points[edges+1] - points[edges]
    detail.set(xlim=(grid.x[col]-.6*grid.dx, grid.x[col+nx-1]+.6*grid.dx),
               ylim=(grid.y[row+ny-1]+.6*grid.dy, grid.y[row]-.6*grid.dy),
               aspect="equal", xlabel="x", ylabel="y")
    if len(edges):
        detail.quiver(*points[edges].T, *steps.T, angles="xy", scale_units="xy", scale=1.08,
                      width=.0035, color="#366B85", headwidth=4, headlength=5)
    detail.scatter(*points.T, c="#19324C", s=8, zorder=3)
    detail.scatter(*xy[0], s=76, color="#126648", edgecolors="white", zorder=4)
    detail.set_title(f"Start detail · {ny} × {nx} points")
    fig.suptitle(f"Stage 1 · {result['order_name']} · {len(coords):,} points\nStart = green dot   /   End = red X")
    return fig


def plot_scan_routes(result, stage=1):
    """Show the recorded route and compare paths on the same batches without new measurements."""
    from matplotlib.collections import LineCollection
    full = result.get("raster_scan", False)
    last = 1 if full else len(result["history"])
    if not _integer(stage) or not 1 <= stage <= last:
        raise ValueError(f"Choose a completed stage from 1 to {last} to plot the route.")
    grid = result["grid"]
    scope = result["order_scope"]
    if full:
        if len(result["coords"]) > 4096:
            return _plot_dense_route(result)
        raw = actual = result["coords"]
        groups, n_pilot, cmask = [raw], 0, None
        paths = (3, 1, 2)
    else:
        h = result["history"][stage-1]
        cmask = (_cell_center_mask(grid, result["history"][0]["stride"], result["center_check"])
                 if scope == "centers" else None)
        raw, actual = h["fit_coords"], h["new_coords"]
        n_pilot = h["pilot_count"]
        groups = [part for part in (raw[:n_pilot], raw[n_pilot:]) if len(part)]
        groups.extend(h.get("fmax_groups", []))
        groups = h.get("batches", groups)
        paths = (0, 3, 1, 2)
    fig, axes = plt.subplots(1, len(paths), figsize=(4.5*len(paths), 5.55), constrained_layout=True)
    for ax, code in zip(axes, paths):
        title = SCAN_ORDER_NAMES[code]
        if code == result["scan_order"]:
            coords = actual
        else:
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
                # Draw long moves as dashed lines so repeated jumps along the edge do not resemble a ring.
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


def _scan_ranges(x_range, y_range):
    return (_axis_limits("x", X_RANGE if x_range is None else x_range, None),
            _axis_limits("y", Y_RANGE if y_range is None else y_range, None))


def _axis_count(length, rate):
    """Use a ceiling on intervals, allowing for roundoff near exact integers."""
    intervals = length * rate
    if not np.isfinite(intervals) or intervals <= 0:
        raise ValueError("Check the physical lengths, frequency and sampling rate.")
    closest = round(intervals)
    if closest and abs(intervals - closest) <= 4 * np.spacing(intervals):
        intervals = closest
    return int(np.ceil(intervals)) + 1


def k20_shape(number, mode, x_range=None, y_range=None, *, f_prior=None):
    """Count input nodes (ny, nx) at 40 times the prior frequency, including endpoints."""
    if mode not in MODES:
        raise ValueError("Select a real or complex field.")
    if f_prior is None:
        f_prior = F_PRIOR
    if f_prior is None:
        if number not in K20_SIDES:
            raise ValueError("Supply a prior frequency or an explicit (ny, nx) for this function.")
        rate = K20_SIDES[number][int(mode == "complex")] - 1
    else:
        if (isinstance(f_prior, (bool, np.bool_)) or
                not isinstance(f_prior, (float, int, np.floating, np.integer)) or
                not np.isfinite(f_prior) or f_prior <= 0):
            raise ValueError("F_PRIOR must be a positive finite frequency in cycles per unit.")
        rate = 40 * float(f_prior)
    xr, yr = _scan_ranges(x_range, y_range)
    return tuple(max(3, _axis_count(b-a, rate)) for a,b in (yr,xr))


def input_grid(number, mode, shape="k20", *, x_range=None, y_range=None, f_prior=None,
               regression_scaling=None, raster_scan=False):
    """Build one grid for acquisition, prediction, validation and plotting."""
    xr, yr = _scan_ranges(x_range, y_range)
    if isinstance(shape, str) and shape == "k20":
        shape = k20_shape(number, mode, xr, yr, f_prior=f_prior)
    return ScanGrid(shape, xr, yr, regression_scaling=regression_scaling, raster_scan=raster_scan)


def _relative_error(pred, truth):
    if truth is None or pred is None or not truth.size:
        return None
    norm = np.linalg.norm(truth.ravel())
    return float(np.linalg.norm((pred-truth).ravel()) / norm) if norm else None


STAGE_CHANGE_LABELS = {
    "delta_s_pct": "Field Δₛ (%)",
    "delta_amplitude_pct": "Amplitude Δ (%)",
    "delta_phase_mrad": "Phase RMS (mrad)",
}


def stage_change_columns(mode):
    """Only the signed field is relevant for a real-valued scan."""
    return [(key, label) for key, label in STAGE_CHANGE_LABELS.items()
            if mode == "complex" or key == "delta_s_pct"]


def stage_image_change(previous, current):
    """Compare consecutive stage images on the fixed input grid, without a reference."""
    change = dict.fromkeys(STAGE_CHANGE_LABELS)
    if previous is None:
        return change
    if previous.shape != current.shape:
        raise ValueError("Stage images must share the same input grid.")
    relative = _relative_error(current, previous)
    if relative is None:
        return change
    change["delta_s_pct"] = 100 * relative
    if np.iscomplexobj(current) or np.iscomplexobj(previous):
        before, after = np.abs(previous), np.abs(current)
        change["delta_amplitude_pct"] = 100 * _relative_error(after, before)
        valid = (before > 0) & (after > 0)
        if valid.any():
            phase = np.angle(current * np.conj(previous))
            change["delta_phase_mrad"] = 1000 * float(np.sqrt(np.mean(phase**2, where=valid)))
    return change


def _resolve_detail_analysis(value):
    value = DETAIL_ANALYSIS if value is None else value
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("detail_analysis must be True or False.")
    return bool(value)


def _record_stage(history, record, timing, detail_analysis):
    """Only detailed scans compare images. The controller never reads these diagnostics."""
    if detail_analysis:
        start = perf_counter()
        previous = history[-1]["mu_map"] if history else None
        record.update(stage_image_change(previous, record["mu_map"]))
        timing["image_change"] = timing.get("image_change", 0.) + (perf_counter() - start)
    history.append(record)


def _resolve_budget_control(value):
    value = BUDGET_CONTROL if value is None else value
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("budget_control must be True or False.")
    return bool(value)


def _joint_prior_limit(grid):
    """Return the initial cap as a fraction of the estimated k=10 grid size."""
    return int((1-TARGET_AVOIDANCE) * np.prod(1 + np.ceil(grid.intervals/2)))


def _scan_limit(grid, frequency):
    if not frequency:
        return min(grid.nx*grid.ny, INITIAL_LIMIT + 32)
    total = uniform_grid_stats(frequency, 0, *grid.lengths, k=10)["total"]
    return min(grid.nx*grid.ny, int((1-TARGET_AVOIDANCE)*total))


def _prioritize(coords, count, stats, variance, distance, residual, shape):
    """Take one top candidate per spatial bin before filling the remaining slots."""
    if count >= len(coords):
        return coords
    if count <= 0:
        return coords[:0]
    def scale(field):
        a = field[tuple(coords.T)]
        return a / max(float(a.max()), 1.e-30)
    score = (.30*scale(np.sqrt(np.maximum(variance, 0))) + .20*scale(stats["d4_score"])
             + .20*scale(stats["fft_score"]) + .15*scale(distance) + .15*scale(residual))
    order = np.argsort(-score, kind="stable")
    bins = np.maximum(1, np.rint(np.sqrt(count/np.prod(shape))*np.array(shape)).astype(int))
    cells = coords[order]*bins//shape
    _, first = np.unique(cells[:,0]*bins[1]+cells[:,1],return_index=True)
    rest = np.ones(len(coords),bool)
    rest[first] = False
    return coords[order[np.argsort(rest,kind="stable")[:count]]]


def _coverage(mask, frequency, lengths, room):
    """Reserve a regular subgrid for high-order interpolation, using only available slots."""
    if not frequency:
        return None, None
    intervals = np.minimum((np.array(mask.shape)-1)//2,
                           np.ceil(9*frequency*np.array(lengths[::-1])).astype(int))
    while min(intervals) >= 6:
        axes = tuple(np.rint(np.linspace(0,n-1,i+1)).astype(int)
                     for n,i in zip(mask.shape,intervals))
        free = np.argwhere(~mask[np.ix_(*axes)])
        if len(free) <= room:
            return axes, np.column_stack([a[j] for a,j in zip(axes, free.T)])
        intervals = (intervals*.9).astype(int)
    return None, None


def _nodes(n, count, bend=0.):
    t = np.linspace(0., 1., min(n,count))
    return np.unique(np.rint((n-1)*((1-bend)*t+bend*np.sin(np.pi*t/2)**2)).astype(int))


def _mesh(y, x):
    return np.column_stack((np.repeat(y,len(x)),np.tile(x,len(y))))


def _op(nodes, queries, k):
    from scipy.interpolate import make_interp_spline
    k = min(k,len(nodes)-1)
    return make_interp_spline(nodes,np.eye(len(nodes)),k=k if k%2 else k-1)(queries)


def _stage_cubic_backend(policy, stage):
    """Select the grid transfer and cubic fit for a new acquisition stage."""
    if policy == "hybrid":
        return "RectBivariateSpline" if 4 <= stage <= 6 else "make_interp_spline"
    if policy not in ("make_interp_spline", "RectBivariateSpline"):
        raise ValueError("JOINT_CUBIC must be 'hybrid', 'make_interp_spline' or 'RectBivariateSpline'.")
    return policy


def _tensor_spline(axes, values, degree, cubic_backend):
    """Return an evaluator for Cartesian grids or paired (y, x) queries."""
    if degree == 3 and cubic_backend == "RectBivariateSpline" and min(map(len, axes)) >= 4:
        from scipy.interpolate import RectBivariateSpline

        def fit(part):
            return RectBivariateSpline(*axes, part, kx=3, ky=3, s=0)

        real = fit(values.real)
        imag = fit(values.imag) if np.iscomplexobj(values) else None

        def evaluate_rect(y, x, grid=True):
            result = real(y, x, grid=grid)
            if imag is not None:
                result = result + 1j * imag(y, x, grid=grid)
            return result
        return evaluate_rect

    def evaluate_tensor(y, x, grid=True):
        a, b = [_op(u, q, degree) for u, q in zip(axes, (y, x))]
        return a @ values @ b.T if grid else np.sum((a @ values) * b, axis=1)
    return evaluate_tensor


def _surface(axes, values, degree, power=False, *, cubic_backend="make_interp_spline"):
    """Build a tensor spline in normalized coordinates, also evaluable at off-grid locations."""
    spline = _tensor_spline(axes, values, degree, cubic_backend)

    def evaluate(shape=None, points=None, *, query_axes=None):
        if query_axes is not None:
            y, x = query_axes
        elif shape is not None:
            y,x = [np.linspace(0.,1.,n) for n in shape]
        else:
            y,x = points.T
        z = spline(y, x, grid=points is None)
        return np.sqrt(np.maximum(z,0.)) if power else z
    return evaluate


def _edge_test_axis(nodes):
    """Check between knots, including subpixel positions close to the four corners."""
    step = np.diff(nodes)
    mid = nodes[:-1] + .5*step
    ends = np.unique([0, min(1, len(step)-1), max(0, len(step)-2), len(step)-1])
    extra = nodes[ends, None] + step[ends, None]*np.array([.125, .25, .75, .875])
    return np.unique(np.r_[nodes, mid, extra.ravel()])


def _select_cross_spline(candidates, axes, peak, full_shape=None):
    """Reject boundary ringing before the independent stopping probes are used."""
    ordered = sorted(candidates, key=lambda c: c[0])
    if ordered[0][1] <= 5:
        return ordered[0], ()
    test = tuple(_edge_test_axis(nodes) for nodes in axes)
    edge = [(u < a[min(2, len(a)-1)]) | (u > a[max(0, len(a)-3)]) for u, a in zip(test, axes)]
    border = edge[0][:, None] | edge[1][None, :]
    cubic = {power: trial for _, degree, trial, power in candidates if degree == 3}
    reference = {}
    rejected = []
    for candidate in ordered:
        _, degree, trial, power = candidate
        if degree <= 5:
            return candidate, tuple(rejected)
        if power not in reference:
            reference[power] = cubic[power](query_axes=test)
        pred = trial(query_axes=test)
        gap = abs(pred-reference[power])
        interior = np.max(gap[~border], initial=0.)
        # Require both a substantial amplitude discrepancy and concentration at the edge.
        if (np.isfinite(pred).all() and np.max(abs(pred)) <= 2*peak
                and np.max(gap[border], initial=0.) <= max(.1*peak, 4*interior)
                and (full_shape is None or np.max(abs(trial(full_shape))) <= 2*peak)):
            return candidate, tuple(rejected)
        rejected.append(degree)
    raise RuntimeError("The cross-spline candidates must include a cubic fallback.")


def _line_features(line):
    # Estimate directional bandwidth, curvature concentration and high frequency noise.
    z = line if np.iscomplexobj(line) else line**2
    power = abs(np.fft.fft((z-z.mean())*np.hanning(len(z))))**2
    f = np.arange(len(z)//2+1)
    spectrum = power[f]+power[-f]
    d = abs(np.diff(z,2))
    crest = d.max()/np.sqrt(np.mean(d*d)) if d.max() else 0.
    bandwidth = np.searchsorted(spectrum.cumsum(),.99*spectrum.sum())
    tail = spectrum[int(len(f)*.8):].sum()/max(spectrum.sum(),1.e-30)
    # Use the same measured profile at two scales. Exclude the main lobe
    # and its first harmonic from the wider band.
    start = max(len(f)//2, 2*int(bandwidth)+1)
    wide = spectrum[start:].sum()/max(spectrum.sum(),1.e-30)
    return bandwidth,crest,tail,wide


def _stage3_grid_enabled(value):
    flag = ADAPTIVE_STAGE3_GRID if value is None else value
    if not isinstance(flag, (bool, np.bool_)):
        raise ValueError("adaptive_stage3_grid must be True or False.")
    if flag and (isinstance(NEXT_GRID_OVERSAMPLING, (bool, np.bool_))
                 or not isinstance(NEXT_GRID_OVERSAMPLING, (int, float, np.integer, np.floating))
                 or not np.isfinite(NEXT_GRID_OVERSAMPLING) or NEXT_GRID_OVERSAMPLING < 1):
        raise ValueError("NEXT_GRID_OVERSAMPLING must be finite and at least 1.")
    return bool(flag)


def _stage3_cross_grid(grid, original, stage2, lines, profiles, residuals, pilot_shape,
                       pilot_rms, pilot_rank, coords, readings, check_limit):
    """Reduce a smooth row/column grid using measurements available by the end of Stage 2."""
    freq, error = stage2["stage_fmax"], stage2["check_nrmse"]
    change = stage2["frequency_change"]
    if (freq is None or error is None or change is None or pilot_rms <= 0 or
            not np.isfinite([freq, error, change, pilot_rms]).all() or freq <= 0):
        return original, "missing evidence"
    if min(original) <= 2:
        return original, "inactive axis"
    if change > FMAX_REL_TOL or error > .25:
        return original, "unstable frequency or large error"
    bandwidth, crest = np.asarray(lines).T[:2]
    if (not np.isfinite([*bandwidth, *crest, *residuals]).all() or
            np.any(bandwidth > (np.asarray(pilot_shape)-1)/2) or max(crest) > 3):
        return original, "profile bandwidth or curvature"
    if max(residuals) > .002*pilot_rms:
        return original, "profile residual"
    _, evidence = _classify_signal(profiles, lines, pilot_shape, grid.unit_rc(coords), readings, error)
    if _stage3_outlier(evidence):
        return original, "isolated residual"
    # The axes are (row, column), while physical lengths are (x, y).
    cycles = freq * np.asarray(grid.lengths[::-1])
    margin = max(int(max(crest) > 2), int(error > .01) + int(error > .10))
    half = np.ceil(1.5*cycles) + margin
    half = np.maximum(half, max(6, pilot_rank))
    if check_limit is not None and check_limit < NRMSE_TARGET:
        half += 1
    target = np.minimum(original, 2*half+1).astype(int)
    return target, "reduced" if np.any(target < original) else "unchanged"


def _verified_pilot_grid(grid, stage2, lines, profiles, residuals, axes, pilot_values,
                         coords, readings, check_limit):
    """Test the smooth-field hypothesis using only already acquired Stage 2 data."""
    freq, change, error = (stage2[key] for key in ("stage_fmax", "frequency_change", "check_nrmse"))
    if any(x is None or not np.isfinite(x) for x in (freq, change, error)):
        return None
    if freq <= 0 or change > FMAX_REL_TOL or min(pilot_values.shape) < 4:
        return None
    scale = np.sqrt(np.mean(np.abs(pilot_values)**2))
    bandwidth, crest = np.asarray(lines).T[:2]
    spans = np.asarray(grid.lengths[::-1])
    cycles = np.maximum(freq*spans, bandwidth)
    intervals = np.asarray(pilot_values.shape)-1
    if (not np.isfinite([scale, *cycles, *crest, *residuals]).all() or scale <= 0
            or max(crest) > 2 or max(residuals) > .001*scale
            or np.any(cycles > .75*intervals)):
        return None
    off_axis = np.all(coords != grid.intervals//2, axis=1)
    if np.count_nonzero(off_axis) < 8:
        return None
    # Test the amplitude on the whole batch, including any calibration samples.
    uv = grid.unit_rc(coords)
    unit = grid.unit_axes(axes)
    complex_field = np.iscomplexobj(readings)
    envelope = np.abs(pilot_values) if complex_field else pilot_values
    observed = np.abs(readings) if complex_field else readings
    residual = np.abs(_surface(unit, envelope, 3)(points=uv)-observed)/scale
    amp_rms = float(np.sqrt(np.mean(residual**2)))
    if not (amp_rms <= .001 and residual.max() <= .005):
        return None
    field_rms = amp_rms
    if complex_field:
        # Factor out the two measured phase trends for this diagnostic only.
        # Neither the final interpolant nor the convergence test uses this residual.
        from scipy.interpolate import CubicSpline
        pilot = pilot_values.copy()
        check = readings[off_axis].copy()
        for axis, trace in enumerate(profiles):
            if np.min(np.abs(trace)) < .01*scale:
                return None
            phase = np.unwrap(np.angle(trace))
            if np.max(np.abs(np.diff(phase))) >= np.pi/2:
                return None
            nodes = _nodes(grid.shape[axis], len(trace))
            curve = CubicSpline(nodes, phase)
            factor = np.exp(-1j*curve(axes[axis]))
            pilot *= factor[:, None] if axis == 0 else factor[None, :]
            check *= np.exp(-1j*curve(coords[off_axis, axis]))
        residual = np.abs(_surface(unit, pilot, 3)(points=uv[off_axis])-check)/scale
        field_rms = float(np.sqrt(np.mean(residual**2)))
        if not (field_rms <= NRMSE_TARGET and residual.max() <= 3*NRMSE_TARGET):
            return None
    # Three intervals per cycle, with a margin for unresolved phase or a tighter check.
    margin = int(error > NRMSE_TARGET)
    if error > .001 and check_limit is not None and check_limit < NRMSE_TARGET:
        margin += 1
    target = np.maximum(intervals, 2*(np.ceil(1.5*cycles).astype(int)+margin))+1
    return target, amp_rms, field_rms


def _frequency_grid_plan(grid, proposed, last, bandwidth):
    """Compare the latest resolved bandwidth to the Nyquist rate of the next proposed grid."""
    counts = np.minimum(np.asarray(proposed, dtype=int), grid.shape)
    freq = last.get("stage_fmax")
    change = last.get("frequency_change")
    valid = freq is not None and np.isfinite(freq) and freq > 0
    stable = valid and change is not None and np.isfinite(change) and 0 <= change <= FMAX_REL_TOL
    spans = np.asarray(grid.lengths[::-1])
    cycles = np.maximum(freq*spans, bandwidth) if valid else np.full(2, np.nan)
    # Use the mean physical pitch of the proposed grid, with both endpoints included.
    ratio = 2*cycles/np.maximum(1, counts-1)
    low = (counts > 2) & np.isfinite(ratio) & (ratio <= 1/NEXT_GRID_OVERSAMPLING)
    eligible = low & stable
    cap = counts.copy()
    cap[eligible] = 2*np.ceil(NEXT_GRID_OVERSAMPLING*cycles[eligible]).astype(int)+1
    details = dict(grid_source_stage=last["stage"], grid_source_fmax=freq, grid_source_change=change,
                   grid_frequency_stable=bool(stable), grid_oversampling=NEXT_GRID_OVERSAMPLING)
    for i, axis in enumerate(("y", "x")):
        details["grid_proposed_n"+axis] = int(counts[i])
        details["grid_nyquist_ratio_"+axis] = float(ratio[i]) if np.isfinite(ratio[i]) else None
        details["grid_low_"+axis] = bool(low[i])
    return eligible, np.minimum(counts, cap), details


def _resolved_profiles(grid, profiles, residuals, rms, crest):
    """Require a smooth measured signal before relying on its global bandwidth."""
    if not np.isfinite([rms, *residuals, *crest]).all() or rms <= 0 or max(crest) > 4:
        return False
    if max(residuals) <= .002*rms:
        return True
    # A smooth power field can have a cusp in its amplitude at a null.
    for samples, n in zip(profiles, grid.shape):
        if np.iscomplexobj(samples) or np.min(samples) < 0:
            return False
        power = (samples/rms)**2
        scale = np.sqrt(np.mean(power**2))
        nodes = _nodes(n, len(samples))/(n-1)
        if not (np.isfinite(scale) and scale > 0 and _profile_noise(nodes, power) <= .002*scale):
            return False
    return True


def _next_smooth_grid(grid, current, proposed, last, tolerance):
    """Limit growth after a near miss on a smooth field. Never change the stopping threshold."""
    freq, change, error = (last[key] for key in ("stage_fmax", "frequency_change", "check_nrmse"))
    if any(x is None or not np.isfinite(x) for x in (freq, change, error, tolerance)):
        return proposed
    if freq <= 0 or tolerance <= 0 or change > FMAX_REL_TOL:
        return proposed
    if last.get("validation_pass") is False or error > NRMSE_TARGET:
        return proposed
    # A fourth-order error model estimates the required interval count for smooth cubic fits.
    growth = max(1., error/tolerance)**.25
    required = 3*freq*np.asarray(grid.lengths[::-1])
    target = 1 + 2*np.ceil(np.maximum(required, growth*(current-1))/2).astype(int)
    return np.minimum(proposed, np.maximum(current+2, target))


def _refine_smooth_axis(nodes, count, values, axis):
    """Keep measured lines and bisect intervals with the largest estimated interpolation error."""
    if count <= len(nodes):
        return nodes
    widths = np.diff(nodes)
    eligible = np.flatnonzero(widths > 1)
    samples = np.moveaxis(values, axis, 0)
    slopes = np.diff(samples, axis=0)/widths[:, None]
    curvature = 2*np.diff(slopes, axis=0)/(widths[:-1]+widths[1:])[:, None]
    rms = np.sqrt(np.mean(np.abs(curvature)**2, axis=1))
    priority = widths.astype(float)**2 * np.maximum(np.r_[rms[0],rms], np.r_[rms,rms[-1]])
    order = np.lexsort((-widths[eligible], -priority[eligible]))
    idx = eligible[order[:count-len(nodes)]]
    result = np.sort(np.r_[nodes, nodes[idx]+widths[idx]//2])
    # Near the input resolution several intervals can already have unit width.
    while len(result) < count:
        gaps = np.diff(result)
        available = np.flatnonzero(gaps > 1)
        if not available.size:
            break
        take = available[np.argsort(-gaps[available], kind="stable")[:count-len(result)]]
        result = np.sort(np.r_[result, result[take]+gaps[take]//2])
    return result


def _stage3_outlier(features):
    """Look for departures from a coherent background above a 0.001% RMS floor."""
    return features["peak_fraction"] > max(.00001, 5*features["background_scatter"])


def _profile_policy(lines):
    """Require consistent evidence along both axes, with no additional reads."""
    bw,crest,tail,wide = np.asarray(lines).T
    level = 1.e-5
    broad = (max(min(tail),min(wide))>level and max(bw)>10 and max(crest)<4)
    # Temper refinement when only the wider band indicates a broad spectrum.
    weight = float(np.clip(min(tail)/level, .5, 1.))
    return bool(broad),weight


def _fourier_design(nodes, width):
    # Period 1.5 on a unit interval avoids imposing matching endpoint values.
    return np.exp((2j*np.pi/1.5)*nodes[:, None]*np.arange(-width, width+1))


def _profile_noise(nodes, values):
    """Residual RMS after fitting a smooth profile, corrected for fitted degrees of freedom."""
    design = _fourier_design(nodes, 12)
    coef, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    return np.linalg.norm(values-design@coef)/np.sqrt(len(nodes)-rank)


SMOOTHING_METHODS = ("qr", "svd", "direct_svd")


def _resolve_smoothing(smoothing):
    method = JOINT_SMOOTHING if smoothing is None else smoothing
    if not isinstance(method, str) or method not in SMOOTHING_METHODS:
        raise ValueError(f"JOINT_SMOOTHING must be one of {SMOOTHING_METHODS}.")
    return method


def _shrink_singular_values(block, sigma):
    """Apply the same noise-edge rule to a Fourier block or the full measurement grid."""
    left, singular, right = np.linalg.svd(block, full_matrices=False)
    edge = (np.sqrt(block.shape[0]) + np.sqrt(block.shape[1])) * sigma
    shrunk = np.sqrt(np.maximum(0., singular**2-edge**2))
    return (left*shrunk) @ right


def _noise_weight(ratio):
    """Interpolate in power, with equal weights at the target NRMSE."""
    return (ratio / np.hypot(ratio, NRMSE_TARGET))**2


def _smoothing_width(size):
    return max(1, round(10*(size-1)/32))


def _residual_spike(residual, df, leverage=1., *, tests=None):
    """Check for localized structure using a nominal 1% family-wise noise threshold."""
    from scipy.special import betaincinv
    scale = 1. if np.iscomplexobj(residual) else .5
    tail = .01/(residual.size if tests is None else tests)
    cutoff = betaincinv(scale, scale*(df-1), 1-tail)
    energy = abs(residual)**2
    return bool(np.any((leverage > 1.e-10) & (energy > cutoff*energy.sum()*leverage)))


def _profile_detail(nodes, profile, size):
    """Look for a localized or oscillatory component outside the proposed Fourier fit."""
    from scipy.special import betaincinv
    width = _smoothing_width(size)
    basis = _fourier_design(nodes, width)[:, width:]
    q = np.linalg.qr(np.column_stack((basis.real, basis[:, 1:].imag)), mode="reduced")[0]
    residual = profile-q @ (q.T @ profile)
    power = np.vdot(residual, residual).real
    if power <= np.finfo(float).eps*np.vdot(profile, profile).real:
        return False
    # For white Gaussian noise, a squared, leverage-corrected projection divided
    # by the residual power follows a beta law in the residual subspace.
    df = len(profile)-q.shape[1]
    if df <= 2:
        return True
    scale = 1. if np.iscomplexobj(profile) else .5
    # Test individual sites and sine/cosine pairs on a half-cycle frequency grid.
    tail = .01/(2*len(profile))
    leverage = 1-np.sum(q**2, axis=1)
    if _residual_spike(residual, df, leverage, tests=2*len(profile)):
        return True
    pair_limit = betaincinv(2*scale, scale*(df-2), 1-tail)
    frequencies = np.arange(int(2*width/1.5)+1, len(profile))/2
    for i in range(0, len(frequencies), 64):
        phase = 2*np.pi*frequencies[i:i+64, None]*nodes
        pair = np.stack((np.cos(phase), np.sin(phase)), axis=-1)
        pair -= q @ (q.T @ pair)
        u, singular, _ = np.linalg.svd(pair, full_matrices=False)
        coeff = u.transpose(0, 2, 1) @ residual
        energy = np.where(singular > 1.e-6, abs(coeff)**2, 0.).sum(axis=1)
        if np.any(energy > pair_limit*power):
            return True
    return False


def _density_noise_floor(sigma, signal, fit_df, observed):
    """Nominal excess RMS from comparing two independent white-noise powers."""
    from scipy.special import fdtri
    if signal <= 0:
        return None
    components = 2 if np.iscomplexobj(observed) else 1
    ratio = fdtri(components*observed.size, components*fit_df, .99)
    return float(sigma*np.sqrt((ratio-1.)/signal))


def _smoothing_grid(grid, profiles, shape):
    """Keep the coarse fit when extra profile samples contain no resolved detail."""
    selected = list(shape)
    for i, (n, p, size) in enumerate(zip(grid.shape, profiles, shape)):
        if len(p) <= size:
            continue
        nodes = _nodes(n, len(p))/(n-1)
        if not _profile_detail(nodes, p, size):
            continue
        # Match the 12-harmonic profile model when the ordinary 10 harmonics miss detail.
        # Leave stronger unresolved structure to local or row-and-column acquisition.
        if _smoothing_width(size) >= 12 or _profile_detail(nodes, p, 41):
            return None
        selected[i] = 41
    return tuple(selected)


def _continuous_profile_test(grid, profiles, residuals, rms, shape, pilot_limit):
    """Return an eligible smoothing shape or None if signal detail or weak noise precludes a fit."""
    if not (rms > 0 and min(residuals) > pilot_limit*rms and max(residuals) <= 3*min(residuals)):
        return None
    # A cusp at a zero of a measured magnitude can disappear in the power profile.
    if all(np.isrealobj(p) and np.min(p) >= 0 for p in profiles):
        for n, profile in zip(grid.shape, profiles):
            u = _nodes(n, len(profile))/(n-1)
            if _profile_noise(u, (profile/rms)**2) <= pilot_limit:
                return None
    return _smoothing_grid(grid, profiles, shape)


def _noise_limit(limits, weight):
    """Interpolate the squared tolerances without exceeding the secondary ceiling."""
    primary, ceiling = limits
    return float(np.sqrt((1-weight)*min(primary, ceiling)**2 + weight*ceiling**2))


def _borderline_noise_test(observed, residual, sigma, limit):
    """Flag a corrected power margin within one empirical standard error of zero."""
    margin = abs(residual)**2 - limit**2*abs(observed)**2 - (1-limit**2)*sigma**2
    return bool(abs(margin.mean()) <= margin.std(ddof=1)/np.sqrt(margin.size))


def _even_basis(nodes, basis):
    """Orthonormal coordinates for the even subspace followed by its complement."""
    if basis is None:
        # Unprojected data use paired indices, with the middle sample left alone.
        eye = np.eye(len(nodes))
        half = (len(nodes)+1)//2
        even = (eye + eye[::-1])[:, :half]
    else:
        # Centered cosines evaluated at the actual sites also work on rounded grids.
        half = (basis.shape[1]+1)//2
        cosines = np.cos((2*np.pi/1.5)*(nodes[:, None]-.5)*np.arange(half))
        even = basis.conj().T @ cosines
    return np.linalg.qr(even, mode="complete")[0]


def _noise_blend(block, sigma, axes, bases, weight):
    """Retain both even and asymmetric components, shrinking each block at its own noise edge."""
    whole = _shrink_singular_values(block, sigma)
    if weight == 0:
        return whole
    y, x = [_even_basis(nodes, q) for nodes, q in zip(axes, bases)]
    parts = y.conj().T @ block @ x.conj()
    my, mx = ((n+1)//2 for n in block.shape)
    for rows in (slice(None, my), slice(my, None)):
        for cols in (slice(None, mx), slice(mx, None)):
            parts[rows, cols] = _shrink_singular_values(parts[rows, cols], sigma)
    return (1-weight)*whole + weight*(y @ parts @ x.T)


def _smooth_surface(axes, values, *, smoothing=None, cubic_backend="make_interp_spline", noise_info=None):
    """Estimate noise from the Fourier residual, then shrink a projected or measured matrix."""
    method = _resolve_smoothing(smoothing)
    factors = []
    for nodes in axes:
        width = _smoothing_width(len(nodes))
        design = _fourier_design(nodes, width)
        if method == "qr":
            q, r = np.linalg.qr(design)
            factors.append((q, np.linalg.inv(r)))
        else:
            # Keep the resolved left singular vectors of each rectangular Fourier design.
            u, s, vh = np.linalg.svd(design, full_matrices=False)
            rank = np.count_nonzero(s > s[0] * max(design.shape) * np.finfo(s.dtype).eps)
            transform = vh[:rank].conj().T / s[:rank] if method == "svd" else None
            factors.append((u[:, :rank], transform))
    (qy, iy), (qx, ix) = factors
    block = qy.conj().T @ values @ qx.conj()
    residual = values-qy@block@qx.T
    sigma = np.linalg.norm(residual)/np.sqrt(values.size-block.size)
    matrix = values if method == "direct_svd" else block
    if noise_info is None:
        coef = _shrink_singular_values(matrix, sigma)
    else:
        rms = float(np.sqrt(np.mean(abs(values)**2)))
        ratio = float(sigma/rms) if rms > 0 else 0.
        weight = float(_noise_weight(ratio))
        bases = (None, None) if method == "direct_svd" else (qy, qx)
        coef = _noise_blend(matrix, sigma, axes, bases, weight)
        noise_info.update(smoothing_noise_ratio=ratio, smoothing_weight=weight)
        if noise_info.get("density_check"):
            # Projector diagonal for the unmodeled part of a tensor-product fit.
            support = np.outer(np.sum(abs(qy)**2, axis=1), np.sum(abs(qx)**2, axis=1))
            noise_info["fit_df"] = values.size-block.size
            noise_info["fit_spike"] = _residual_spike(
                residual if np.iscomplexobj(values) else residual.real, values.size-block.size, 1-support)
    if method == "direct_svd":
        return _surface(axes, coef, 3, cubic_backend=cubic_backend), sigma

    if method == "qr":
        coef = iy @ coef @ ix.T

    def evaluate(shape=None, points=None):
        if points is None:
            y, x = [np.linspace(0., 1., n) for n in shape]
        else:
            y, x = points.T
        a = _fourier_design(y, iy.shape[0]//2)
        b = _fourier_design(x, ix.shape[0]//2)
        if method == "svd":
            # Evaluate B' V / s on each axis before combining the two ill-conditioned factors.
            a, b = a @ iy, b @ ix
        a = a @ coef
        result = a@b.T if points is None else np.sum(a*b, axis=1)
        return result if np.iscomplexobj(values) else result.real
    return evaluate, sigma


def _local_transfer(axes, fine, values, degree, noisy, cubic_backend):
    """Interpolate the previous working grid, without inserting the new readings."""
    if degree == 3 and not noisy:
        return _tensor_spline(axes, values, 3, cubic_backend)(*fine)
    ops = [_op(u, v, 3) for u, v in zip(axes, fine)]
    if degree == 5:
        # Leave a cubic boundary strip to limit ringing.
        for op, u, v in zip(ops, axes, fine):
            op[10:-10] = _op(u, v[10:-10], 5)
    a, b = ops
    if noisy and np.iscomplexobj(values):
        angles = np.unwrap(np.unwrap(np.angle(values), axis=0), axis=1)
        if np.max(abs(np.diff(angles, axis=0))) <= np.pi:
            return (a @ abs(values) @ b.T)*np.exp(1j*(a @ angles @ b.T))
    return a @ values @ b.T


def _cross_columns(block, nodes, count):
    """Select columns by pivoted QR, using the sorted grid indices to resolve ties."""
    if count == len(nodes):
        return np.arange(count)

    # Scale before taking norms and bound roundoff relative to the original block.
    residual = block / (np.max(np.abs(block)) or 1.)
    tol = np.finfo(residual.real.dtype).eps * max(block.shape) * np.linalg.norm(residual)
    norms = np.linalg.norm(residual, axis=0)
    distance = np.full(len(nodes), np.inf)
    chosen = np.empty(count, dtype=int)
    for j in range(count):
        best = norms.max()
        if best > tol:
            tied = np.flatnonzero((norms > tol) & (best - norms <= tol))
        else:
            # All remaining directions are numerically redundant. Fill spatial gaps.
            tied = np.flatnonzero(norms >= 0.)
        pivot = tied[np.argmax(distance[tied])]
        chosen[j] = pivot
        distance = np.minimum(distance, np.abs(nodes - nodes[pivot]))
        if best > tol and j + 1 < count:
            # Reorthogonalize with the Hermitian inner product for complex fields.
            q = residual[:, pivot] / norms[pivot]
            for _ in range(2):
                residual -= np.outer(q, q.conj() @ residual)
            norms = np.linalg.norm(residual, axis=0)
        norms[chosen[:j+1]] = -np.inf
    return np.sort(chosen)


AUTOMATIC_SIGNAL_MODES = ("auto", "auto_once")
SIGNAL_MODES = ("legacy", *AUTOMATIC_SIGNAL_MODES, "low_frequency", "high_frequency", "defect")


def _resolve_signal_mode(value):
    value = SIGNAL_MODE if value is None else value
    if not isinstance(value, str) or value not in SIGNAL_MODES:
        raise ValueError(f"signal_mode must be one of {SIGNAL_MODES}.")
    return value


def _classify_signal(profiles, lines, pilot_shape, positions, readings, error):
    """Classify from measured profiles, sampled amplitudes and pilot prediction error."""
    energy = unresolved = 0.
    basis = []
    amplitude = np.abs(readings) if np.iscomplexobj(readings) else readings
    scale = np.sqrt(np.mean(amplitude**2))
    for trace, count, t in zip(profiles, pilot_shape, positions.T):
        # Compare spectral power to the pilot Nyquist limit along each physical axis.
        centered = trace - np.mean(trace)
        power = np.abs(np.fft.fft(centered * np.hanning(len(trace))))**2 / len(trace)**2
        cycles = np.abs(np.fft.fftfreq(len(trace))) * (len(trace)-1)
        energy += power.sum()
        unresolved += power[cycles > .5*(count-1)].sum()
        # Estimate the repeating amplitude background without counting the endpoint twice.
        a = np.abs(trace[:-1]) if np.iscomplexobj(trace) else trace[:-1]
        spectrum = np.abs(np.fft.rfft(a - a.mean()))**2
        spectrum[0] = 0.
        peaks = np.argsort(-spectrum, kind="stable")[:2]
        peaks = peaks[spectrum[peaks] > .05*spectrum.sum()]
        phase = 2*np.pi*t[:,None]*peaks
        basis.append(np.column_stack((np.ones_like(t),np.cos(phase),np.sin(phase))))
    # A sparse disturbance can miss both central lines. Look for isolated residuals off the lines too.
    matrix = (basis[0][:,:,None]*basis[1][:,None,:]).reshape(len(amplitude),-1)
    keep = np.ones(len(amplitude),dtype=bool)
    for _ in range(2):
        coef = np.linalg.lstsq(matrix[keep],amplitude[keep],rcond=1.e-8)[0]
        residual = np.abs(amplitude-matrix@coef)
        sigma = 1.4826*np.median(residual)
        keep = residual <= max(3*sigma,.01*scale)
    relative_peak = residual.max()/scale if scale else 0.
    crest = max(float(line[1]) for line in lines)
    fraction = unresolved/energy if energy else 0.
    isolated = bool(sigma <= .10*scale and residual.max() > max(5*sigma,.02*scale))
    if crest > 4 or isolated:
        detected = "defect"
    elif fraction <= .20 and error is not None and error <= .05:
        detected = "low_frequency"
    else:
        detected = "high_frequency"
    return detected, dict(curvature_peak=crest, high_band_fraction=float(fraction),
                          peak_fraction=float(relative_peak), isolated=isolated,
                          background_scatter=float(sigma/scale) if scale else 0.)


def _review_sites(grid, mask, base, allowance):
    """Spread a finite check budget over a staggered grid, reusing local nodes when possible."""
    if allowance < 32:
        return np.empty((0, 2), int)
    counts = grid.stage_shape(base, budget=2*allowance)
    axes = [_nodes(n, k) for n, k in zip(grid.shape, counts)]
    i, j = np.indices(tuple(map(len, axes)))
    use = (i + j) % 2 == 1
    rc = np.column_stack((axes[0][i[use]], axes[1][j[use]]))
    return rc[~mask[tuple(rc.T)]]


def _localized_residual(predicted, observed):
    """Look for isolated large errors, including phase errors invisible in the amplitude."""
    if len(observed) < 16:
        return False
    scale = np.sqrt(np.mean(abs(observed)**2))
    residual = abs(observed - predicted)
    spread = 1.4826*np.median(residual)
    rms = np.sqrt(np.mean(residual**2))
    return bool(scale > 0 and spread <= .05*scale
                and residual.max() > max(.02*scale, 6*spread, 4*rms))


ADAPTIVE_RULES = ("adaptive", "adaptive_spatial", "low_noise_only")
MODE_STAGEWISE_RULES = ("stagewise_by_mode", "stagewise_optimized")
STAGEWISE_RULES = ("stagewise", "continuous_noise", *MODE_STAGEWISE_RULES)
FIRST_MODE_STAGE = {"low_frequency": 2, "high_frequency": 3, "defect": 4}
JOINT_STOPPING_RULES = ("baseline", "strict", *STAGEWISE_RULES, *ADAPTIVE_RULES)
REGION_LIMIT = .014


def _stopping_settings(rule, base, value_type=None):
    rule = JOINT_STOPPING if rule is None else rule
    if rule not in JOINT_STOPPING_RULES:
        raise ValueError(f"joint_stopping must be one of {JOINT_STOPPING_RULES}.")
    if base is None:
        base = ADAPTIVE_TOLERANCE
    if base is None:
        if rule not in ADAPTIVE_RULES:
            return rule, .001 if rule == "strict" else JOINT_ERROR
        kind = VALUE_TYPE if value_type is None else value_type
        if kind not in ADAPTIVE_TOLERANCE_BY_TYPE:
            raise ValueError('Set value_type to "real" or "complex".')
        base = ADAPTIVE_TOLERANCE_BY_TYPE[kind]
    if (isinstance(base, (bool, np.bool_)) or not isinstance(base, (int, float, np.number))
            or not np.isrealobj(base) or not 0 < base <= (NRMSE_TARGET if rule in ADAPTIVE_RULES else 1.)):
        raise ValueError("adaptive_tolerance must be a positive fraction at most NRMSE_TARGET.")
    return rule, float(base)


def _stage_schedule(rule, overrides):
    """Validate and copy all six stage limits before the first measurement."""
    if rule not in ("stagewise", "continuous_noise"):
        if overrides is not None:
            raise ValueError(f"stage_tolerances requires one of {STAGEWISE_RULES}.")
        return None
    if not isinstance(STAGE_TOLERANCES, dict) or (overrides is not None and not isinstance(overrides, dict)):
        raise ValueError("Stage tolerances must map stage numbers to pairs of fractions.")
    rows = {**STAGE_TOLERANCES, **(overrides or {})}
    if set(rows) != set(range(2, 8)) or not all(isinstance(s, (int, np.integer)) for s in rows):
        raise ValueError("STAGE_TOLERANCES must cover exactly stages 2 through 7.")

    def valid(value):
        return (isinstance(value, (float, int, np.number)) and not isinstance(value, (bool, np.bool_))
                and np.isrealobj(value) and np.isfinite(value) and 0 < value <= NRMSE_TARGET)

    for stage, pair in rows.items():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"Stage {stage} requires an (ordinary, secondary) pair.")
        primary, secondary = pair
        secondary_valid = secondary is None if stage == 2 else valid(secondary)
        if not valid(primary) or not secondary_valid:
            raise ValueError(f"Stage {stage} limits must be positive fractions at most NRMSE_TARGET. "
                             "Use None for the second entry of stage 2 only.")
        rows[stage] = (float(primary), None if secondary is None else float(secondary))
    return rows


def _prepare_stage_schedules(rule, overrides, requested_mode):
    """Validate every possible choice before reading the instrument."""
    if rule not in MODE_STAGEWISE_RULES:
        return _stage_schedule(rule, overrides), {}
    if requested_mode == "legacy":
        raise ValueError('Use signal_mode="auto", "auto_once", "low_frequency", "high_frequency" or "defect" '
                         f'with joint_stopping="{rule}".')
    profiles = STAGE_TOLERANCES_BY_MODE
    if rule == "stagewise_optimized":
        profiles = (OPTIMIZED_AUTO_STAGE_TOLERANCES_BY_MODE if requested_mode in AUTOMATIC_SIGNAL_MODES
                    else OPTIMIZED_STAGE_TOLERANCES_BY_MODE)
    if not isinstance(profiles, dict):
        raise ValueError(f"{rule} requires a dictionary of signal modes and stage limits.")
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("stage_tolerances must map stage numbers to pairs of fractions.")
    modes = FIRST_MODE_STAGE if requested_mode in AUTOMATIC_SIGNAL_MODES else (requested_mode,)
    schedules = {}
    for name in modes:
        first = FIRST_MODE_STAGE[name]
        profile = profiles.get(name)
        if not isinstance(profile, dict) or set(profile) != set(range(first, 8)):
            raise ValueError(f"Provide {name} limits for stages {first} through 7.")
        # Ineligible stages use placeholders only. The existing gate still excludes them.
        schedules[name] = _stage_schedule("stagewise", {**profile, **(overrides or {})})
    if requested_mode in AUTOMATIC_SIGNAL_MODES:
        # Only the low-frequency path can pass pilot verification before routing is final.
        return schedules["low_frequency"], schedules
    return schedules[requested_mode], {}


def _low_noise_threshold(mode):
    """Return the type-specific noise fraction before acquiring any readings."""
    cutoff = LOW_NOISE_THRESHOLD_BY_TYPE.get(mode)
    if (isinstance(cutoff, (bool, np.bool_)) or not isinstance(cutoff, (int, float, np.number))
            or not np.isrealobj(cutoff) or not np.isfinite(cutoff) or cutoff < 0):
        raise ValueError("Set LOW_NOISE_THRESHOLD_BY_TYPE for this data type to a nonnegative finite fraction.")
    return float(cutoff)


def _calibration_lines(shape):
    """Two short, contiguous segments per center line, without a second read at any site."""
    segments = []
    for axis, size in enumerate(shape):
        width = min(33, size // 2)
        for center in (size // 4, 3 * size // 4):
            start = min(size - width, max(0, center - width // 2))
            rc = np.tile(np.asarray(shape) // 2, (width, 1))
            rc[:, axis] = np.arange(start, start + width)
            segments.append(rc)
    return segments


def _relative_noise(segments, pilot):
    """Estimate additive white-noise RMS from robust fourth differences, in observed RMS units."""
    scale = np.sqrt(np.mean(np.abs(pilot)**2))
    if not scale:
        return None
    differences = np.concatenate([np.diff(segment, n=4) for segment in segments])
    median_factor = np.sqrt(np.log(2.)) if np.iscomplexobj(pilot) else 0.6744897501960817
    return float(np.median(abs(differences)) / (np.sqrt(70.) * median_factor * scale))


def _independent_probes(grid, mask, stage, room):
    """Use spatial strata and extra edge strips, without prediction values or ensemble scores."""
    from scipy.spatial import cKDTree
    side = next((n for n in (12, 10, 8, 6, 4) if n*n+2*n <= room), 0)
    if not side:
        return np.empty((0, 2), int)
    rng = np.random.default_rng([6941, stage])
    cells = np.indices((side, side)).reshape(2, -1).T[:, None, :]
    candidates = [(cells + rng.random((len(cells), 8, 2))) / side]
    for axis in (0, 1):
        for upper in (False, True):
            strip = rng.random((side//2, 8, 2))
            strip[..., axis] *= .05
            if upper:
                strip[..., axis] = 1. - strip[..., axis]
            strip[..., 1-axis] += np.arange(side//2)[:, None]
            strip[..., 1-axis] /= side//2
            candidates.append(strip)
    rc = np.floor(np.vstack(candidates) * mask.shape).astype(int)
    step = np.array([grid.dy, grid.dx])
    distance = cKDTree(np.argwhere(mask)*step).query(rc*step)[0]
    chosen = set()
    result = []
    for group, order in zip(rc, np.argsort(-distance, axis=1, kind="stable")):
        for idx in order:
            point = tuple(group[idx])
            if not mask[point] and point not in chosen:
                chosen.add(point)
                result.append(point)
                break
    return np.asarray(result, int).reshape(-1, 2)


def _regional_probes(mask, stage, room):
    """Choose one fresh site per 16 by 16 stratum, in spatial order before routing."""
    empty = np.empty((0, 2), int)
    if room < 256 or min(mask.shape) < 16:
        return empty
    rng = np.random.default_rng(31709 + 7 - stage)
    cells = np.indices((16, 16)).reshape(2, -1).T
    # Preserve the Stage 7 pilot design by drawing one of four subtiles per stratum.
    child = rng.random((256, 4)).argmin(axis=1)
    tiles = 2*cells + np.column_stack((child//2, child%2))
    lower, upper = tiles*mask.shape//32, (tiles+1)*mask.shape//32
    if min(mask.shape) < 32:
        lower, upper = cells*mask.shape//16, (cells+1)*mask.shape//16
    points = rng.integers(lower, upper)
    for i in np.flatnonzero(mask[tuple(points.T)]):
        (a, b), (c, d) = lower[i], upper[i]
        free = np.argwhere(~mask[a:c, b:d])
        if not len(free):
            a, b = cells[i]*mask.shape//16
            c, d = (cells[i]+1)*mask.shape//16
            free = np.argwhere(~mask[a:c, b:d])
            if not len(free):
                return empty
        points[i] = (a, b) + free[rng.integers(len(free))]
    return points


def _regional_errors(predicted, observed, sigma):
    """Remove the power of independent validation noise once, using a common signal RMS."""
    if len(observed) != 256 or np.shape(predicted) != np.shape(observed):
        raise ValueError("Regional validation requires 256 paired readings.")
    signal = np.mean(np.abs(observed)**2) - sigma**2
    if not np.isfinite(signal) or signal <= 0:
        return None, None
    power = np.abs(predicted-observed)**2
    regions = power.reshape(4, 4, 4, 4).mean(axis=(1, 3))
    def corrected(value):
        return float(np.sqrt(np.maximum(value-sigma**2, 0.)/signal))
    return corrected(power.mean()), corrected(regions.max())


def _relative_bend(field):
    """Largest second difference on the four-pixel lattice, relative to image RMS."""
    scale = np.sqrt(np.mean(np.abs(field)**2))
    if not scale:
        return np.inf
    sub = field[::4, ::4]
    return float(max(np.max(np.abs(np.diff(sub, n=2, axis=i))) for i in (0, 1))/scale)


def _joint_sample(grid, mode, acquire, model_id, phase, configs, fraction,
                  order, scope, origin, spacing, max_checks, on_stage=None, *, cubic_backend=None, reuse=None,
                  early_local=None, adaptive_order=None, detail_analysis=None, smoothing=None, budget_control=None,
                  joint_stopping=None, adaptive_tolerance=None, stage_tolerances=None, signal_mode=None,
                  adaptive_stage3_grid=None):
    """Run Joint Scan with optional enforcement of the cumulative measurement limit."""
    rule, base_tol = _stopping_settings(joint_stopping, adaptive_tolerance, mode)
    adaptive_stage3_grid = _stage3_grid_enabled(adaptive_stage3_grid)
    requested_mode = _resolve_signal_mode(signal_mode)
    schedule, mode_schedules = _prepare_stage_schedules(rule, stage_tolerances, requested_mode)
    selected_mode = initial_mode = None
    reviewing = requested_mode == "auto"
    review_counts = {}
    review_events = {}
    pending_defect = False
    exact_pilot = False
    signal_features = {}
    screen_n = 0
    requested_rule = rule
    low_noise_threshold = _low_noise_threshold(mode) if rule == "low_noise_only" else None
    adaptive = rule in ADAPTIVE_RULES
    fixed_limits = rule in ("baseline", "strict")
    spatial = rule == "adaptive_spatial"
    auto_base = adaptive_tolerance is None and ADAPTIVE_TOLERANCE is None
    pilot_rms = None
    primary_tol, confirm_tol = (.001, .001) if rule == "strict" else (JOINT_ERROR, NRMSE_TARGET)
    relative_noise = None
    calibration_n = 0
    controlled = _resolve_budget_control(budget_control)
    detail_analysis = _resolve_detail_analysis(detail_analysis)
    smoothing = _resolve_smoothing(smoothing)
    noise_info = {} if rule == "continuous_noise" else None
    if cubic_backend is None:
        cubic_backend = JOINT_CUBIC
    early_local = JOINT_EARLY_LOCAL if early_local is None else early_local
    adaptive_order = JOINT_ADAPTIVE_ORDER if adaptive_order is None else adaptive_order
    if not all(isinstance(flag, (bool, np.bool_)) for flag in (early_local, adaptive_order)):
        raise ValueError("early_local and adaptive_order must be booleans.")
    stage_cubic = _stage_cubic_backend(cubic_backend, 1)
    reuse = cubic_backend == "hybrid" and (JOINT_REUSE if reuse is None else reuse)
    radial_order = checked_surface = last_probes = None
    from scipy.ndimage import zoom
    shape = grid.shape
    extent = grid.intervals
    z = np.full(shape,np.nan,dtype=complex if mode=="complex" else float)
    mask = np.zeros(shape,bool)
    order, origin, spacing = _check_route(grid, order, scope, origin, spacing)
    history,visits = [],[]
    # Keep the same probe batch sizes in paired scans, even when the cap is disabled.
    prior_limit = _joint_prior_limit(grid)
    nominal_limit = prior_limit
    limit = prior_limit if controlled else mask.size
    checks = max_checks
    if (controlled and prior_limit<600) or min(shape)<41 or INITIAL_LIMIT<81 or max_checks<48:
        raise ValueError("Insufficient grid or budget for joint acquisition.")
    if not (.5<=MIN_AVOIDANCE<=TARGET_AVOIDANCE<1 and JOINT_ERROR>0 and 0<FMAX_REL_TOL<1):
        raise ValueError("Invalid joint convergence or budget settings.")
    times = dict(acquisition=0.,phase=0.,fit=0.,frequency=0.,predict=0.,calibration=0.,feedback=0.)
    start = perf_counter()
    stride = max(1,round(min(extent)/8))
    cmask = _cell_center_mask(grid,stride,True) if scope=="centers" else None
    previous = None
    reason = "stage limit"
    def read(points):
        rc = points[~mask[tuple(points.T)]]
        if not len(rc):
            return
        if controlled and len(rc)>limit-count():
            raise ValueError("Requested batch exceeds the available budget.")
        perm,_ = _route_indices(grid,rc,order,origin,spacing,cmask)
        ordered = rc[perm]
        tick = perf_counter()
        values = np.asarray(acquire(stage,ordered))
        times["acquisition"] += perf_counter()-tick
        if (values.shape!=(len(rc),) or not np.all(np.isfinite(values))
                or np.iscomplexobj(values)!=(mode=="complex")):
            raise ValueError("Check the shape, type and finiteness of measurements.")
        z[tuple(ordered.T)] = values
        mask[tuple(ordered.T)] = True
        batches.append(rc)
        visits.append(ordered)

    def count():
        return sum(map(len,visits))

    def lattice(ys,xs):
        read(_mesh(ys,xs))
        return z[np.ix_(ys,xs)]

    def probes(size):
        nonlocal checks
        size = min(size,checks,limit-count(),mask.size-count())
        if size<=0:
            return np.empty((0,2),int)
        checks -= size
        # One independent stratified sample and one selected for ensemble disagreement.
        pool = _frequency_check_points(mask,min(5*size,mask.size-count()))
        var = model.predict_points(pool)[1]
        rng = np.random.default_rng(2026+stage)
        return pool[[part[np.argmax(var[part])] if i%2 else rng.choice(part)
                     for i,part in enumerate(np.array_split(np.arange(len(pool)),size))]]


    def score(surface,q):
        return _relative_error(surface(points=grid.unit_rc(q)),z[tuple(q.T)]) if len(q) else None

    def select_mode(name):
        nonlocal selected_mode, schedule
        selected_mode = name
        if mode_schedules:
            schedule = mode_schedules[name]

    def verified_grid():
        sites = history[1]["fit_coords"]
        check_limit = schedule[3][1] if schedule else confirm_tol
        return _verified_pilot_grid(
            grid, history[1], lines, profiles, residuals, axes, values,
            sites, z[tuple(sites.T)], check_limit)

    def stage3_grid(original):
        low, freq_counts, plan = _frequency_grid_plan(grid, original, history[-1], bw)
        points = np.vstack((pilot, history[1]["fit_coords"]))
        check_limit = schedule[3][1] if schedule else confirm_tol
        target, why = _stage3_cross_grid(
            grid, original, history[1], lines, profiles, residuals, pilot_shape, rms,
            rank_est, points, z[tuple(points.T)], check_limit)
        screen_n = 0
        verified = None
        if why in ("isolated residual", "unstable frequency or large error",
                   "profile bandwidth or curvature", "unchanged"):
            verified = verified_grid()
            if verified is not None and np.any(verified[0] < original):
                target = np.minimum(original, verified[0])
                why = "verified smooth"
                # Reuse a verified pilot when even the usual 21-point check would exceed the original grid.
                if np.array_equal(target, pilot_shape) and np.all(original <= grid.stage_shape(21)):
                    why = "pilot reused"
        # A smooth, resolved profile can exceed the coarse pilot's bandwidth. In this
        # case the next grid can still be much denser than both measured bandwidths.
        if (low.any() and why in ("profile bandwidth or curvature", "unstable frequency or large error")
                and resolved_profiles and np.all(bw <= .75*(np.asarray(pilot_shape)-1))
                and history[1]["check_nrmse"] is not None and np.isfinite(history[1]["check_nrmse"])):
            _, evidence = _classify_signal(profiles, lines, pilot_shape, grid.unit_rc(points),
                                           z[tuple(points.T)], history[1]["check_nrmse"])
            if not _stage3_outlier(evidence):
                margin = 2 if check_limit is not None and check_limit < NRMSE_TARGET else 0
                target = np.minimum(original, np.maximum(freq_counts+margin, pilot_shape))
                if np.any(target < original):
                    why = "stable low bandwidth"
        if np.any(target < original):
            target = np.where(low, target, original)
            if np.array_equal(target, original):
                why = "frequency guard"
            elif why == "pilot reused" and not np.array_equal(target, pilot_shape):
                why = "verified smooth"
        if why != "pilot reused" and np.any(original-1 > 2*(target-1)):
            # A more than twofold pitch change warrants a check away from the central lines.
            # Reserve enough budget for the original cross if that check fails.
            cover = grid.stage_shape(21)
            cap = np.minimum(original, shape)
            r = min(*cap, max(10, 2*rank_est+7))
            reserve = r*(sum(cap)-r)+48
            if (np.any(cover > original) or
                    (controlled and np.prod(cover)+reserve > limit-count())):
                target, why = original, "limited coverage"
            else:
                check = _mesh(*[_nodes(n,d) for n,d in zip(shape,cover)])
                check = check[~mask[tuple(check.T)]]
                read(check)
                screen_n = len(check)
                sites = np.vstack((points, check))
                _, evidence3 = _classify_signal(profiles, lines, pilot_shape, grid.unit_rc(sites),
                                                z[tuple(sites.T)], history[1]["check_nrmse"])
                if _stage3_outlier(evidence3):
                    target, why = original, "spatial check"
                else:
                    target, why = np.maximum(target, cover), "covered"
        details = dict(stage3_grid_reason=why, stage3_screen_n=screen_n,
                       stage3_K_y=float(crest[0]), stage3_K_x=float(crest[1]),
                       stage3_original_ny=int(original[0]), stage3_original_nx=int(original[1]))
        if verified is not None:
            details.update(pilot_envelope_rms=verified[1], pilot_residual_rms=verified[2])
        details.update(plan)
        return target, details

    def next_grid(current, proposed):
        # Recheck the latest transition while retaining evidence of localized defects.
        last = history[-1]
        low, _, plan = _frequency_grid_plan(grid, proposed, last, bw)
        if not low.any() or not resolved_profiles:
            return proposed, plan
        tol = schedule[stage][0] if schedule else primary_tol
        target = _next_smooth_grid(grid, current, proposed, last, tol)
        floor = 1+2*np.ceil(1.5*bw).astype(int)
        target = np.where(low, np.minimum(proposed, np.maximum(target, floor)), proposed)
        if selected_mode != "low_frequency" and np.any(target < proposed):
            # A narrow defect may first appear in the latest rows, columns or checks.
            sites = np.vstack([h["fit_coords"] for h in history])
            _, evidence = _classify_signal(profiles, lines, pilot_shape, grid.unit_rc(sites),
                                           z[tuple(sites.T)], last["check_nrmse"])
            plan["grid_local_residual"] = _stage3_outlier(evidence)
            if plan["grid_local_residual"]:
                return proposed, plan
        return target, plan

    def extra_screen(points):
        nonlocal checks
        if not len(points):
            return
        read(points)
        checks -= len(points)
        review_counts[stage] = len(points)

    def evidence(points, allow_frequency_change=False):
        # Evaluate measured sites only. Order here is independent of the probe travel path.
        observed = z[tuple(points.T)]
        prior = pilot_surface(points=grid.unit_rc(points))
        coords = np.vstack((initial_coords, points))
        error = _relative_error(prior, observed)
        # A nonperiodic plane can leave an edge residual in the harmonic background.
        # Use the existing exact-pilot criterion on both independent batches.
        if exact_pilot and error is not None and error < 1.e-10:
            return "low_frequency"
        if allow_frequency_change:
            # Reassess bandwidth with both batches. Do not change the stopping tolerance.
            check = coords[len(pilot):]
            error = score(pilot_surface, check)
            if error is not None and relative_noise is not None and relative_noise < 1:
                error = np.sqrt(max(0., error**2-relative_noise**2)/(1-relative_noise**2))
        guess, features = _classify_signal(profiles, lines, pilot_shape, grid.unit_rc(coords),
                                           z[tuple(coords.T)], error)
        isolated = features["isolated"] and features["background_scatter"] <= .05
        sharp = selected_mode == "low_frequency" and _localized_residual(prior, observed)
        if isolated or sharp:
            return "defect"
        if allow_frequency_change and guess != "defect":
            return guess
        return selected_mode

    def checkpoint(surface,label,q,err,noise_rms=None,corrected=None, *, transfer=None, gate=None,
                   test="prediction"):
        nonlocal checks, primary_tol, confirm_tol, pending_defect
        nonlocal previous,limit,nominal_limit,radial_order,checked_surface,last_probes
        if reviewing and stage >= 3:
            # A positive defect signal is retained. A later batch missing it cannot disprove it.
            if selected_mode == "defect":
                if stage == 3 and stage not in review_events:
                    sites = np.vstack(batches)
                    _, observed = _classify_signal(profiles, lines, pilot_shape, grid.unit_rc(sites),
                                                   z[tuple(sites.T)], None)
                    review_events[stage] = ("localized residual confirmed" if observed["isolated"]
                                            else "prior defect retained")
            else:
                fresh_sites = np.vstack(batches)
                candidate = evidence(fresh_sites)
                if candidate == "defect":
                    pending_defect = True
                    gate = False
                    review_events[stage] = "defect detected, convergence blocked"
                else:
                    review_events.setdefault(stage, "mode retained")
        if schedule is not None and stage > 1:
            primary_tol, confirm_tol = schedule[stage]
            if test == "adjusted" and noise_info:
                confirm_tol = _noise_limit(schedule[stage], noise_info["smoothing_weight"])
            if test in ("confirmation", "adjusted", "broad spectrum"):
                primary_tol = confirm_tol
        field = surface(shape)
        idx = tuple(q.T) if len(q) else None
        if reuse or spatial:
            checked_surface = surface
            # Advanced indexing saves only the predictions that the spectral check replaces.
            last_probes = (idx, field[idx]) if idx is not None else None
        if idx is not None:
            field[idx] = z[idx]
        tick = perf_counter()
        freq = None
        try:
            if np.ptp(z[mask]) != 0:
                if reuse and radial_order is None:
                    radial_order = _radial_order(shape, *grid.lengths)
                freq = _grid_f_max(field, *grid.lengths, fraction, radial_order=radial_order)
        except FrequencyUnavailable:
            freq = None
        times["frequency"] += perf_counter()-tick
        delta = abs(freq/previous-1.) if previous and freq else None
        if freq and stage>=3:
            nominal_limit = min(prior_limit, _scan_limit(grid, freq))
            if controlled:
                limit = nominal_limit
        stable = delta is not None and delta<=FMAX_REL_TOL
        previous = freq
        validation = np.empty((0, 2), int)
        validation_error = None
        decision = None
        validation_kind = validation_limit = validation_score = worst_region = bend = None
        validation_sigma = 0.
        if adaptive and stable and gate and relative_noise is not None:
            eligible = (corrected is not None and corrected <= base_tol
                        if gate == "smooth" else err is not None and err <= primary_tol)
            regional = spatial and stage >= 5
            threshold = primary_tol
            if spatial and .005 < relative_noise <= .015:
                # Estimate the absolute RMS using the same pilot that scaled the calibration.
                # Do not apply a second correction to the smoothing branch's preliminary score.
                regional = True
                validation_sigma = min(.01, relative_noise)*pilot_rms
                threshold = base_tol
                if gate != "smooth":
                    eligible = err is not None and err <= np.hypot(base_tol, min(relative_noise, .01))
            elif (regional and auto_base and mode == "complex" and label.startswith("local")
                  and relative_noise <= .005 and err is not None and err <= .008):
                frozen = field
                if last_probes is not None:
                    frozen = field.copy()
                    frozen[last_probes[0]] = last_probes[1]
                bend = _relative_bend(frozen)
                if bend <= .50:
                    eligible = True
                    threshold = .008
            if eligible:
                decision = False
                validation_kind = "regional" if regional else "standard"
                validation_limit = threshold
                room = min(checks, limit-count(), mask.size-count())
                fresh = (_regional_probes(mask, stage, room) if regional
                         else _independent_probes(grid, mask, stage, room))
                if len(fresh) >= (256 if regional else 24):
                    # Freeze predictions before acquisition. Restore spatial order after routing.
                    predicted = surface(points=grid.unit_rc(fresh))
                    read(fresh)
                    checks -= len(fresh)
                    validation = fresh
                    observed = z[tuple(fresh.T)]
                    validation_error = _relative_error(predicted, observed)
                    validation_score = validation_error
                    if regional:
                        validation_score, worst_region = _regional_errors(predicted, observed, validation_sigma)
                    decision = bool(validation_score is not None and validation_score <= threshold
                                    and (not regional or worst_region <= REGION_LIMIT))
        coords = np.vstack(batches)
        before = count()-len(coords)
        feedback = dict(prior_rmse={},feedback_rmse={},feedback_n=0,feedback_source="none",
                        error_ratio=None,next_threshold=0.)
        if stage>1:
            prior = history[-1]["mu_map"][tuple(coords.T)]
            errors = _validation_loss(z[tuple(coords.T)],prior)[1]
            feedback.update(prior_rmse=errors,feedback_rmse=errors,feedback_n=len(coords),feedback_source="new")
        h = dict(stage=stage,grid=grid,stride=stride,candidates=len(coords),skipped=0,checked=len(q),
                 rejected_after_pilot=0,new_measured=len(coords),cum_measured=count(),batches=batches,
                 new_coords=np.vstack(visits[-len(batches):]),fit_coords=coords,pilot_count=0,
                 pilot_spacing=None,batch_spacing=spacing,mu_map=field,var_threshold=0.,
                 working_shape=tuple(map(len,axes)),stage_fmax=freq,check_nrmse=err,noise_rms=noise_rms,corrected_check=corrected,frequency_change=delta,method=label,
                 budget=limit if controlled else None, reserved=0 if controlled else None,
                 available=max(0,limit-before) if controlled else None,
                 budget_overrun=max(0,count()-limit) if controlled else None,
                 **feedback)
        h.update(requested_joint_stopping=requested_rule, low_noise_threshold=low_noise_threshold,
                 joint_stopping=rule, adaptive_tolerance=base_tol if adaptive else None,
                 calibration_n=calibration_n if stage == 2 else 0,
                 estimated_noise_ratio=relative_noise, prediction_tolerance=primary_tol if stage>1 else None,
                 confirmation_tolerance=confirm_tol if stage>1 else None, validation_n=len(validation),
                 validation_nrmse=validation_error, validation_pass=decision,
                 validation_kind=validation_kind, validation_limit=validation_limit,
                 validation_score=validation_score, validation_worst=worst_region,
                 validation_sigma=validation_sigma, validation_bend=bend,
                 validation_coords=validation, checked=len(q)+len(validation))
        if test == "adjusted" and noise_info:
            h.update(noise_info)
        if requested_mode != "legacy":
            h.update(requested_signal_mode=requested_mode, signal_mode=selected_mode,
                     signal_screen_n=screen_n if stage==2 else 0)
            if reviewing:
                h.update(initial_signal_mode=initial_mode, signal_review_n=review_counts.get(stage, 0),
                         signal_review=review_events.get(stage), defect_pending=pending_defect)
            if stage==2:
                h.update(signal_features=signal_features.copy(), pilot_error_limit=pilot_limit)
        if schedule is not None:
            # The minimum stage and probe count still determine eligibility.
            limit_used = primary_tol if gate else None
            error = corrected if test == "adjusted" else err
            tolerance_pass = None if not gate else bool(error is not None and error <= limit_used)
            h.update(stage_test=test if gate else None, prediction_tolerance=limit_used,
                     tolerance_pass=tolerance_pass)
        if transfer is not None:
            h.update(transfer)
            if "grid_source_stage" in h:
                h["grid_reduced"] = any(n < h["grid_proposed_n"+a]
                                        for n, a in zip(h["working_shape"], ("y","x")))
                h["grid_mean_dy"], h["grid_mean_dx"] = (
                    length/(n-1) for length,n in zip(grid.lengths[::-1],h["working_shape"]))
        _record_stage(history, h, times, detail_analysis)
        if on_stage:
            on_stage(h)
        if schedule is not None:
            return stable and tolerance_pass is True
        if adaptive:
            return decision is True
        return stable and err is not None and err<=primary_tol

    # Fit the pilot on a physical rectangle, then check both central profiles.
    stage,batches = 1,[]
    pilot_shape = grid.stage_shape(9, budget=INITIAL_LIMIT)
    axes = [_nodes(n,k) for n,k in zip(shape,pilot_shape)]
    values = lattice(*axes)
    pilot = np.vstack(batches)
    tick = perf_counter()
    info = choose_phase(grid,pilot,z[tuple(pilot.T)],phase)
    times["phase"] += perf_counter()-tick
    tick = perf_counter()
    model = _new_ensemble(grid,info,model_id,stride,configs)
    model.fit(pilot,z[tuple(pilot.T)],stage=1)
    times["fit"] += perf_counter()-tick
    surface = _surface(grid.unit_axes(axes),values,3,cubic_backend=stage_cubic)
    label = "pilot spline"
    checkpoint(surface,label,[],None)
    stage,batches = 2,[]
    lines, residuals, profiles = [], [], []
    for axis,n in enumerate(shape):
        u = _nodes(n,max(33,2*int(np.ceil(n/20))+1))
        rc = np.tile(extent//2,(len(u),1))
        rc[:,axis] = u
        read(rc)
        profiles.append(z[tuple(rc.T)])
        residuals.append(_profile_noise(u/(n-1), profiles[-1]))
        lines.append(_line_features(z[tuple(rc.T)]) if len(rc)>=5 else (1,0.,0.,0.))
    q = probes(12 if nominal_limit<4000 else 24)
    read(q)
    err = score(surface,np.vstack(batches))
    label = "pilot verification"
    pilot_limit = schedule[2][0] if schedule is not None else .001
    selected_mode = requested_mode
    if requested_mode in AUTOMATIC_SIGNAL_MODES:
        def classify():
            coords = np.vstack([pilot, *batches])
            return _classify_signal(profiles, lines, values.shape, grid.unit_rc(coords),
                                    z[tuple(coords.T)], err)
        selected_mode, signal_features = classify()
        # When a coherent background could hide an off-axis defect, sample the remaining area.
        # Keep enough room for noise calibration, later checks and continued acquisition.
        if (selected_mode != "defect" and err is not None and err > pilot_limit
                and signal_features["background_scatter"] <= .05
                and min(checks, limit-count()) >= 768):
            screen = _regional_probes(mask, stage, 256)
            if len(screen):
                read(screen)
                screen_n = len(screen)
                checks -= screen_n
                q = np.vstack((q, screen))
                err = score(surface, np.vstack(batches))
                selected_mode, signal_features = classify()
        initial_mode = selected_mode
        if reviewing:
            initial_coords = np.vstack([pilot, *batches])
            pilot_surface = surface
            exact_pilot = (initial_mode == "defect" and err is not None and err < 1.e-10
                           and signal_features["high_band_fraction"] <= .20)
            if selected_mode == "low_frequency" and err is not None and err <= pilot_limit:
                # Do not accept a smooth pilot without a separate check away from known sites.
                fresh = _independent_probes(grid, mask, stage+7, min(80, checks-48, limit-count()-48))
                if len(fresh) >= 24:
                    extra_screen(fresh)
                    selected_mode = evidence(fresh)
                    review_events[stage] = "pilot checked for defects"
                    q = np.vstack((q, fresh))
                    err = score(surface, np.vstack(batches))
                else:
                    review_events[stage] = "insufficient pilot check budget"
        select_mode(selected_mode)
    if adaptive:
        segments = _calibration_lines(shape)
        sites = np.unique(np.vstack(segments), axis=0)
        sites = sites[~mask[tuple(sites.T)]]
        if len(sites)+24 <= min(checks, limit-count()):
            read(sites)
            calibration_n = len(sites)
            checks -= calibration_n
            relative_noise = _relative_noise([z[tuple(rc.T)] for rc in segments], values)
            if relative_noise is not None and not np.isfinite(relative_noise):
                relative_noise = None
        if low_noise_threshold is not None:
            # Select once, before the first convergence test. Missing noise cannot authorize a stop.
            spatial = relative_noise is not None and relative_noise <= low_noise_threshold
            rule = "adaptive_spatial" if spatial else "adaptive"
        if spatial:
            pilot_rms = float(np.sqrt(np.mean(np.abs(values)**2)))
        if relative_noise is not None:
            primary_tol = confirm_tol = min(NRMSE_TARGET, float(np.hypot(base_tol, relative_noise)))
        else:
            primary_tol = confirm_tol = base_tol
    if requested_mode == "legacy":
        pilot_gate = schedule is not None or (err is not None and err < 1.e-10)
    else:
        pilot_gate = selected_mode == "low_frequency" and (
            schedule is not None or (err is not None and err <= pilot_limit))
    if reviewing:
        pilot_gate = pilot_gate and review_counts.get(2, 0) >= 24
    accepted = checkpoint(surface,label,q,err,gate=pilot_gate)
    bw,crest,_,_ = np.array(lines).T
    active = np.array([np.ptp(values,axis=j).any() or crest[j]>0 for j in (0,1)])
    noisy,tail_weight = _profile_policy(lines)
    local = ((max(crest)>4 or noisy) and active.all()
             if selected_mode == "legacy" else selected_mode == "defect")
    symmetric_pilot = selected_mode == "defect" and any(
        np.allclose(values, np.flip(values, axis), rtol=0., atol=1.e-12*np.max(abs(values)))
        for axis in (0, 1))
    original_min_stage = 5 if noisy else 6
    local_min_stage = original_min_stage - int(early_local)
    # Broad spectral tails indicate possible noise. Concentrated curvature favors local refinement.
    # Start one octave coarser for sparse, high-contrast residuals to localize before densifying.
    coarse = local and not noisy and err is not None and err>.2
    rank_est = np.linalg.matrix_rank(values,tol=1.e-5*np.linalg.norm(values))
    # Check both central profiles before allowing spectral smoothing.
    rms = np.sqrt(np.mean(np.abs(values)**2))
    smoothing_shape = grid.stage_shape(33)
    if noise_info is not None:
        denser = any(len(p) > n for p, n in zip(profiles, smoothing_shape))
        smoothing_shape = _continuous_profile_test(grid, profiles, residuals, rms, smoothing_shape, pilot_limit)
        noise_candidate = smoothing_shape is not None
        if denser and noise_candidate:
            noise_info["density_check"] = True
    else:
        noise_candidate = rms>0 and min(residuals)>.005*rms and max(residuals)<.02*rms
    smooth = (selected_mode in ("legacy", "low_frequency") and noise_candidate
              and limit-count()>=np.prod(smoothing_shape)+192 and checks>=192)
    local_start = 3
    resolved_profiles = (adaptive_stage3_grid and not noisy and
                         _resolved_profiles(grid, profiles, residuals, rms, crest))
    if accepted and pilot_gate and not smooth:
        reason = "stable"
    elif previous is None and np.ptp(z[mask])==0 and not smooth:
        reason = "no spectrum"
    else:
        confirm = False
        validation = []
        for stage in range(3,8):
            batches = []
            if checks<2 or limit-count()<2:
                reason = "budget" if controlled else "grid capacity"
                if checks < 2 and (smooth or not controlled):
                    reason = "probe limit"
                break
            if reviewing and stage == 3 and (selected_mode != "defect" or exact_pilot):
                # Limit extra reads on small grids and leave room for future validation.
                room = limit-count()
                allowance = min(1024, checks-768, room//10)
                if exact_pilot or selected_mode == "low_frequency" or signal_features["background_scatter"] <= .05:
                    sites = _review_sites(grid, mask, 45 if noisy else 41, allowance)
                    if len(sites):
                        extra_screen(sites)
                        revised = evidence(sites, allow_frequency_change=not exact_pilot)
                        if exact_pilot and revised == "low_frequency":
                            local = False
                        review_events[stage] = ("spatial check, mode retained" if revised == selected_mode
                                                else f"{selected_mode} -> {revised}")
                        select_mode(revised)
                        smooth = (smooth and selected_mode == "low_frequency"
                                  and limit-count()>=np.prod(smoothing_shape)+192)
            if pending_defect or (selected_mode == "defect" and not local):
                if controlled and limit-count() < 80:
                    reason = "budget"
                    break
                if pending_defect:
                    review_events[stage] = f"{selected_mode} -> defect"
                select_mode("defect")
                pending_defect = False
                local, smooth, confirm = True, False, False
                local_start = stage
                local_min_stage = max(local_min_stage, stage+1)
                original_min_stage = max(original_min_stage, stage+1)
                reason = "stage limit"
            if smooth:
                if stage == 3:
                    axes = [_nodes(n,k) for n,k in zip(shape,smoothing_shape)]
                    reason = "noise check failed"
                    surface, sigma = _smooth_surface(grid.unit_axes(axes), lattice(*axes),
                                                     smoothing=smoothing, noise_info=noise_info,
                                                     cubic_backend=_stage_cubic_backend(cubic_backend, stage))
                    label = "spectral shrinkage" if smoothing != "direct_svd" else "direct SVD shrinkage"
                batch = 192 if stage == 5 else 96
                if limit-count() < batch or checks < batch:
                    reason = "probe limit" if checks < batch else ("budget" if controlled else "grid capacity")
                    break
                q = probes(batch)
                read(q)
                validation.append(q)
                all_q = np.vstack(validation)
                observed = z[tuple(all_q.T)]
                residual = surface(points=grid.unit_rc(all_q))-observed
                signal = np.mean(abs(observed)**2)-sigma**2
                corrected = (np.sqrt(max(0.,np.mean(abs(residual)**2)-sigma**2)/signal)
                             if signal>0 else None)
                # A single extra batch resolves a borderline result on either side of the limit.
                # The fit and the noise estimate stay frozen throughout all checks.
                extend = False
                resolved = True
                if noise_info:
                    threshold = _noise_limit(schedule[stage], noise_info["smoothing_weight"])
                    borderline = (stage >= 4 and signal > 0
                                  and _borderline_noise_test(observed, residual, sigma, threshold))
                    extend = stage == 4 and borderline
                    noise_info.update(confirmation_pending=extend, pooled_checks=len(all_q))
                    if noise_info.get("density_check"):
                        # Extra profile sites cannot certify off-axis detail. Do not let a
                        # concentrated fit or check residual count as uniform noise power.
                        spike = _residual_spike(residual, len(residual))
                        floor = _density_noise_floor(sigma, signal, noise_info["fit_df"], observed)
                        resolved = (not (noise_info["fit_spike"] or spike or borderline)
                                    and corrected is not None and floor is not None
                                    and np.hypot(corrected, floor) <= threshold)
                        noise_info.update(check_spike=spike, density_floor=floor,
                                          density_pass=bool(resolved) if stage >= 4 else None)
                passed = checkpoint(surface,label,q,score(surface,q),sigma,corrected,
                                    gate="smooth" if stage>=4 else None, test="adjusted")
                if pending_defect or stage < 4 or extend:
                    continue
                change = history[-1]["frequency_change"]
                if (resolved and change is not None and change<=FMAX_REL_TOL
                        and (corrected is not None and corrected<=confirm_tol if fixed_limits else passed)):
                    reason = "noise confirmed"
                break
            if confirm:
                q = probes(16 if nominal_limit<4000 else 32)
                read(q)
                err = score(surface,q)
                passed = checkpoint(surface,label,q,err,gate=True,test="confirmation")
                if pending_defect:
                    continue
                delta = history[-1]["frequency_change"]
                if passed or (fixed_limits and delta is not None and delta<=FMAX_REL_TOL
                              and err is not None and err<=confirm_tol):
                    reason = "confirmed"
                    break
                confirm = False
                continue
            stage_cubic = _stage_cubic_backend(cubic_backend, stage)
            transfer = None
            if selected_mode == "low_frequency":
                current = np.asarray(values.shape)
                target = np.minimum(2*current-1, shape)
                if adaptive_stage3_grid:
                    target, transfer = next_grid(current, target)
                if tuple(target)==values.shape:
                    reason = "resolution"
                    break
                if adaptive_stage3_grid and np.any(target < np.minimum(2*current-1, shape)):
                    new_axes = [_refine_smooth_axis(a, k, values, i)
                                for i, (a, k) in enumerate(zip(axes, target))]
                else:
                    new_axes = [_nodes(n,k) for n,k in zip(shape,target)]
                sites = _mesh(*new_axes)
                if np.count_nonzero(~mask[tuple(sites.T)])+32 > limit-count():
                    reason = "budget" if controlled else "grid capacity"
                    break
                axes = new_axes
                values = lattice(*axes)
                surface = _surface(grid.unit_axes(axes),values,3,cubic_backend=stage_cubic)
                label = "low-frequency spline"
                q = probes(32)
                read(q)
                err = score(surface,q)
            elif local:
                compare = False
                scattered_fit = False
                if stage==local_start:
                    base = 45 if noisy else (21 if coarse else 41)
                    # Leave room for fresh checks and local refinement after the first tensor.
                    room = limit - count()
                    if controlled and room < 80:
                        reason = "budget"
                        break
                    tensor_limit = min(room - 64, int(.60 * room)) if controlled else None
                    counts = grid.stage_shape(base, budget=tensor_limit)
                    axes = [_nodes(n,k) for n,k in zip(shape,counts)]
                    if controlled and np.prod(list(map(len,axes)))+64>room:
                        reason = "budget"
                        break
                    values = lattice(*axes)
                else:
                    next_shape = np.minimum(2*np.asarray(values.shape)-1, shape)
                    if tuple(next_shape)==values.shape or (controlled and limit-count()<80):
                        reason = "resolution or budget" if controlled else "resolution"
                        break
                    fine = [_nodes(n,k) for n,k in zip(shape,next_shape)]
                    sharp = abs(values-gaussian_filter(values,.7))
                    priority = zoom(gaussian_filter(sharp,.65),next_shape/values.shape,order=1)
                    nested = [np.isin(new,old) for new,old in zip(fine,axes)]
                    priority[np.ix_(*nested)] = -1
                    # Size the batch by the support of high curvature. Bound work near the noise floor.
                    support = np.count_nonzero(priority>.009*abs(values).max())
                    # At the same pitch, a rectangle can contain more high-curvature cells.
                    span_ratio = (max(next_shape)-1) / (min(next_shape)-1)
                    if noisy:
                        quota = (round(1300*(1+tail_weight)/2) if stage==4
                                 else round(580*tail_weight))
                    elif coarse:
                        quota = int(.48*np.clip(support,360,1750*span_ratio))
                    else:
                        quota = int(np.clip(.45+.15*(max(bw)/30)**2,.45,.65)*np.clip(support,360,2500*span_ratio))
                    quota = min(quota, np.count_nonzero(priority>=0))
                    if controlled:
                        quota = min(limit-count()-64, quota)
                    if symmetric_pilot:
                        # Resolve ties on mirror-symmetric fields by grid index, independent of roundoff.
                        scale = np.max(abs(values))
                        if scale > 0:
                            priority = np.where(priority >= 0, np.round(priority/scale, 10), -1.)
                    idx = np.argsort(-priority.ravel(),kind="stable")[:quota]
                    i,j = np.unravel_index(idx,priority.shape)
                    read(np.column_stack((fine[0][i], fine[1][j])))
                    # Both candidates must use precisely the same readings, before any probes.
                    known = mask[np.ix_(*fine)]
                    observations = z[np.ix_(*fine)][known]
                    degree = 5 if noisy else 3
                    scattered_fit = not noisy and min(next_shape) >= 257
                    compare = (adaptive_order and not scattered_fit and
                               min(checks, limit-count(), mask.size-count()) >= 32)
                    candidates = {}
                    for k in ((3, 5) if compare else (degree,)):
                        updated = _local_transfer(axes, fine, values, k, noisy, stage_cubic)
                        updated[known] = observations
                        candidates[k] = updated
                    axes, values = fine, candidates[degree]
                    transfer = dict(transfer_degree=degree, transfer_nrmse={}, transfer_n=0)
                if compare:
                    fits = {k: _surface(grid.unit_axes(axes), v, 3, cubic_backend=stage_cubic)
                            for k, v in candidates.items()}
                    label = "local spline"
                elif scattered_fit:
                    from scipy.interpolate import CloughTocher2DInterpolator
                    xy = np.argwhere(mask & np.isfinite(z))
                    fit = CloughTocher2DInterpolator(grid.unit_rc(xy),z[tuple(xy.T)])
                    def scattered(shape=None, points=None, fit=fit):
                        if points is not None:
                            return fit(points)
                        return fit(np.linspace(0,1,shape[0])[:,None],np.linspace(0,1,shape[1])[None,:])
                    surface,label = scattered,"local scattered cubic"
                else:
                    surface = _surface(grid.unit_axes(axes),values,3,cubic_backend=stage_cubic)
                    label = "local spline"
                q = probes(32)
                read(q)
                if compare:
                    # Stratified probes select the transfer. Only the other half tests convergence.
                    tune, q = q[::2], q[1::2]
                    scores = {k: score(fit, tune) for k, fit in fits.items()}
                    degree = 5 if scores[5] is not None and scores[5] < scores[3] else 3
                    values, surface = candidates[degree], fits[degree]
                    transfer.update(transfer_degree=degree, transfer_nrmse=scores, transfer_n=len(tune))
                    del fits
                err = score(surface,q)
            else:
                if stage==3:
                    density = np.maximum(19,2*np.ceil(extent/15).astype(int)+1)
                    if max(bw)>15:
                        density = np.maximum(43,2*np.ceil(2.65*bw).astype(int)+1)
                    density = np.maximum(density,4*rank_est+1)
                    if max(bw)>15:
                        density = np.maximum(density,49)
                    density = np.where(active,density,2)
                    if adaptive_stage3_grid:
                        density, transfer = stage3_grid(density)
                else:
                    current = density
                    density = np.where(active,2*np.ceil(density*.7).astype(int)+1,2)
                    if adaptive_stage3_grid:
                        density, transfer = next_grid(current, density)
                bend = .06 if max(density)>48 or (rank_est>=8 and min(bw)<5) else .72
                covered = (stage == 3 and transfer is not None and
                           transfer.get("stage3_grid_reason") in ("covered", "pilot reused"))
                if covered:
                    bend = 0.
                axes = [_nodes(n,d,bend) for n,d in zip(shape,density)]
                y,x = axes
                # Squaring a nonnegative field and wide spectral support can increase rank.
                reserve = 7 if mode=="real" or max(bw)>15 else 4
                rank = min(len(y),len(x),max(10,2*rank_est+reserve))
                fully_measured = covered and not np.any(~mask[np.ix_(y,x)])
                if fully_measured:
                    rank = min(len(y),len(x))
                transpose = not covered and bend<.5 and len(x)==len(y) and min(density)<48
                if transpose:
                    rank = min(rank,max(12,2*rank_est-3))
                    y,x = x,y
                if stage>3:
                    rank = min(len(y),len(x),rank+6)
                cost = 0 if fully_measured else rank*(len(y)+len(x)-rank)
                if controlled and cost+48>limit-count():
                    reason = "budget"
                    break
                inset = 2 if transpose and len(y)>=rank+4 else 0
                rows = np.rint(np.linspace(inset,len(y)-1-inset,rank)).astype(int)
                rest = np.setdiff1d(np.arange(len(y)),rows)
                block = lattice(x,y[rows]).T if transpose else lattice(y[rows],x)
                positive = mode=="real" and np.min(z[mask])>=0
                keep = _cross_columns(block**2 if positive else block, x, rank)
                cols = lattice(x[keep],y[rest]).T if transpose else lattice(y[rest],x[keep])
                # Disjoint checks for interpolation choice and stopping.
                q = probes(32 if nominal_limit<4000 else 48)
                read(q)
                train_check = q[::2]
                candidates = []
                for power in ([False,True] if positive and z[mask].min()>=0 else [False]):
                    p,c = (block**2,cols**2) if power else (block,cols)
                    values = np.empty((len(y),len(x)),dtype=z.dtype)
                    degrees = (3,5,7,9,13,17)
                    if selected_mode == "high_frequency":
                        # Weak singular directions of a noisy intersection can magnify errors.
                        u, singular, vh = np.linalg.svd(p[:,keep], full_matrices=False)
                        floor = min(.05*singular[0], 3*np.median(singular))
                        retained = singular > max(floor, 1.e-9*singular[0])
                        weights = vh[retained].conj().T / singular[retained]
                        transfer_rows = weights @ (u[:,retained].conj().T @ p)
                        values[rows] = p[:,keep] @ transfer_rows
                        values[rest] = c @ transfer_rows
                        if floor > 1.e-4*singular[0] or (relative_noise or 0.) > .001:
                            degrees = (3,5)
                    else:
                        values[rows] = p
                        values[rest] = c @ np.linalg.pinv(p[:,keep],rcond=1.e-11) @ p
                        values[np.ix_(rest,keep)] = c
                    for k in degrees:
                        trial = _surface(grid.unit_axes(axes),values.T if transpose else values,k,power,
                                         cubic_backend=stage_cubic)
                        error = score(trial,train_check)
                        candidates.append((error if error is not None else np.inf,k,trial,power))
                peak = max(np.max(abs(block)), np.max(abs(cols), initial=0.))
                choice, rejected = _select_cross_spline(
                    candidates, grid.unit_axes(axes), peak, shape if selected_mode == "high_frequency" else None)
                err, degree, surface, power = choice
                if rejected:
                    transfer = dict(transfer or {}, rejected_spline_degrees=rejected)
                q = q[1::2]
                err = score(surface,q)
                label = f"cross spline {degree}" + (" power" if power else "")
            gate = not local or stage >= original_min_stage or (stage >= local_min_stage and len(q) >= 16)
            done = checkpoint(surface,label,q,err,transfer=transfer,gate=gate,
                              test="broad spectrum" if noisy and local else "prediction")
            if pending_defect:
                continue
            change = history[-1]["frequency_change"]
            noisy_pass = (fixed_limits and noisy and local and change is not None and change <= FMAX_REL_TOL
                          and err is not None and err <= confirm_tol)
            # An early exit needs both tests on a genuine refinement. Do not freeze a
            # still-changing surface by scheduling a premature confirmation batch.
            if local and stage < original_min_stage:
                if stage < local_min_stage or len(q) < 16 or not (done or noisy_pass):
                    continue
            if done or noisy_pass:
                reason = "stable"
                break
            confirm = (err is not None and err<=confirm_tol
                       and (not adaptive or history[-1]["validation_pass"] is not False))
        if reviewing and batches and history[-1]["stage"] < stage:
            # A spatial screen can leave insufficient room for a full reconstruction batch.
            # Account for these reads without claiming convergence on the previous surface.
            checkpoint(surface, label, np.vstack(batches), None, gate=False)
    if pending_defect:
        reason = "unresolved defect"
    if reuse and surface is checked_surface:
        field = history[-1]["mu_map"].copy(order="K")
        if last_probes is not None:
            idx, predictions = last_probes
            field[idx] = predictions
    else:
        field = surface(shape)
    f = history[-1]["stage_fmax"]
    n = count()
    final = _grid_counts(grid.nx,grid.ny,n)
    kx,ky = [(a-1)/(2*f*b) if f else None for a,b in zip((grid.nx,grid.ny),grid.lengths)]
    final.update(kx=kx,ky=ky,k=min(kx,ky) if f else None)
    if count()!=int(mask.sum()) or sum(h["new_measured"] for h in history)!=n:
        raise RuntimeError("Repeated or unaccounted measurement.")
    times["selection"] = perf_counter()-start-sum(times.values())
    coords = np.vstack(visits)
    return dict(measurement_stats(n,f,*grid.lengths),grid=grid,**grid.metadata(),mode=mode,
        history=history,mask=mask,measured=z,coords=coords,coords_xy=grid.xy(coords),
        stages=np.repeat([h["stage"] for h in history],[h["new_measured"] for h in history]),
        budget=limit if controlled else None,controlled=controlled,stop_reason=reason,phase_info=info,timing=times,
        final_grid=final,frequency_note=None if f else "No usable spectrum",energy_fraction=fraction,
        joint_surface=surface,joint_method=label,cubic_backend=cubic_backend,joint_reuse=reuse,
        early_local=early_local,adaptive_order=adaptive_order,smoothing=smoothing if smooth else None,
        adaptive_stage3_grid=adaptive_stage3_grid,
        smoothing_noise_ratio=history[-1].get("smoothing_noise_ratio"),
        smoothing_weight=history[-1].get("smoothing_weight"),
        requested_signal_mode=requested_mode, signal_mode=selected_mode,
        detected_signal_mode=selected_mode if requested_mode in AUTOMATIC_SIGNAL_MODES else None,
        initial_signal_mode=initial_mode, signal_review_n=sum(review_counts.values()),
        signal_reviews=review_events, defect_pending=pending_defect,
        signal_features=signal_features, signal_screen_n=screen_n,
        requested_joint_stopping=requested_rule, low_noise_threshold=low_noise_threshold,
        joint_stopping=rule, adaptive_tolerance=base_tol if adaptive else None,
        calibration_n=calibration_n, validation_n=sum(h["validation_n"] for h in history),
        estimated_noise_ratio=relative_noise, prediction_tolerance=history[-1]["prediction_tolerance"],
        local_min_stage=local_min_stage if local and not smooth else None,
        accelerated_final=field,scan_order=order,order_scope=scope,
        scan_center=origin,turn_spacing=spacing,order_name=SCAN_ORDER_NAMES[order],model=model)


def _joint_detail(scan, model_id, configs, members, center, policy, rate, target, max_checks):
    """Expose the joint scan through the existing regression, refit and plotting API."""
    grid = scan["grid"]
    hist = scan["history"]
    last = hist[-1]
    # Keep the last check batch out of the initial raw ensemble for paired refit comparisons.
    extra = last["batches"][-1] if last["checked"] else np.empty((0,2),int)
    if last["calibration_n"] and not last["validation_n"] and last["checked"]:
        extra = np.vstack(last["batches"][-2:])
    last.update(n_fmax_extra=len(extra),fmax_groups=[extra] if len(extra) else [])
    if len(extra):
        last["fit_coords"] = last["fit_coords"][:-len(extra)]
    fit = np.vstack([h["fit_coords"] for h in hist])
    clock = scan["timing"]
    stride = max(1,round(min(grid.shape)/np.sqrt(len(fit))))
    tick = perf_counter()
    model = _new_ensemble(grid,scan["phase_info"],model_id,stride,configs)
    model.fit(fit,scan["measured"][tuple(fit.T)],stage=len(hist))
    clock["fit"] += perf_counter()-tick
    tick = perf_counter()
    maps = model.predict_full_map(grid.shape,return_members=members)
    mean,var = maps[:2]
    if members:
        scan["members"] = maps[3]
    clock["predict"] += perf_counter()-tick
    last.update(ensemble_mean=mean,var_map=var,model_name=MODEL_NAMES[model_id])
    cal = calibrate_threshold(grid,fit,scan["measured"][tuple(fit.T)],var,scan["phase_info"],
                              model_id,stride,configs,0.)
    cal.update(mode="joint",note="Ensemble spread ranks probes. Spectrum and check error control stopping.")
    delta = last["frequency_change"]
    scan.update(status="complete",model=model,prediction=mean,variance=var,
        reconstruction=last["mu_map"],fit_stride=stride,threshold_info=cal,final_threshold=0.,
        var_threshold=0.,error_reference={},regression_model=model_id,model_name=MODEL_NAMES[model_id],
        rbf_configs=configs,center_check=True,center_mode=center,center_name="Joint checks",
        center_info=dict(total=0,pilot=0,selected=0,final=0,ratio=None,bank=None,validation={}),
        pilot_fraction=0.,rbf_pilot_tuning=False,threshold_policy=policy,policy_name="Joint convergence",
        dynamic_rate=rate,target_ratio=target,n_fit=len(fit),n_fmax_extra=len(extra),
        last_stats=dict(complexity_map=compute_4th_derivative_score(
            scan["accelerated_final"], spacing=(grid.dx,grid.dy)),joint=True),
        fmax_mode=2,fmax_budget=max_checks,f_max_before=hist[0]["stage_fmax"],
        fmax_pilot_n=len(extra),fmax_limit=max_checks,fmax_check_ratio=last["check_nrmse"],
        fmax_checkpoint=hist[-2]["stage_fmax"],fmax_change_pct=100*delta if delta is not None else None,
        fmax_status=f"Joint scan · {scan['stop_reason']} · {scan['joint_method']}")
    return scan


def _stage_spectrum(result, record, fraction):
    g = result["grid"]
    def estimate(method):
        return measured_grid_stats(result["mask"], result["measured"], *g.lengths,
                                   fraction, method=method)["f_max"]
    if record["stage"] > 1 and not record["new_measured"]:
        prior = result["history"][-1]
        linear, cubic = prior["linear_fmax"], prior["cubic_fmax"]
    else:
        linear, cubic = estimate("linear"), estimate("cubic")
    f = min(linear, cubic) if linear and cubic else None
    record.update(stage_fmax=f, linear_fmax=linear, cubic_fmax=cubic)


def _budget_checkpoint(result, record, reserve, previous, last_error, stable):
    f = record["stage_fmax"]
    linear, cubic = record["linear_fmax"], record["cubic_fmax"]
    limit = _scan_limit(result["grid"], f)
    err = record["check_nrmse"]
    consistent = (f and previous and max(abs(linear-cubic),abs(f-previous)) <= FMAX_REL_TOL*f)
    steady = (consistent and err is not None and last_error is not None and
              err <= NRMSE_TARGET and last_error <= NRMSE_TARGET and
              abs(err-last_error) <= IMPROVEMENT_TOL*max(last_error,1.e-12))
    stable = stable+1 if steady else 0
    saved = min(reserve, int(limit*PROBE_RESERVE))
    record.update(budget=limit,
                  reserved=saved, budget_overrun=max(0,record["cum_measured"]-limit))
    result.update(budget=limit, reserved=saved)
    return f, err, stable


def run_adaptive_stages(shape, mode, base_stride, var_threshold, acquire, *, on_stage=None, budget_control=None,
                        fraction=.99, probe_reserve=0,
                        return_members=False, phase_correction=0, regression_model=1,
                        rbf_configs=None, center_check=False, threshold_cost=2., roughness_guard=3.,
                        threshold_policy=1, dynamic_rate=.5, target_ratio=1.,
                        center_mode=1, pilot_fraction=.25, rbf_pilot_tuning=False,
                        scan_order=0, order_scope="all", scan_center=None, turn_spacing=None, detail_analysis=None):
    """Run up to seven stages for validation or measurement only. The acquire callback returns values only at requested coordinates."""
    detail_analysis = _resolve_detail_analysis(detail_analysis)
    grid = shape if isinstance(shape, ScanGrid) else ScanGrid(shape, X_RANGE, Y_RANGE)
    shape = grid.shape
    H, W = shape
    if mode not in ("real", "complex"):
        raise ValueError("Choose real or complex mode.")
    regression_model = check_regressor(regression_model)
    if regression_model == 2:
        rbf_configs = rbf_settings(rbf_configs)
    if not isinstance(center_check,bool):
        raise ValueError("CENTER_CHECK must be True or False.")
    check_centers(center_mode,pilot_fraction,rbf_pilot_tuning)
    center_info = dict(total=0,pilot=0,selected=0,final=0,ratio=None,
                       bank="original" if regression_model==2 else None,validation={})
    centers = np.empty((0,2),dtype=int)
    clock = dict(phase=0., fit=0., predict=0., selection=0., acquisition=0.)
    phase_correction = check_phase_option(phase_correction)
    controlled = _resolve_budget_control(budget_control)
    if controlled:
        if not (0.5 <= MIN_AVOIDANCE <= TARGET_AVOIDANCE < 1 and 0 <= PROBE_RESERVE < 1
                and INITIAL_LIMIT >= 9 and 0 < fraction <= 1 and PATIENCE >= 1):
            raise ValueError("Invalid avoidance, frequency or stopping configuration")
        if base_stride is None:
            base_stride = grid.initial_stride()
            while ((H-1)//base_stride+1)*((W-1)//base_stride+1) > INITIAL_LIMIT and base_stride < min(shape)-1:
                base_stride = min(min(shape)-1, 2*base_stride)
    base_stride = grid.initial_stride(base_stride)
    var_threshold = check_threshold(var_threshold,threshold_cost,roughness_guard)
    threshold_policy = check_policy(threshold_policy,dynamic_rate,target_ratio)
    clock["calibration"] = clock["feedback"] = 0.

    scan_order, scan_center, turn_spacing = _check_route(grid, scan_order, order_scope, scan_center, turn_spacing)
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
    result.update(center_mode=int(center_mode),center_name=CENTER_NAMES[center_mode] if center_check else "Center checks off",
                  center_info=center_info,pilot_fraction=float(pilot_fraction),rbf_pilot_tuning=rbf_pilot_tuning)
    result.update(regression_model=regression_model, model_name=MODEL_NAMES[regression_model],
                  rbf_configs=rbf_configs if regression_model==2 else None, center_check=center_check,
                  timing=clock, threshold_policy=threshold_policy, policy_name=POLICY_NAMES[threshold_policy],
                  dynamic_rate=float(dynamic_rate),target_ratio=float(target_ratio))
    result.update(controlled=controlled, stop_reason="stage limit", coverage_axes=None)
    f = last_error = None
    stable = 0
    residual = np.zeros(shape)
    room = INITIAL_LIMIT if controlled else mask.size
    for stage in range(1, 8):
        begin = perf_counter()
        if stage == 1:
            row, col = np.mgrid[0:H:base_stride, 0:W:base_stride]
            coords = np.column_stack((row.ravel(), col.ravel()))
            if controlled and len(coords) > room:
                raise ValueError("Initial grid exceeds INITIAL_LIMIT. Increase stride or disable budget control.")
            stats = dict(curr_stride=base_stride, n_candidates=len(coords), n_skipped_by_var=0)
        else:
            # Compute fourth derivatives and local FFTs for candidate selection from the phase-corrected ensemble mean.
            candidate_mean = model.kernel_mean if isinstance(model, (PhaseKNNEnsemble, MultiRBFEnsemble)) else mean
            coords, stats = select_adaptive_candidates(
                candidate_mean, variance, distance, mask, stage, base_stride, var_threshold, spacing=spacing
            )

        before = room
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
                ids = ids[:room]
                pilot = centers[ids]
                room -= len(pilot)
                center_info["pilot"] = len(pilot)
                pilot_perm, pilot_step = _route_indices(grid, pilot, scan_order, scan_center, turn_spacing, slot_mask)
                pilot_visit = pilot[pilot_perm]
                clock["selection"] += perf_counter()-begin
                begin = perf_counter()
                raw = acquire(stage, pilot_visit)
                clock["acquisition"] += perf_counter()-begin
                begin = perf_counter()
                if raw is None:
                    raise RuntimeError("Adaptive cell-center sampling requires a synchronous response for the pilot batch.")
                pilot_values = _in_fit_order(raw, pilot_perm)
                if (pilot_values.shape!=(len(pilot),) or not np.isfinite(pilot_values).all()
                        or np.iscomplexobj(pilot_values)!=(mode=="complex")):
                    raise ValueError("Each pilot point requires one finite value matching the measurement mode.")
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
                # Use the selected RBF settings for the full model at the end of stage 2 as well.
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
        if controlled and stage > 1:
            blocked = mask.copy()
            blocked[tuple(pilot_visit.T)] = True
            extra = np.empty((0,2),int)
            if stage == 2:
                extra = _frequency_check_points(blocked, min(32, room, int((~blocked).sum())))
            if stage == 3:
                axes, lattice = _coverage(mask, f, grid.lengths, room)
                if axes is not None:
                    result["coverage_axes"] = axes
                    extra = lattice
            blocked[tuple(extra.T)] = True
            coords = coords[~blocked[tuple(coords.T)]]
            coords = np.vstack((extra, _prioritize(coords,room-len(extra),stats,variance,
                                                    distance,residual,shape)))
            if stage == 2 and len(centers):
                center_info["selected"] = int(np.isin(np.ravel_multi_index(centers.T,shape),
                    np.ravel_multi_index(np.vstack((pilot_visit,coords)).T,shape)).sum())
                checked = min(checked,center_info["selected"])
        # Compute the route only after the pilot readings determine the next batch.
        perm, step = _route_indices(grid, coords, scan_order, scan_center, turn_spacing, slot_mask)
        requested = coords[perm]
        clock["selection"] += perf_counter()-begin
        begin = perf_counter()
        batch = (np.empty(0,dtype=readings.dtype) if pilot_values is not None and not len(coords)
                 else acquire(stage, requested))
        clock["acquisition"] += perf_counter()-begin
        if batch is None:
            if pilot_values is not None:
                raise RuntimeError("Adaptive cell-center sampling requires a synchronous response.")
            # Exclude unanswered requests from the cumulative measurements and final statistics.
            return dict(result, status="waiting", pending_stage=stage, requested_coords=requested,
                        requested_xy=grid.xy(requested), coords=visit_coords, coords_xy=grid.xy(visit_coords),
                        stages=stages, n_measured=len(measured_coords))
        visits = np.vstack((pilot_visit, requested)) if len(pilot_visit) else requested
        visit_coords = np.vstack((visit_coords, visits))
        values = _in_fit_order(batch, perm)
        if values.shape != (len(coords),) or not np.isfinite(values).all():
            raise ValueError(f"Stage {stage} requires one finite measurement per requested coordinate.")
        if pilot_values is not None:
            if len(values) and np.iscomplexobj(values)!=(mode=="complex"):
                raise ValueError("Stage 2 readings do not match the measurement mode.")
            coords = np.vstack((pilot,coords))
            values = np.concatenate((pilot_values,values))
        check_error = None
        if controlled and stage > 1 and len(coords):
            delta = np.abs(values-mean[tuple(coords.T)])
            check_error = _relative_error(mean[tuple(coords.T)], values)
            residual[tuple(coords.T)] = delta
            residual = gaussian_filter(residual, max(1,stats["curr_stride"]/2))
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
                raise ValueError(f"Stage {stage} readings do not match {mode} mode.")
            if stage == 1:
                begin = perf_counter()
                info = choose_phase(grid, coords, values, phase_correction)
                result["phase_info"] = info
                model = _new_ensemble(grid,info,regression_model,base_stride,rbf_configs)
                clock["phase"] += perf_counter()-begin
            positions = tuple(coords.T)
            readings[positions] = values
            mask[positions] = True
            # Preserve the original candidate order for fitting so neighbor ties and subsampling remain consistent.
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

        # If a stage adds no new measurements, keep the model and continue to the next stage.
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
        record.update(check_nrmse=check_error, available=before if controlled else None)
        tick = perf_counter()
        _stage_spectrum(result,record,fraction)
        if controlled:
            f,last_error,stable = _budget_checkpoint(result,record,probe_reserve,f,last_error,stable)
            room = max(0,result["budget"]-result["reserved"]-len(measured_coords))
        clock["budget"] = clock.get("budget",0.) + perf_counter()-tick
        _record_stage(history, record, clock, detail_analysis)
        if on_stage is not None:
            on_stage(record)
        if controlled and (not room or (EARLY_STOPPING and stable >= PATIENCE and stage >= 3)):
            result["stop_reason"] = "budget" if not room else "stable"
            break

    if return_members:
        result["members"] = maps[3]
    center_info["final"] = int(mask[tuple(centers.T)].sum())
    history[-1]["ensemble_mean"] = mean
    history[-1]["model_name"] = result["model_name"]
    return dict(result, status="complete", coords=visit_coords, coords_xy=grid.xy(visit_coords), stages=stages,
                n_measured=len(measured_coords), prediction=mean, reconstruction=recon,
                variance=variance, last_stats=stats, model=model)


# Spatial frequency of the measured field and uniform sampling grids


class FrequencyUnavailable(ValueError):
    """The scan is valid but has too little spectral information to define a comparison grid."""


def estimate_f_max(measured_mask, measured_values, Lx, Ly, energy_fraction=0.99, *, method="linear"):
    """Estimate the effective maximum spatial frequency (cycles per unit) from readings in mask order."""
    field = _interpolate_field(measured_mask,measured_values,Lx,Ly,energy_fraction,method)
    return _grid_f_max(field, Lx, Ly, energy_fraction)


def _interpolate_field(measured_mask, measured_values, Lx, Ly, energy_fraction, method):
    H, W = measured_mask.shape
    rows, cols = np.nonzero(measured_mask)
    dtype = np.complex128 if np.iscomplexobj(measured_values) else np.float64
    values = np.asarray(measured_values, dtype=dtype)
    if min(H, W) < 3 or not (Lx > 0 and Ly > 0 and 0 < energy_fraction <= 1):
        raise ValueError("Check the grid size, positive axis lengths and energy fraction in (0, 1].")
    if values.shape != rows.shape or not np.isfinite(values).all():
        raise ValueError("Supply one finite reading per measured location.")

    # Interpolate in the unit square. The subsequent FFT uses physical spacing.
    x = np.linspace(0, 1, W)
    y = np.linspace(0, 1, H)
    points = np.column_stack((x[cols], y[rows]))
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        raise FrequencyUnavailable("2D interpolation requires at least three noncollinear samples.")
    if np.all(values == values[0]):
        raise FrequencyUnavailable("Constant readings have no positive frequency to estimate.")

    # Zero filling would introduce the sampling pattern into the spectrum.
    field = griddata(points, values, (x[None, :], y[:, None]), method=method)
    r, c = np.nonzero(np.isnan(field))
    if r.size:
        field[r, c] = griddata(points, values, (x[c], y[r]), method="nearest")

    if method == "cubic":
        field[measured_mask] = values
    return field


def estimate_ground_truth_f_max(field, Lx, Ly, energy_fraction=0.99):
    """Compute the effective maximum frequency directly from the complete final-grid reference."""
    field = np.asarray(field, dtype=np.complex128 if np.iscomplexobj(field) else np.float64)
    if field.ndim != 2 or min(field.shape) < 3 or not np.isfinite(field).all():
        raise ValueError("Ground truth must be a finite 2D array with at least three points per axis.")
    if not (np.isfinite(Lx) and np.isfinite(Ly) and Lx > 0 and Ly > 0 and 0 < energy_fraction <= 1):
        raise ValueError("Use positive axis lengths and an energy fraction in (0, 1].")
    if np.all(field == field.flat[0]):
        raise FrequencyUnavailable("A constant reference has no positive frequency to estimate.")
    return _grid_f_max(field, Lx, Ly, energy_fraction)


def _grid_f_max(field, Lx, Ly, energy_fraction, *, radial_order=None):
    """For both inputs, remove the weighted mean, apply a Hann window and accumulate radial energy from a 2D FFT."""
    freq,cumulative = _radial_energy(field, Lx, Ly, radial_order=radial_order)
    return float(freq[np.searchsorted(cumulative, energy_fraction*cumulative[-1])])


def _radial_order(shape, Lx, Ly):
    """Compute the fixed frequency radii and their permutation for one input grid."""
    H, W = shape
    fx = np.fft.fftfreq(W, d=Lx / (W - 1))
    fy = np.fft.fftfreq(H, d=Ly / (H - 1))
    freq = np.hypot(fx[None, :], fy[:, None]).ravel()
    order = np.argsort(freq)
    return freq[order], order


def _radial_energy(field, Lx, Ly, *, radial_order=None):
    H, W = field.shape
    window = np.outer(np.hanning(H), np.hanning(W))
    centered = field - np.average(field, weights=window)
    power = np.abs(np.fft.fft2(centered * window)) ** 2
    power[0, 0] = 0.0

    if radial_order is None:
        radial_order = _radial_order(field.shape, Lx, Ly)
    freq, order = radial_order
    cumulative = np.cumsum(power.ravel()[order])
    if not np.isfinite(cumulative[-1]):
        raise FrequencyUnavailable("Spectral energy overflow prevents estimation of f_max.")
    if cumulative[-1] <= 0:
        raise FrequencyUnavailable("No signal energy remains after windowing.")
    return freq, cumulative


def _grid_counts(nx, ny, n_measured):
    """Count grid points and compute the measured fraction."""
    total = nx * ny
    ratio = n_measured / total
    return {
        "nx": nx, "ny": ny, "total": total,
        "n_avoided": total - n_measured,
        "ratio": ratio, "measurement_ratio": ratio, "avoidance_ratio": 1.0 - ratio,
    }


def uniform_grid_stats(f_max, n_measured, Lx, Ly, k=1):
    """Count uniform grid points including both endpoints and compute the measured fraction."""
    if not (f_max > 0 and k > 0 and Lx > 0 and Ly > 0):
        raise ValueError("f_max, k, Lx and Ly must be positive.")
    samples_per_unit = 2 * k * f_max
    nx = _axis_count(Lx, samples_per_unit)
    ny = _axis_count(Ly, samples_per_unit)
    return dict(_grid_counts(nx, ny, n_measured), k=k, spacing=1 / samples_per_unit)


def measurement_stats(n_measured, f_max, Lx, Ly):
    """Compare with a uniform grid at k=10. Avoidance is negative if the scan exceeds that count."""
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
    """Use the same measured f_max to compute per-axis oversampling factors and the k=10 grid."""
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
        # With both endpoints included, N points span N-1 intervals.
        kx = (nx - 1) / (2 * frequency * Lx)
        ky = (ny - 1) / (2 * frequency * Ly)
        final_grid.update(kx=kx, ky=ky, k=min(kx, ky))
    return dict(measurement_stats(values.size, frequency, Lx, Ly), final_grid=final_grid, frequency_note=note)

def _check_fmax(mode, budget):
    if not _integer(mode) or mode not in (0, 1, 2):
        raise ValueError("Set FMAX_MODE to 0 (linear), 1 (cubic) or 2 (adaptive).")
    if not _integer(budget) or budget < 0:
        raise ValueError("FMAX_BUDGET must be a nonnegative integer.")


def _frequency_check_points(mask, count):
    # Stratify unmeasured locations in row-major order and sample once per stratum to avoid regular grid alignment.
    pool = np.flatnonzero(~mask)
    rng = np.random.default_rng(42)
    idx = ((np.arange(count) + rng.random(count)) * len(pool) / count).astype(int)
    return np.column_stack(np.unravel_index(pool[idx], mask.shape))


def _frequency_candidates(mask, readings, step, count):
    """Refine sparse high-contrast features while reserving part of each batch for large gaps."""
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
    # Retain 30% weight at the window edges. Longer edges cover a wider search region.
    window = np.prod(np.sin(mid*np.pi/(np.array(mask.shape)-1))**2, axis=1)
    score = np.abs(z[i]-z[j]) * (.3 + .7*window) * np.sqrt(length)
    gaps = count // 20
    choose = np.r_[np.argsort(-score)[:count-gaps], np.argsort(-length)[:gaps]]
    return np.unique(mid[choose], axis=0)


def _frequency_probes(scan, acquire, budget):
    """Acquire extra readings after fitting, independently of ground truth. Preserve the visit order within each batch."""
    grid, mask, z = scan["grid"], scan["mask"], scan["measured"]
    h = scan["history"][-1]
    groups, visits = [], []
    remaining = min(int(budget), int(np.ceil(mask.size*.01)), mask.size-scan["n_measured"])
    scan["fmax_limit"] = remaining
    if not remaining:
        scan["fmax_status"] = "No budget for additional probes" if not budget else "All points measured"
        return
    cmask = (_cell_center_mask(grid, scan["history"][0]["stride"], scan["center_check"])
             if scan["order_scope"] == "centers" else None)
    step = np.array([grid.dy, grid.dx])
    step /= step.max()
    def measure(q):
        ij = tuple(q.T)
        if mask[ij].any() or len(np.unique(q,axis=0)) != len(q):
            raise RuntimeError("Duplicate frequency probe coordinates.")
        perm, _ = _route_indices(grid, q, scan["scan_order"], scan["scan_center"], scan["turn_spacing"], cmask)
        start = perf_counter()
        values = _in_fit_order(acquire(h["stage"], q[perm]), perm)
        scan["timing"]["acquisition"] += perf_counter()-start
        if (values.shape != (len(q),) or not np.isfinite(values).all()
                or np.iscomplexobj(values) != (scan["mode"]=="complex")):
            raise ValueError("Check the number, data type and finiteness of the frequency probe readings.")
        mask[ij], z[ij] = True, values
        groups.append(q)
        visits.append(q[perm])
        return values

    n = min(remaining, 128, max(12, remaining//8))
    q = _frequency_check_points(mask, n)
    # Predict using only data available before probing. Use the nearest value at the boundary.
    xy = grid.unit_rc(np.argwhere(mask))
    pred = griddata(xy, z[mask], grid.unit_rc(q), method="cubic")
    exterior = ~np.isfinite(pred)
    if exterior.any():
        pred[exterior] = griddata(xy, z[mask], grid.unit_rc(q[exterior]), method="nearest")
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
    scan.update(fmax_pilot_n=n, fmax_check_ratio=ratio, fmax_status="Finished after initial checks")
    if ratio > .05:
        scan["fmax_status"] = "Local refinement" if remaining else "Probe budget exhausted"
        for i, size in enumerate(np.array_split(np.arange(remaining), 12)):
            if not len(size):
                break
            # Use the estimate near 75% of the budget to check convergence.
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
                stages=np.r_[scan["stages"],np.full(len(added),h["stage"],int)],
                n_measured=total, n_fmax_extra=len(added))
    h.update(new_coords=np.vstack((h["new_coords"],added)), fmax_groups=groups,
             new_measured=h["new_measured"]+len(added),cum_measured=total,n_fmax_extra=len(added))
    # Update the model and reconstruction according to FMAX_REFIT after probing.
    # Preserve the pre-probe map referenced by the stage diagnostics.
    scan["reconstruction"] = scan["reconstruction"].copy()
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
                fmax_change_pct=None, fmax_status=("Linear interpolation" if not mode else "Cubic interpolation"))
    if scan.get("controlled"):
        budget = min(budget,max(0,scan["budget"]-scan["n_measured"]))
    if mode == 2:
        _frequency_probes(scan, acquire, budget)
    scan.update(prior if mode==0 else stats("cubic"))
    chk, final = scan["fmax_checkpoint"], scan["f_max"]
    if chk and final:
        scan["fmax_change_pct"] = 100*abs(final-chk)/chk
        if scan["fmax_change_pct"] > 5:
            scan["fmax_status"] += " (late change > 5%)"
    scan["timing"]["frequency"] = max(0.,perf_counter()-start-(scan["timing"]["acquisition"]-old_io))




def image_components(z):
    """Split complex data into amplitude and phase. Mask phase where amplitude is zero."""
    if np.iscomplexobj(z):
        amplitude = np.abs(z)
        return {"Amplitude": amplitude, "Phase": np.where(amplitude > 0, np.angle(z), np.nan)}
    return {"Value": z}


def component_spreads(members):
    """Compute ensemble standard deviations for amplitude and circular phase (rad)."""
    amplitude = np.abs(members)
    valid = amplitude > 0
    unit = np.divide(members, amplitude, out=np.zeros_like(members), where=valid)
    count = valid.sum(axis=0)
    resultant = np.abs(unit.sum(axis=0)) / np.maximum(count, 1)
    # Exclude undefined directions and locations with fewer than two valid phases.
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
    """Store input-grid kx, ky, k and ratios in final_grid. Retain the reference grid metrics for comparison."""
    if result["status"] != "complete":
        raise ValueError("Measurement avoidance is available only after the scan has finished.")
    if result.get("raster_scan"):
        keys = ("option", "scan_mode", "scan_order", "order_name", "turn_spacing", "route_s",
                "n_measured", "fresh_reads", "avoidance_pct", "acquisition_s",
                "independent_reference", "rmse_final_grid", "nrmse_final")
        row = {key: result[key] for key in keys if key in result}
        row.update(method=SCAN_ORDER_KEYS[result["scan_order"]], value_type=result["mode"],
                   scan_center_x=result["scan_center"][0], scan_center_y=result["scan_center"][1],
                   ny=result["grid"].ny, nx=result["grid"].nx,
                   seconds_per_point=result["acquisition_s"]/result["n_measured"])
        return row
    keys = ("has_ground_truth", "mode", "source", "shape", "final_grid",
            "x_range", "y_range", "spacing", "lengths", "energy_fraction",
            "oversampling_factor", "f_max", "frequency_note", "grid_k10", "n_total", "n_measured",
            "n_avoided", "measurement_ratio", "avoidance_ratio")
    summary = {key: result[key] for key in keys}
    summary.update(audit=result.get("audit"),stop_reason=result.get("stop_reason"))
    summary["k"] = summary["oversampling_factor"]
    for key in ("requested_signal_mode","signal_mode","detected_signal_mode","signal_screen_n","signal_features",
                "initial_signal_mode","signal_review_n","signal_reviews","defect_pending",
                "early_local","adaptive_order","adaptive_stage3_grid","local_min_stage","smoothing",
                "requested_joint_stopping","low_noise_threshold","joint_stopping","adaptive_tolerance",
                "estimated_noise_ratio","prediction_tolerance","smoothing_noise_ratio","smoothing_weight",
                "calibration_n","validation_n",
                "n_train_final","fmax_refit","refit_kind","refit_fit_s","refit_map_s",
                "f_max_before", "n_fit", "n_fmax_extra", "fmax_mode", "fmax_budget", "fmax_limit",
                "fmax_check_ratio", "fmax_pilot_n", "fmax_change_pct", "fmax_status", "fmax_checkpoint",
                "option", "scan_mode", "function_name", "var_threshold", "threshold_info", "threshold_policy", "policy_name", "final_threshold",
                "error_reference", "target_ratio", "dynamic_rate", "antenna", "n_reference_extra", "phase_info",
                "regression_model", "regression_scaling", "model_name", "rbf_configs", "center_check", "center_mode", "center_name", "center_info", "pilot_fraction", "rbf_pilot_tuning", "timing", "compute_s"):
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
            return "Unavailable" + (f" ({note})" if note else "")
        return f"{value:.6f} {unit}"
    parts = [f"Measured f_max = {hz(measured, measured_note)}"]
    if has_truth:
        parts.append(f"Ground-truth f_max = {hz(truth, truth_note)}")
        if measured is not None and truth is not None and truth > 0:
            parts.append(f"Absolute relative error {100*abs(measured-truth)/truth:.2f}%")
    parts.append(f"Cumulative energy {fraction:.2%}")
    return "  |  ".join(parts)


def format_fmax_stats(stats):
    """Format the estimated and reference frequencies for one configuration."""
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
            lines.append(f"Simulated {antenna['label']}  |  {freq:g} GHz")
            detail = antenna["detail"]
        elif antenna["kind"] == "array":
            rows, cols = antenna["shape"]
            theta, phi = antenna["steer_deg"]
            lines.append(f"Simulated antenna array  |  {rows} rows × {cols} columns  |  {freq:g} GHz"
                         f"  |  Element spacing {antenna['spacing_m']*1000:.3f} mm  |  Steering θ={theta:g}°, φ={phi:g}°")
            detail = f"Current moment per element {antenna['moment_am']:g} A·m"
        elif antenna["kind"] == "dipole":
            lines.append(f"Simulated single dipole  |  y-oriented  |  {freq:g} GHz")
            detail = f"Current moment {antenna['moment_am']:g} A·m"
        else:
            width, height = antenna["size_m"]
            lines.append(f"Simulated rectangular aperture  |  Width {width:g} m × height {height:g} m  |  {freq:g} GHz")
            detail = f"Aperture amplitude {antenna['field_v_m']:g} V/m"
        lines.append(f"Reference center {antenna['center_m']} m  |  Scan plane z={antenna['z_m']:g} m"
                     f"  |  {detail}  |  Ey (V/m)")
    if "x_range" in stats:
        x0, x1 = stats["x_range"]
        y0, y1 = stats["y_range"]
        dx, dy = stats["spacing"]
        unit = " (m)" if antenna else ""
        lines.append(f"Scan range{unit}  x=[{x0}, {x1}], y=[{y0}, {y1}]  |  dx={dx:.8g}, dy={dy:.8g}")
    if "var_threshold" in stats:
        var_unit = " (V/m)²" if antenna else ""
        label = "Calibrated from initial samples" if stats.get("threshold_info",{}).get("mode")=="auto" else "Fixed"
        lines.append(f"Initial threshold  {stats['var_threshold']:.7g}{var_unit}  ({label}, VAR_THRESHOLD)")
        if "final_threshold" in stats:
            lines.append(f"Threshold policy  {stats['policy_name']}  |  Final threshold  {stats['final_threshold']:.7g}{var_unit}")
    lines.append(format_fmax_stats(stats))
    lines.append(f"Measured points  {stats['n_measured']:,}")
    if final_grid is not None:
        lines.append("")
        lines.append(f"Final grid (input)  nx={final_grid['nx']:,}, ny={final_grid['ny']:,}"
                     f"  |  {final_grid['total']:,} points total")
        if final_grid["k"] is None:
            lines.append("Input grid oversampling factors kx, ky and k are unavailable.")
        else:
            lines.append(f"Input grid oversampling factors  kx={final_grid['kx']:.4f}, ky={final_grid['ky']:.4f}"
                         f"  |  Common k={final_grid['k']:.4f}")
        lines.append(f"Measured fraction {final_grid['measurement_ratio']:.4%}"
                     f"  |  Final grid avoidance {final_grid['avoidance_ratio']:.4%}"
                     f"  |  {final_grid['n_avoided']:,} unmeasured points")
    lines.append("")
    if grid_k10 is None:
        lines.append(f"Measurement and avoidance rates are unavailable for the k={k_ref} grid.")
    else:
        difference = stats["n_avoided"]
        label = "Points avoided" if difference >= 0 else "Points above reference"
        lines.append(f"Uniform k={k_ref} comparison grid  {grid_k10['nx']:,} × {grid_k10['ny']:,} = {grid_k10['total']:,} points")
        lines.append(f"Measured fraction {grid_k10['measurement_ratio']:.4%}"
                     f"  |  Measurement avoidance at k={k_ref}  {grid_k10['avoidance_ratio']:.4%}"
                     f"  |  {label} {abs(difference):,}")
    if stats.get("has_ground_truth"):
        lines.append("")
        unit = " V/m" if antenna else ""

        def fmt(value, suffix=unit):
            return f"{value:.6g}{suffix}" if value is not None else "Unavailable"

        def append_errors(label, total, scores, unseen, restored):
            lines.append(f"{label}  |  Full-grid prediction RMSE {fmt(total)}  |  Reconstruction RMSE {fmt(restored)}")
            for name, score in scores.items():
                label = "Amplitude" if antenna and name == "Value" else name
                suffix = " rad" if name == "Phase" else unit
                line = f"  {label}  |  Full-grid prediction RMSE {fmt(score, suffix)}"
                if unseen is not None:
                    line += f"  |  Unmeasured-point RMSE {fmt(unseen[name], suffix)}"
                lines.append(line)

        append_errors("Final grid", stats.get("rmse_final_grid"), stats["ensemble_rmse"],
                      stats.get("unmeasured_rmse"), stats.get("reconstruction_rmse"))
        if stats.get("rmse_k10") is not None:
            append_errors(f"k={k_ref} grid", stats["rmse_k10"], stats["ensemble_rmse_k10"],
                          stats["unmeasured_rmse_k10"], stats["reconstruction_rmse_k10"])
            lines.append(f"  Measured points on the k={k_ref} grid  {stats['n_measured_on_k10']:,}"
                         f"  |  Extra reference evaluations  {stats['n_reference_extra_k10']:,} (excluded from the measurement count)")
        elif "k10_note" in stats:
            lines.append(f"k={k_ref} grid RMSE unavailable  |  {stats['k10_note']}")
    return "\n".join(lines)

def _has_stage_changes(scan):
    """Use the diagnostics actually recorded, even if the configuration has since changed."""
    rows = scan.get("history") or scan.get("progress")
    return bool(rows) and "delta_s_pct" in rows[0]


def _stage_change_fields(record):
    if "delta_s_pct" not in record:
        return {}
    return {key: record[key] for key in STAGE_CHANGE_LABELS}


def stage_metrics(scan, snapshots):
    """Score frozen reconstructions only after acquisition, on one fixed input grid."""
    rows = []
    for stage, count, frequency, field in snapshots:
        row = dict(step=f"S{stage}", measured=count, f_max=frequency)
        h = scan["history"][stage-1]
        row.update(_stage_change_fields(h))
        if "joint_surface" in scan:
            row.update(method=h["method"], frequency_change=h["frequency_change"],
                       check_error=h["check_nrmse"])
        if scan["has_ground_truth"]:
            row["nrmse"] = _relative_error(field, scan["ground_truth"])
        rows.append(row)
    final = dict(step="Final", measured=scan["n_measured"], f_max=scan["f_max"])
    if _has_stage_changes(scan):
        final.update(dict.fromkeys(STAGE_CHANGE_LABELS))
    if "joint_surface" in scan:
        final["method"] = scan["joint_method"]
    if scan["has_ground_truth"]:
        final["nrmse"] = scan["audit"]["nrmse_final"]
    return rows + [final]


def plot_stage_metrics(scan):
    """Compare the measured spectrum and reconstruction error without any sensor calls."""
    rows = scan["progress"]
    known = scan["has_ground_truth"]
    fig, axes = plt.subplots(2 if known else 1, 1, sharex=True, squeeze=False,
                             figsize=(9, 5.6 if known else 3.4), constrained_layout=True)
    x = np.arange(len(rows))
    def series(ax, key, label, color, factor=1):
        y = np.array([r[key] for r in rows], dtype=float)*factor
        ax.axvspan(x[-1]-.45, x[-1]+.45, color="#edf1f6")
        ax.plot(x, y, "o-", color=color, lw=2)
        for i,v in enumerate(y):
            if np.isfinite(v):
                ax.annotate(f"{v:.4g}", (i,v), xytext=(0,7), textcoords="offset points",
                            ha="center", color=color, fontsize=9)
            else:
                ax.text(i,.45,"N/A", transform=ax.get_xaxis_transform(),ha="center")
        ax.set_ylabel(label)
        ax.margins(y=.28)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
    top = axes[0,0]
    series(top, "f_max", f"f_max ({'cycles/m' if scan.get('antenna') else 'cycles/unit'})", "#135da6")
    if known:
        ref = scan["f_max_truth"]
        if ref is not None:
            top.axhline(ref, ls="--", lw=1, color="#374151")
            top.set_title(f"Reference f_max = {ref:.5g}  (dashed)", fontsize=10)
        series(axes[1,0], "nrmse", "Input grid NRMSE (%)", "#b44111", 100)
    axes[-1,0].set_xticks(x, [f"{r['step']}\n{r['measured']:,}" for r in rows])
    axes[-1,0].set_xlabel("Stage / cumulative measurements     ·     Final includes probes and final interpolation")
    fig.suptitle(f"{scan['option']}  {scan['function_name']}   /   {scan['model_name']}   /   {scan['mode']}")
    return fig


def stage_change_rows(scan):
    """Report consecutive acquisition stages only, before final probes and refitting."""
    if not _has_stage_changes(scan):
        return []
    stages = [row for row in scan["progress"] if row["step"] != "Final"]
    columns = stage_change_columns(scan["mode"])
    return [dict(from_stage=prev["step"], to_stage=curr["step"],
                 new=curr["measured"] - prev["measured"], cumulative=curr["measured"],
                 **{key: curr[key] for key, _ in columns})
            for prev, curr in zip(stages, stages[1:])]


def plot_stage_changes(scan):
    """Plot adjacent-stage changes. Final postprocessing is not an acquisition stage."""
    if not _has_stage_changes(scan):
        return None
    rows = [row for row in scan["progress"] if row["step"] != "Final"]
    columns = stage_change_columns(scan["mode"])
    fig, axes = plt.subplots(len(columns), 1, sharex=True, squeeze=False,
                             figsize=(9, 1.3 + 2.1 * len(columns)), constrained_layout=True)
    x = np.arange(len(rows))
    for ax, (key, label), color in zip(axes[:, 0], columns, ("#205a9b", "#00796b", "#aa4b12")):
        y = np.array([row[key] for row in rows], dtype=float)
        ax.plot(x, y, "o-", color=color, lw=2, clip_on=False, zorder=3)
        for i, value in enumerate(y):
            if np.isfinite(value):
                ax.annotate(f"{value:.4g}", (i, value), xytext=(0, 7), textcoords="offset points",
                            ha="center", color=color, fontsize=9, zorder=4,
                            bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
            else:
                ax.text(i, .45, "N/A", transform=ax.get_xaxis_transform(), ha="center", color="#667085")
        ax.set_ylabel(label)
        ax.margins(y=.28)
        ax.set_xlim(-.35, len(rows) - .65)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xticks(x, [f"{row['step']}\n{row['measured']:,}" for row in rows])
    axes[-1, 0].set_xlabel("Stage / cumulative measurements")
    fig.suptitle(f"Change from the previous stage  ·  Case {scan['option']}  ·  "
                 f"{scan['model_name']}  ·  {scan['mode']}")
    return fig


def plot_frequency_diagnostics(scan):
    """Plot original locations, frequency probes and energy above each frequency using cached readings."""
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
    extra_label = "Final checks" if scan.get("joint_stopping") in ADAPTIVE_RULES else "Frequency checks"
    for m,color,label in ((before,"#526D8E","Initial training"),(extra,brown,extra_label)):
        if m.any():
            xy = g.xy(np.argwhere(m))
            a.scatter(*xy.T,s=max(2,min(12,15000/len(xy))),color=color,alpha=.88,
                      linewidths=0,label=f"{label}   {len(xy):,}",rasterized=True)
    a.set(xlabel="x",ylabel="y")
    g.set_axes(a)
    if scan.get("antenna"):
        a.set(xlabel="x (m)",ylabel="y (m)")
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
    if "joint_surface" in scan and scan["f_max"] is not None:
        line(scan["history"][0]["mu_map"],"Pilot",brown,"-")
        line(scan["joint_spectrum"],"Final checks",teal,"-")
    for m,method,cut,name,col in ((before,"linear",scan["f_max_before"],"Original",brown),
                                (scan["mask"],"cubic",scan["f_max"],"Updated",teal)):
        if "joint_surface" in scan or cut is None or (method=="cubic" and not scan["fmax_mode"]):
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



REFIT_LABELS = {0:"No refit", 1:"Full refit", 2:"Adaptive refit"}


def _check_refit(choice, compare):
    if not _integer(choice) or choice not in REFIT_LABELS:
        raise ValueError("Set FMAX_REFIT to 0, 1 or 2.")
    if not isinstance(compare, bool):
        raise ValueError("COMPARE_REFIT must be True or False.")


def _refit_kind(scan, requested):
    if not requested or not scan["n_fmax_extra"]:
        return 0
    # Choose kernels using the same probe criterion as the scan, without ground truth or function IDs.
    if (requested == 2 and scan["regression_model"] == 2 and
            (scan["fmax_check_ratio"] or 0.) > .05 and scan["history"][0]["stride"] >= 4):
        return 2
    return 1


def _fit_with_probes(scan, kind, want_members):
    """Keep the training and probe batch order without calling the instrument or the reference function."""
    start = perf_counter()
    hist = scan["history"]
    rc = np.vstack([h["fit_coords"] for h in hist]+hist[-1]["fmax_groups"])
    if (len(rc)!=scan["n_measured"] or not scan["mask"][tuple(rc.T)].all()
            or len(np.unique(rc,axis=0))!=len(rc)):
        raise RuntimeError("Refit coordinates do not match the measured locations.")
    grid, stride = scan["grid"], scan.get("fit_stride",hist[0]["stride"])
    model = _new_ensemble(grid,scan["phase_info"],scan["regression_model"],stride,scan["rbf_configs"])
    if kind == 2:
        model.scales = tuple(b for b in (1.,.25,.0625) if stride*b >= 1.)
    model.fit(rc,scan["measured"][tuple(rc.T)],stage=7)
    fitted = perf_counter()
    maps = model.predict_full_map(grid.shape,return_members=want_members)
    if not np.isfinite(maps[0]).all() or not np.isfinite(maps[1]).all():
        raise FloatingPointError("Refitting produced nonfinite values.")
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
    """Compare fits on one fixed scan. Each row estimates the cost of running that choice independently."""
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
                # Predict at shared coordinates with this model. Each model needs its own k=10 predictions.
                arm = dict(scan,model=net,prediction=pred,grid_k10=None,prediction_k10=None)
                common = _on_reference_grid(arm,basis,enabled)
                scores,unseen = (_component_scores(pred,scan["ground_truth"],scan["mask"])
                                 if scan["has_ground_truth"] else ({},{}))
                del arm,net,pred
            spec = scan["grid_k10"] or {}
            cache[kind] = dict(option=scan["option"],function=scan["function_name"],model=scan["model_name"],
                regression_scaling=scan["regression_scaling"],
                scan_mode=scan["scan_mode"],value_type=scan["mode"],center=scan["center_name"],
                policy=scan["policy_name"],refit_kind=kind,applied=("No refit","Original kernels, all points","Multiscale RBF, all points")[kind],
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
    """Apply the fitted ensemble to the k=10 grid over the same physical domain."""
    if scan.get("prediction_k10") is not None:
        return scan["prediction_grid_k10"], scan["prediction_k10"]
    spec = scan["grid_k10"]
    if spec is None:
        return None, None

    source = scan["grid"]
    shape = (spec["ny"], spec["nx"])
    target = source.output_grid(shape)
    if target.shape == source.shape:
        return target, scan["prediction"].copy()

    if isinstance(scan["model"], MultiRBFEnsemble):
        return target, scan["model"].predict_grid(shape)
    # The grids share both endpoints, so these expressions equal (y-y0)/dy and (x-x0)/dx.
    # The regressor uses its training transform on these fractional indices.
    rows, cols = (np.linspace(0., n, m) for n,m in zip(source.intervals, target.shape))
    mean = np.empty(shape, dtype=scan["prediction"].dtype)
    batch = 32768  # Limit temporary neighbor search arrays even on large comparison grids.
    for start in range(0, mean.size, batch):
        stop = min(start + batch, mean.size)
        r, c = np.divmod(np.arange(start, stop), target.nx)
        queries = np.column_stack((rows[r], cols[c]))
        mean.flat[start:stop] = scan["model"].predict_points(queries)[0]
    return target, mean


def _fill_reference(scan, reader, independent=False):
    """If an independent reference exists, evaluate it at every point, including sampled locations."""
    truth = np.empty_like(scan["measured"]) if independent else scan["measured"].copy()
    grid = scan["grid"]
    unknown = np.arange(truth.size) if independent else np.flatnonzero(~scan["mask"])
    for start in range(0, len(unknown), 32768):
        positions = unknown[start:start + 32768]
        row, col = np.divmod(positions, grid.nx)
        truth.flat[positions] = reader(grid.x[col], grid.y[row])
    if not np.isfinite(truth).all():
        raise ValueError("The validation reference contains nonfinite values.")
    return truth


def _rmse(prediction, truth):
    """Compute full-grid error for real or complex data."""
    return float(np.sqrt(np.mean(np.abs(prediction - truth) ** 2)))


def _component_scores(prediction, truth, measured_mask):
    """Apply the same component definitions and wrapped phase differences to both grids."""
    predicted = image_components(prediction)
    scores, unseen = {}, {}
    for name, reference in image_components(truth).items():
        err = component_error(predicted[name], reference, name)
        for table, values in ((scores, err), (unseen, err[~measured_mask])):
            score = component_rmse(values)
            table[name] = float(score) if np.isfinite(score) else None
    return scores, unseen


def _accelerated_maps(scan, grids):
    """Choose spline order on measured points outside the regular subgrid, never on truth."""
    from scipy.interpolate import RectBivariateSpline, CloughTocher2DInterpolator
    if "joint_surface" in scan:
        return scan["joint_method"], [
            None if g is None else (scan["accelerated_final"] if g is scan["grid"]
                                    else scan["joint_surface"](g.shape)) for g in grids]
    axes = scan.get("coverage_axes")
    g = scan["grid"]
    if axes is None:
        return "ensemble", [scan["prediction"],scan["prediction_k10"]]
    y,x = axes
    z = scan["measured"]
    check = scan["mask"].copy()
    check[np.ix_(y,x)] = False
    r,c = np.nonzero(check)
    if len(r)<8:
        return "ensemble", [scan["prediction"],scan["prediction_k10"]]
    def interpolate(part, k):
        return RectBivariateSpline(g.y[y],g.x[x],part[np.ix_(y,x)],kx=k,ky=k)
    options = []
    for k in (3,5):
        real = interpolate(z.real,k)
        imag = interpolate(z.imag,k) if np.iscomplexobj(z) else None
        pred = real.ev(g.y[r],g.x[c])
        if imag is not None:
            pred = pred + 1j*imag.ev(g.y[r],g.x[c])
        options.append((_relative_error(pred,z[check]), k, real, imag))
    err,k,real,imag = min(options,key=lambda item:float("inf") if item[0] is None else item[0])
    if err is None or err > NRMSE_TARGET:
        fit = CloughTocher2DInterpolator(g.xy(np.argwhere(scan["mask"])), z[scan["mask"]])
        return "scattered cubic", [fit(t.x[None,:],t.y[:,None]) if t else None for t in grids]
    def evaluate(t):
        if t is not None:
            return real(t.y,t.x) + (1j*imag(t.y,t.x) if imag is not None else 0.)
    return f"spline {k}", [evaluate(t) for t in grids]


def _audit_scan(scan):
    tick = perf_counter()
    kind, (final,k10) = _accelerated_maps(scan,[scan["grid"],scan["prediction_grid_k10"]])
    scan.update(accelerated_final=final,accelerated_k10=k10)
    scan["timing"]["accelerated"] = perf_counter()-tick
    ratio = scan["avoidance_ratio"]
    audit = dict(interpolation=kind,truth_avoidance_pct=None, nrmse_final=None,nrmse_k10=None,
                 nrmse_unseen=None, avoidance_pass=ratio is not None and ratio>=MIN_AVOIDANCE,
                 accuracy_pass=None, frequency_pass=None, strict_pass=None, p99_abs=None,max_abs=None)
    audit.update(budget_limit=scan.get("budget"),budget_control=scan["controlled"],
                 budget_excess=max(0,scan["n_measured"]-scan["budget"]) if scan["controlled"] else None)
    scan["audit"] = audit
    if not scan["has_ground_truth"]:
        return
    true_f = scan["f_max_truth"]
    if true_f:
        rate = uniform_grid_stats(true_f,scan["n_measured"],*scan["lengths"],k=10)["avoidance_ratio"]
        audit["truth_avoidance_pct"] = 100*rate
        audit["avoidance_pass"] &= rate>=MIN_AVOIDANCE
    else:
        audit["avoidance_pass"] = False
    truth = scan["ground_truth"]
    unseen = ~scan["mask"]
    a = _relative_error(final,truth)
    b = _relative_error(k10,scan["ground_truth_k10"])
    u = _relative_error(final[unseen],truth[unseen])
    errors = np.abs(final-truth)
    delta = scan["f_max_relative_error_pct"]
    ok = (a is not None and b is not None and u is not None and max(a,b)<=NRMSE_TARGET
          and u <= UNSEEN_TARGET)
    freq_ok = delta is not None and delta<=100*FMAX_ERROR_LIMIT
    audit.update(nrmse_final=a,nrmse_k10=b,nrmse_unseen=u,p99_abs=float(np.quantile(errors,.99)),
                 max_abs=float(errors.max()),accuracy_pass=ok,frequency_pass=freq_ok,
                 strict_pass=bool(ok and freq_ok and audit["avoidance_pass"]))


def _score_scan(scan, truth):
    """Score stage reconstructions separately from the final regression mean."""
    scan["ground_truth"] = truth
    # Reuse the reference for validation only. Leave measurements, model, k=10 basis and timings unchanged.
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
    """Identify shared coordinates exactly via the greatest common divisor of the two interval counts."""
    intervals = int(np.gcd(source_count - 1, target_count - 1))
    i = np.arange(intervals + 1)
    return i * ((source_count - 1) // intervals), i * ((target_count - 1) // intervals)


def _reference_k10(scan, target, reader):
    """Reuse shared reference values and evaluate the remaining points at their physical coordinates."""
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
            raise ValueError("The k=10 reference contains nonfinite values.")
        block[missing] = values
        extra += int(missing.size)
    return truth, measured, extra


def _evaluate_k10(scan, reader, enabled):
    """Predict once after training. Read ground truth only during validation."""
    start = perf_counter()
    target, mean = predict_k10(scan) if enabled else (None, None)
    if "timing" in scan:
        scan["timing"]["k10"] = perf_counter()-start if target is not None else 0.
    scan.update(prediction_grid_k10=target, prediction_k10=mean)
    if not scan["has_ground_truth"]:
        return
    if target is None:
        reason = scan["frequency_note"] if enabled else "Comparison grid prediction is disabled."
        scan.update(ground_truth_k10=None, rmse_k10=None, ensemble_rmse_k10=None,
                    unmeasured_rmse_k10=None, reconstruction_rmse_k10=None,
                    n_reference_extra_k10=0, n_measured_on_k10=None, k10_note=reason)
        return

    truth, measured, extra = _reference_k10(scan, target, reader)
    scores, unseen = _component_scores(mean, truth, measured)
    # At shared sampled locations the reconstruction uses readings, which can differ from an independent reference.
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
                  function_name=None, truth_reader=None, budget_control=None, fmax_refit=0, compare_refit=False, fmax_mode=0, fmax_budget=2048,
                  scan_order=0, order_scope="all", scan_center=None, turn_spacing=None, detail_analysis=None, smoothing=None,
                  joint_stopping=None, adaptive_tolerance=None, stage_tolerances=None, signal_mode=None,
                  adaptive_stage3_grid=None):
    known = scan_mode == 1
    function_name = function_name or FUNCTION_NAMES[option]
    independent = known and truth_reader is not None
    reference = (truth_reader if independent else reader) if known else None
    print(f"\n{CENTER_NAMES[center_mode] if center_check else 'Center checks off'}  |  {POLICY_NAMES[threshold_policy]}  |  {MODEL_NAMES[regression_model]}  |  Function {option} · {function_name}  |  {SCAN_MODES[scan_mode]}  |  {value_type}"
          f"  |  {grid.ny:,} rows × {grid.nx:,} columns")

    def acquire(stage, coords):
        if not len(coords):
            return []
        try:
            return reader(*grid.xy(coords).T)
        except Exception as exc:
            raise RuntimeError(f"Function {option} stopped at stage {stage}. {exc}") from exc

    def report(h):
        print(f"  Stage {h['stage']}  |  Stride {h['stride']:2d}  |  Candidates {h['candidates']:6,d}"
              f"  |  Skipped by variance {h['skipped']:6,d}  |  Additional checks {h['checked']:,}  |  Rejected after pilot {h['rejected_after_pilot']:,}  |  New {h['new_measured']:5,d}"
              f"  |  Cumulative {h['cum_measured']:6,d}"
              f"  |  T {h['var_threshold']:.5g} → {h['next_threshold']:.5g}")

        if "delta_s_pct" in h and h["stage"] > 1:
            changes = [f"{label} {h[key]:.5g}" if h[key] is not None else f"{label} —"
                       for key, label in stage_change_columns(value_type)]
            print("    Change from previous stage  |  " + "  |  ".join(changes))
        if "stage3_grid_reason" in h:
            print(f"    Stage 3 grid {h['stage3_original_ny']} × {h['stage3_original_nx']} -> "
                  f"{h['working_shape'][0]} × {h['working_shape'][1]} | {h['stage3_grid_reason']}")
        if h["stage"] == 2 and h.get("signal_mode"):
            print(f"    Signal mode {h['requested_signal_mode']} -> {h['signal_mode']} | "
                  f"Extra classification readings {h['signal_screen_n']}")
        if h.get("signal_review"):
            print(f"    Signal review | {h['signal_review']} | Extra readings {h['signal_review_n']}")
        if h.get("stage_test"):
            error = h["corrected_check"] if h["stage_test"] == "adjusted" else h["check_nrmse"]
            value = "unavailable" if error is None else f"{error:.5%}"
            print(f"    Stagewise {h['stage_test']} NRMSE {value} | Limit {h['prediction_tolerance']:.3%} | "
                  f"Error test {'passed' if h['tolerance_pass'] else 'failed'}")
        if h.get("density_check"):
            if h["stage"] == 3:
                ny, nx = h["working_shape"]
                print(f"    Profile support checked for smoothing on {ny} × {nx} sites.")
            if h["density_pass"] is False:
                issue = ("localized fit residual" if h["fit_spike"] else
                         "localized check residual" if h["check_spike"] else "uncertain error margin")
                print(f"    Smoothing grid not verified | {issue}")
        if h.get("confirmation_pending"):
            print("    Borderline noise check. Stage 5 requires 192 more fresh readings.")
        if h.get("smoothing_weight") is not None and h["stage"] == 3:
            print(f"    Fitted noise ratio {h['smoothing_noise_ratio']:.3%} | "
                  f"Component weight {h['smoothing_weight']:.3f}")
        if h.get("low_noise_threshold") is not None and h["stage"] == 2:
            print(f"    Noise cutoff {100*h['low_noise_threshold']:.2f}% | Selected rule {h['joint_stopping']}")
        if h.get("estimated_noise_ratio") is not None and h["stage"] == 2:
            print(f"    Adaptive base {100*h['adaptive_tolerance']:.3g}% | "
                  f"Noise estimate {100*h['estimated_noise_ratio']:.3g}% of pilot RMS | "
                  f"Prediction tolerance {100*h['prediction_tolerance']:.3g}% | "
                  f"Calibration readings {h['calibration_n']}")
        if h.get("validation_pass") is not None:
            value = h["validation_nrmse"]
            label = "unavailable" if value is None else f"{100*value:.4g}%"
            if h.get("validation_kind") == "regional" and h["validation_score"] is not None:
                label += (f" | Regional test {100*h['validation_score']:.4g}% (limit {100*h['validation_limit']:.4g}%)"
                          f" | Worst region {100*h['validation_worst']:.4g}% (limit {100*REGION_LIMIT:.4g}%)"
                          f" | Noise RMS used {h['validation_sigma']:.4g}")
            print(f"    Independent checks {h['validation_n']} | NRMSE {label} | "
                  f"{'passed' if h['validation_pass'] else 'not verified'}")
        if h.get("rejected_spline_degrees"):
            print(f"    High-order spline stability check rejected degrees {h['rejected_spline_degrees']}")
        if h.get("transfer_n"):
            scores = h["transfer_nrmse"]

            def as_pct(value):
                return "undefined" if value is None else f"{100*value:.5g}%"

            print(f"    Transfer NRMSE on {h['transfer_n']} probes: cubic {as_pct(scores[3])}, "
                  f"quintic {as_pct(scores[5])} | Selected degree {h['transfer_degree']} | "
                  f"Stopping NRMSE on {h['checked']} other probes: {as_pct(h['check_nrmse'])}")

    # Both modes use only observed values for training, candidate selection and frequency estimation.
    read_log = getattr(reader, "_scan_reads", None)
    offset = 0 if read_log is None else len(read_log)
    # Disabling the cumulative cap must not switch the acquisition algorithm.
    controlled = _resolve_budget_control(budget_control)
    joint = (JOINT_CONTROL and EARLY_STOPPING and fmax_mode==2 and fmax_budget>=48
             and base_stride is None and var_threshold=="auto" and center_check and center_mode==2
             and threshold_policy==2 and INITIAL_LIMIT>=81 and min(grid.shape)>=41
             and (not controlled or _joint_prior_limit(grid)>=600))
    if not joint and _resolve_signal_mode(signal_mode) != "legacy":
        raise ValueError("Signal modes require Joint Scan. Use its standard settings or signal_mode='legacy'.")
    if joint:
        scan = _joint_sample(grid,value_type,acquire,regression_model,phase_correction,rbf_configs,
                             energy_fraction,scan_order,order_scope,scan_center,turn_spacing,fmax_budget,report,
                             detail_analysis=detail_analysis, smoothing=smoothing, budget_control=controlled,
                             joint_stopping=joint_stopping, adaptive_tolerance=adaptive_tolerance, stage_tolerances=stage_tolerances, signal_mode=signal_mode,
                             adaptive_stage3_grid=adaptive_stage3_grid)
        scan["joint_spectrum"] = scan["history"][-1]["mu_map"]
        _joint_detail(scan,regression_model,rbf_configs,known and value_type=="complex",
                      center_mode,threshold_policy,dynamic_rate,target_ratio,fmax_budget)
    else:
        scan = run_adaptive_stages(grid, value_type, base_stride, var_threshold, acquire,
                                   scan_order=scan_order, order_scope=order_scope, scan_center=scan_center, turn_spacing=turn_spacing,
                                   budget_control=controlled, fraction=energy_fraction, probe_reserve=fmax_budget if fmax_mode==2 else 0,
                                   on_stage=report, detail_analysis=detail_analysis,
                                   return_members=known and value_type == "complex",
                                   phase_correction=phase_correction, regression_model=regression_model,
                                   rbf_configs=rbf_configs, center_check=center_check,
                                   threshold_cost=threshold_cost, roughness_guard=roughness_guard,
                                   threshold_policy=threshold_policy, dynamic_rate=dynamic_rate, target_ratio=target_ratio,
                                   center_mode=center_mode,pilot_fraction=pilot_fraction,rbf_pilot_tuning=rbf_pilot_tuning)
    # Probes and refitting can replace the last reconstruction and update its count.
    snapshots = [(h["stage"], h["cum_measured"], h["stage_fmax" if joint else ("cubic_fmax" if fmax_mode else "linear_fmax")],
                  h["mu_map"] if known else None) for h in scan["history"]]
    if not joint:
        if _has_stage_changes(scan):
            last = scan["history"][-1]
            last["stage_snapshot"] = {key: last[key] for key in ("mu_map", "cum_measured", "new_coords")}
        _update_frequencies(scan, acquire, fmax_mode, fmax_budget, energy_fraction)
    _apply_probe_refit(scan, fmax_refit, compare_refit, known and value_type=="complex")
    if joint:
        scan["history"][-1]["mu_map"] = scan["joint_spectrum"]
        scan["reconstruction"] = scan["joint_spectrum"]
    # Exclude cached responses from the instrument call log when configurations share a device.
    scan["sensor_coords_xy"] = (scan["coords_xy"].copy() if read_log is None
                                else np.asarray(read_log[offset:], dtype=float).reshape(-1,2))
    scan["fresh_reads"] = len(scan["sensor_coords_xy"])
    print(f"  Scan path  |  {scan['order_name']}  |  {order_scope}  |  New readings {scan['fresh_reads']:,}")
    cal = scan["threshold_info"]
    print(f"  Variance threshold  |  {cal['mode']}  |  {cal['threshold']:.8g}  |  {cal['note']}")
    if cal["mode"]=="auto":
        print(f"  Threshold calibration  |  {cal['n_initial']} initial points  |  {cal['n_midpoints']} virtual midpoints  |  "
              f"Variance {cal['mapped_variance']:.6g} + roughness adjustment {cal['roughness_variance']:.6g}  |  "
              f"{scan['timing']['calibration']:.4f} s")
    info = scan["phase_info"]
    if phase_correction:
        print(f"  Phase model  |  {PHASE_NAMES[info['selected']]}  |  {info['n_initial']:,} initial points  |  {info['note']}")
        if info["cv_rmse"]:
            print("  Initial CV RMSE  |  " + "  ·  ".join(
                f"{PHASE_NAMES[k]} {v:.6g}" for k, v in info["cv_rmse"].items()))
    scan.update(scan_mode=int(scan_mode), option=option, function_name=function_name,
                has_ground_truth=known, independent_reference=independent,
                source="measurement" if independent else ("simulation" if known else "read_one"),
                energy_fraction=energy_fraction,
                n_acquired=scan["n_measured"], n_reference_extra=0)
    if antenna is not None:
        scan["antenna"] = scan["history"][-1]["antenna"] = antenna
    extra_label = "final checks" if scan.get("joint_stopping") in ADAPTIVE_RULES else "frequency probes"
    print(f"  {scan['n_fit']:,} training points + {scan['n_fmax_extra']:,} {extra_label} | {scan['fmax_status']}")
    print(f"  Requested refit {REFIT_LABELS[fmax_refit]} | Applied option {scan['refit_kind']} | Final training points {scan['n_train_final']:,}")
    if known:
        scan["n_reference_extra"] = int(scan["mask"].size - (0 if independent else scan["n_measured"]))
        print(f"  Extra reference evaluations {scan['n_reference_extra']:,}  |  Excluded from the adaptive measurement count")
        _score_scan(scan, _fill_reference(scan, reference, independent))
        print("  RMSE by stage  " + "  ·  ".join(f"Stage {h['stage']}  {h['rmse']:.5g}" for h in scan["history"]))
    print(f"  After stage {len(scan['history'])}  |  " + format_fmax_stats(scan))
    _evaluate_k10(scan, reference, compute_k10)
    _audit_scan(scan)
    scan["progress"] = stage_metrics(scan, snapshots)
    if known:
        print("  Budget and accuracy", scan["audit"])
    scan["compute_s"] = sum(value for key,value in scan["timing"].items() if key!="acquisition")
    print(f"  Computation {scan['compute_s']:.4f} s  |  Acquisition {scan['timing']['acquisition']:.4f} s")
    if known:
        other = f"{scan['rmse_k10']:.6g}" if scan["rmse_k10"] is not None else "Unavailable"
        print(f"  Full-grid prediction RMSE  |  Final grid {scan['rmse_final_grid']:.6g}  |  k=10 grid {other}")
    return scan


def run_selected(scan_mode, option, value_type, shape=DEFAULT_SHAPE, *, x_range=None, y_range=None,
                 regression_scaling=None, base_stride=None, var_threshold=4.5e-4, energy_fraction=0.99, settings=None,
                 custom_function=None, compute_k10=True, phase_correction=0,
                 regression_model=1, rbf_configs=None, center_check=False, threshold_cost=2., roughness_guard=3.,
                 threshold_policy=1, dynamic_rate=.5, target_ratio=1.,
                 center_mode=1, pilot_fraction=.25, rbf_pilot_tuning=False, _sources=None,
                 scan_order=0, order_scope="all", scan_center=None, turn_spacing=None, fmax_mode=0, fmax_budget=2048,
                 fmax_refit=0, _compare_refit=False, budget_control=None, detail_analysis=None, smoothing=None,
                 joint_stopping=None, adaptive_tolerance=None, stage_tolerances=None, signal_mode=None,
                 adaptive_stage3_grid=None):
    """Run validation (1) or measurement only (2). Return a mapping from function IDs to results.

    Set var_threshold="auto" to calibrate from initial readings, or supply a numeric initial threshold.
    threshold_policy=1 fixes the initial threshold. Option 2 updates it using the prediction error.
    option=0 runs functions 1-5. For function 13, pass custom_function(x, y).
    phase_correction selects none (0), plane wave (1), spherical wave (2), quadratic (3) or automatic (4).
    compute_k10=True also predicts on the k=10 grid. Only validation evaluates the corresponding reference.
    Validation of function 13 evaluates both grids. Connect physical devices in measurement-only mode.
    """
    if not _integer(scan_mode) or scan_mode not in SCAN_MODES:
        raise ValueError("Set SCAN_MODE to 1 (validation) or 2 (measurement only).")
    if not isinstance(compute_k10, bool):
        raise ValueError("Set compute_k10 to True or False.")
    phase_correction = check_phase_option(phase_correction)
    regression_model = check_regressor(regression_model)
    if regression_model == 2:
        rbf_configs = rbf_settings(rbf_configs)
    options = selected_options(option, _sources)
    if value_type not in MODES:
        raise ValueError('Set VALUE_TYPE to "real" or "complex".')
    check_centers(center_mode,pilot_fraction,rbf_pilot_tuning)
    threshold_policy = check_policy(threshold_policy,dynamic_rate,target_ratio)
    var_threshold = check_threshold(var_threshold,threshold_cost,roughness_guard)
    _check_refit(fmax_refit, _compare_refit)
    _check_fmax(fmax_mode, fmax_budget)
    for key, value in (("ENERGY_FRACTION", energy_fraction),):
        if (isinstance(value, bool) or not isinstance(value, (float, int, np.floating, np.integer))
                or not np.isfinite(value)):
            raise ValueError(f"Enter a finite real number for {key}.")
    if not 0 < energy_fraction <= 1:
        raise ValueError("ENERGY_FRACTION must be in (0, 1].")
    grid = ScanGrid(shape, *_scan_ranges(x_range, y_range), regression_scaling=regression_scaling)
    stride = None if base_stride is None else grid.initial_stride(base_stride)
    # Validate all options in advance to avoid unnecessary measurements if a later setting is invalid.
    if _sources is None:
        _sources = {n: (*make_reader(grid, n, value_type, settings=settings,
                                     custom_function=custom_function), FUNCTION_NAMES[n], None)
                    for n in options}
    return {
        n: _run_numbered(grid, scan_mode, n, value_type, *_sources[n][:2], stride,
                         var_threshold, float(energy_fraction), compute_k10, phase_correction,
                         regression_model, rbf_configs, center_check, threshold_cost, roughness_guard,
                         threshold_policy,dynamic_rate,target_ratio,center_mode,pilot_fraction,rbf_pilot_tuning,
                         fmax_refit=fmax_refit,compare_refit=_compare_refit,budget_control=budget_control,
                         fmax_mode=fmax_mode, fmax_budget=fmax_budget,
                         function_name=_sources[n][2], truth_reader=_sources[n][3], detail_analysis=detail_analysis,
                         smoothing=smoothing, joint_stopping=joint_stopping,
                         adaptive_tolerance=adaptive_tolerance, stage_tolerances=stage_tolerances, signal_mode=signal_mode,
                         adaptive_stage3_grid=adaptive_stage3_grid,
                         scan_order=scan_order, order_scope=order_scope, scan_center=scan_center, turn_spacing=turn_spacing)
        for n in options
    }


def _on_reference_grid(item, baseline, enabled):
    """Compare the two fitted models at shared physical coordinates and retain their own grid estimates."""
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
               x_range=None, y_range=None, regression_scaling=None, base_stride=None, var_threshold=0.0045,
               energy_fraction=0.99, settings=None, custom_function=None, compute_k10=True,
               phase_correction=4, rbf_configs=None, center_check=False, threshold_cost=2., roughness_guard=3.,
                 threshold_policy=1, dynamic_rate=.5, target_ratio=1.,
                 center_mode=1, pilot_fraction=.25, rbf_pilot_tuning=False,
                 scan_order=0, order_scope="all", scan_center=None, turn_spacing=None, fmax_mode=0, fmax_budget=2048,
               fmax_refit=0,budget_control=None,detail_analysis=None,smoothing=None,
               joint_stopping=None, adaptive_tolerance=None, stage_tolerances=None, signal_mode=None,
               adaptive_stage3_grid=None):
    """Return runs[model ID][function ID]. Select both models (0), KNN (1) or RBF (2)."""
    choice = check_regressor(regression_model, allow_both=True)
    models = (1,2) if choice==0 else (choice,)
    if 2 in models:
        rbf_configs = rbf_settings(rbf_configs)
    numbers = selected_options(option)
    grid = ScanGrid(shape,*_scan_ranges(x_range,y_range),regression_scaling=regression_scaling)
    reader = custom_function
    if 13 in numbers and choice==0 and callable(custom_function):
        reader = _cached_measure(custom_function)
    runs = {}
    for model in models:
        runs[model] = run_selected(scan_mode, numbers, value_type, grid.shape,
            joint_stopping=joint_stopping, adaptive_tolerance=adaptive_tolerance, stage_tolerances=stage_tolerances, signal_mode=signal_mode,
            adaptive_stage3_grid=adaptive_stage3_grid,
            smoothing=smoothing, detail_analysis=detail_analysis, scan_order=scan_order, order_scope=order_scope, scan_center=scan_center, turn_spacing=turn_spacing,
            x_range=grid.x_range,y_range=grid.y_range,base_stride=base_stride,regression_scaling=grid.regression_scaling,
            budget_control=budget_control,fmax_refit=fmax_refit,fmax_mode=fmax_mode,fmax_budget=fmax_budget,
            var_threshold=var_threshold,energy_fraction=energy_fraction,settings=settings,
            custom_function=reader,compute_k10=compute_k10,phase_correction=phase_correction,
            regression_model=model,rbf_configs=rbf_configs,center_check=center_check,
                               threshold_cost=threshold_cost, roughness_guard=roughness_guard,
                               threshold_policy=threshold_policy, dynamic_rate=dynamic_rate, target_ratio=target_ratio,
                               center_mode=center_mode,pilot_fraction=pilot_fraction,rbf_pilot_tuning=rbf_pilot_tuning)
    _assign_common({threshold_policy:runs},numbers,compute_k10)
    return runs


def _assign_common(cases, numbers, enabled):
    """Use the first valid grid across all model and policy combinations."""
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
    """Index by center mode, threshold policy, model and function. Use ground truth only after training."""
    check_centers(center_mode,pilot_fraction,rbf_pilot_tuning,both=True)
    modes=(1,2) if center_mode==0 and center_check else (center_mode or 1,)
    code=check_policy(threshold_policy,dynamic_rate,target_ratio,allow_both=True)
    policies=(1,2) if code==0 else (code,)
    model_code=check_regressor(regression_model,allow_both=True)
    models=(1,2) if model_code==0 else (model_code,)
    grid=ScanGrid(shape,*_scan_ranges(x_range,y_range),regression_scaling=kwargs.get("regression_scaling"))
    kwargs["regression_scaling"]=grid.regression_scaling
    numbers=selected_options(option, kwargs.get("_sources"))
    if 2 in models:
        rbf_settings(kwargs.get("rbf_configs"))
    # Generate validation references after each fit and read each physical location only once.
    reader=custom_function
    if "_sources" not in kwargs and scan_mode==2 and 13 in numbers and callable(custom_function) and len(models)*len(policies)*len(modes)>1:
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
    """Return results for one threshold policy indexed by center mode, model and function."""
    if threshold_policy==0:
        raise ValueError("Use run_experiments to compare threshold policies.")
    results=run_experiments(scan_mode,option,value_type,shape,threshold_policy=threshold_policy,**kwargs)
    return {c:group[threshold_policy] for c,group in results.items()}


def run_policies(scan_mode, option, value_type, shape=DEFAULT_SHAPE, *, threshold_policy=0,
                 regression_model=0, var_threshold="auto", dynamic_rate=.5, target_ratio=1.,
                 x_range=None,y_range=None,custom_function=None,compute_k10=True,**kwargs):
    """Return cases[threshold policy][model][function]. Select both (0), fixed (1) or dynamic (2)."""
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
                                regression_scaling=r["regression_scaling"], budget_control=r["controlled"],
                                smoothing=r.get("smoothing") if h.get("noise_rms") is not None else None,
                                scan_order=r["scan_order"], order_scope=r["order_scope"], pilot_count=h["pilot_count"],
                                pilot_spacing=h["pilot_spacing"], batch_spacing=h["batch_spacing"],
                                center=r["center_name"],rbf_bank=r["center_info"]["bank"],policy=r["policy_name"],stage=h["stage"],new=h["new_measured"],
                                working_ny=h.get("working_shape",(None,None))[0],
                                working_nx=h.get("working_shape",(None,None))[1],
                                n_fmax_extra=h.get("n_fmax_extra",0),cumulative=h["cum_measured"], threshold_used=h["var_threshold"] if h["stage"]>1 else None,
                                next_threshold=h["next_threshold"] if h["stage"]<len(r["history"]) else None,
                                feedback_n=h["feedback_n"],feedback_source=h["feedback_source"],
                                error_ratio=h["error_ratio"])
                    for name in ("value","amplitude","phase"):
                        record["prior_"+name+"_rmse"]=h["prior_rmse"].get(name)
                        record["feedback_"+name+"_rmse"]=h["feedback_rmse"].get(name)
                        record["target_"+name]=r["error_reference"].get(name)
                    for key in ("method","frequency_change","available","check_nrmse","stage_fmax","linear_fmax","cubic_fmax","budget","reserved","budget_overrun",
                                "transfer_degree", "transfer_n", "checked", "requested_joint_stopping", "low_noise_threshold",
                                "joint_stopping", "adaptive_tolerance", "calibration_n",
                                "estimated_noise_ratio", "prediction_tolerance", "confirmation_tolerance",
                                "validation_n", "validation_nrmse", "validation_pass", "validation_kind",
                                "validation_limit", "validation_score", "validation_worst",
                                "validation_sigma", "validation_bend"):
                        record[key] = h.get(key)
                    if "grid_source_stage" in h:
                        record.update({k:v for k,v in h.items() if k.startswith("grid_")})
                    if "stage3_grid_reason" in h:
                        for key in ("stage3_grid_reason","stage3_screen_n","stage3_original_ny","stage3_original_nx",
                                    "stage3_K_y","stage3_K_x","pilot_envelope_rms","pilot_residual_rms"):
                            record[key] = h.get(key)
                    if "requested_signal_mode" in h:
                        for key in ("requested_signal_mode", "signal_mode", "signal_screen_n", "pilot_error_limit",
                                    "initial_signal_mode", "signal_review_n", "signal_review", "defect_pending"):
                            record[key] = h.get(key)
                        record.update(h.get("signal_features", {}))
                    if h.get("rejected_spline_degrees"):
                        record["rejected_spline_degrees"] = h["rejected_spline_degrees"]
                    if h.get("density_check"):
                        for key in ("density_check", "fit_spike", "check_spike", "density_floor", "density_pass"):
                            record[key] = h[key]
                    if "smoothing_weight" in h:
                        record.update(smoothing_weight=h["smoothing_weight"],
                                      smoothing_noise_ratio=h["smoothing_noise_ratio"],
                                      pooled_checks=h["pooled_checks"], confirmation_pending=h["confirmation_pending"])
                    if "stage_test" in h:
                        record.update(stage_test=h["stage_test"], tolerance_pass=h["tolerance_pass"],
                                      corrected_check=h["corrected_check"])
                    record.update(_stage_change_fields(h))
                    for degree in (3, 5):
                        record[f"transfer_{degree}_nrmse"] = h.get("transfer_nrmse", {}).get(degree)
                    out.append(record)
    return out


def comparison_rows(runs):
    """Combine common k=10, individual k=10 and final grid errors with timing details in one row."""
    rows=[]
    for number in next(iter(runs.values())):
        for model, group in runs.items():
            s = group[number]
            t, own, com = s["timing"], s["grid_k10"] or {}, s["common_k10"]
            cal = s["threshold_info"]
            def pct(key):
                return 100*cal[key] if cal[key] is not None else None
            row = dict(option=number, function=s["function_name"], model=s["model_name"],
                       adaptive_stage3_grid=s.get("adaptive_stage3_grid"),
                       regression_scaling=s["regression_scaling"],smoothing=s.get("smoothing"),
                       smoothing_noise_ratio=s.get("smoothing_noise_ratio"),smoothing_weight=s.get("smoothing_weight"),
                       requested_signal_mode=s.get("requested_signal_mode"),signal_mode=s.get("signal_mode"),
                       signal_screen_n=s.get("signal_screen_n"),detected_signal_mode=s.get("detected_signal_mode"),
                       initial_signal_mode=s.get("initial_signal_mode"),signal_review_n=s.get("signal_review_n"),
                       defect_pending=s.get("defect_pending"),
                       requested_joint_stopping=s.get("requested_joint_stopping"),low_noise_threshold=s.get("low_noise_threshold"),
                       joint_stopping=s.get("joint_stopping"),adaptive_tolerance=s.get("adaptive_tolerance"),
                       estimated_noise_ratio=s.get("estimated_noise_ratio"),prediction_tolerance=s.get("prediction_tolerance"),
                       calibration_n=s.get("calibration_n"),validation_n=s.get("validation_n"),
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
                       x0=s["grid"].x[0],x1=s["grid"].x[-1],y0=s["grid"].y[0],y1=s["grid"].y[-1],
                       dx=s["grid"].dx,dy=s["grid"].dy,
                       energy_fraction=s["energy_fraction"], frequency_note=s["frequency_note"],
                       truth_frequency_note=s.get("truth_frequency_note"),
                       own_nx=own.get("nx"), own_ny=own.get("ny"),
                       own_avoidance_pct=100*s["avoidance_ratio"] if own else None,
                       final_nx=s["grid"].nx, final_ny=s["grid"].ny,
                       final_avoidance_pct=100*s["final_grid"]["avoidance_ratio"])
            if "image_change" in t:
                row["image_change_s"] = t["image_change"]
            for label, scores, rmse in [("common",com["scores"],com["rmse"]),
                                        ("own",s.get("ensemble_rmse_k10"),s.get("rmse_k10")),
                                        ("final",s.get("ensemble_rmse"),s.get("rmse_final_grid"))]:
                scores = scores or {}
                row[label+"_rmse"] = rmse
                row[label+"_amplitude_rmse"] = scores.get("Amplitude")
                row[label+"_phase_rmse_rad"] = scores.get("Phase")
                row[label+"_value_rmse"] = scores.get("Value")
            row.update(stages_run=len(s["history"]),stop_reason=s["stop_reason"],**s["audit"])
            rows.append(row)
    return rows


def save_comparison(rows, path):
    import csv
    with open(path,"w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


from pathlib import Path
from contextlib import nullcontext, redirect_stdout
from io import StringIO


def iter_scans(runs_by_mode):
    """Yield mode, center mode, threshold policy, model, function ID and result in that order."""
    for mode, centers in runs_by_mode.items():
        for c, policies in centers.items():
            for p, models in policies.items():
                for m, functions in models.items():
                    for n, item in functions.items():
                        yield mode, c, p, m, n, item


def _save_arrays(item, path):
    """Save readings and grid coordinates. Omit reference entries when ground truth is unavailable."""
    arrays = {name:item[name] for name in ("mask","measured","coords","coords_xy","stages",
                                          "prediction","reconstruction","variance")}
    if "joint_stopping" in item:
        for key in ("requested_signal_mode", "signal_mode", "signal_screen_n",
                    "requested_joint_stopping", "low_noise_threshold", "joint_stopping",
                    "adaptive_tolerance", "prediction_tolerance", "estimated_noise_ratio",
                    "validation_n", "calibration_n"):
            arrays[key] = item[key] if item[key] is not None else np.nan
        if item.get("initial_signal_mode") is not None:
            arrays.update(initial_signal_mode=item["initial_signal_mode"],signal_review_n=item["signal_review_n"],
                          defect_pending=item["defect_pending"])
        arrays["validation_coords"] = np.vstack([h["validation_coords"] for h in item["history"]])
    arrays["budget_control"] = item["controlled"]
    arrays["budget_limit"] = item["budget"] if item["controlled"] else np.nan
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
    if item.get("smoothing") is not None:
        arrays["smoothing"] = item["smoothing"]
        if item.get("smoothing_weight") is not None:
            arrays["smoothing_noise_ratio"] = item["smoothing_noise_ratio"]
            arrays["smoothing_weight"] = item["smoothing_weight"]
    arrays["accelerated_final"] = item["accelerated_final"]
    if item["accelerated_k10"] is not None:
        arrays["accelerated_k10"] = item["accelerated_k10"]
    features = item["model"].features
    arrays.update(regression_scaling=features.method,
                  regression_origin_xy=(features.grid.x[0], features.grid.y[0]),
                  regression_shift_xy=features.shift[::-1], regression_scale_xy=features.scale[::-1],
                  coords_regression_xy=features.transform(item["coords"])[:, ::-1],
                  x=item["grid"].x,y=item["grid"].y,
                  x_range=item["grid"].x_range, y_range=item["grid"].y_range,
                  spacing=(item["grid"].dx,item["grid"].dy),
                  coords_uv=item["grid"].unit_rc(item["coords"])[:,::-1],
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
    if _has_stage_changes(item):
        for key, _ in stage_change_columns(item["mode"]):
            arrays[key] = np.array([h[key] for h in item["history"]], dtype=float)
    np.savez_compressed(path,**arrays)


def _read_full_grid(grid, reader, number, value_type, coords):
    """Visit the requested coordinates once and store each reading at its spatial index."""
    measured = np.empty(grid.shape, dtype=complex if value_type == "complex" else float)
    start = perf_counter()
    for row, col in coords:
        x, y = float(grid.x[col]), float(grid.y[row])
        value = reader(x, y)
        if not np.isfinite(value):
            raise ValueError(f"Function {number} returned a nonfinite reading at (x={x}, y={y}).")
        measured[row, col] = value
    return measured, perf_counter() - start


def _run_full_grid(grids, plans, value_type, *, scan_order, scan_center, turn_spacing,
                   csv_path, stage_csv_path, data_dir, verbose):
    """Acquire every point of each grid in Stage 1, independent of the visit order."""
    if csv_path and stage_csv_path and Path(csv_path).resolve() == Path(stage_csv_path).resolve():
        raise ValueError("Use separate paths for the full-grid summary and acquisition log.")
    order = _scan_order_code(scan_order, full_grid=True)
    path_key = SCAN_ORDER_KEYS[order]
    order_name = SCAN_ORDER_NAMES[order]
    routes = {n: _check_route(g, order, "all", scan_center, turn_spacing) for n, g in grids.items()}
    results = {mode: {} for mode in plans}
    comparison, passes = [], []
    for number, grid in grids.items():
        modes = [mode for mode in plans if number in plans[mode]]
        reader, antenna, name, _ = plans[modes[0]][number]
        if verbose:
            print(f"Stage 1 · {order_name} · {number} · {name} · {grid.ny} rows × {grid.nx} columns", flush=True)
        _, center, spacing = routes[number]
        start = perf_counter()
        # np.indices already gives the exact row-major raster, so it requires no sorting.
        coords = np.indices(grid.shape, dtype=np.int32).reshape(2, -1).T
        if order in (1, 2):
            perm, spacing = _route_indices(grid, coords, order, center, spacing)
            coords = coords[perm]
        route_s = perf_counter() - start
        measured, elapsed = _read_full_grid(grid, reader, number, value_type, coords)
        count = measured.size
        passes.append(dict(option=number, method=path_key, scan_order=order, stage=1,
                           new_measured=count, cum_measured=count, skipped=0,
                           route_s=route_s, acquisition_s=elapsed))
        # The two reporting modes can share a single physical acquisition.
        measured.setflags(write=False)
        coords_xy = grid.xy(coords)
        mask = np.ones(grid.shape, dtype=bool)
        for mode in modes:
            fresh = count if mode == modes[0] else 0
            item = dict(raster_scan=True, status="complete", scan_mode=mode, option=number,
                        function_name=name, mode=value_type, antenna=antenna, grid=grid,
                        shape=grid.shape, x_range=grid.x_range, y_range=grid.y_range,
                        scan_order=order, order_name=order_name, order_scope="all",
                        scan_center=center, turn_spacing=spacing, route_s=route_s,
                        measured=measured, mask=mask,
                        coords=coords, coords_xy=coords_xy, sensor_coords_xy=coords_xy[:fresh],
                        n_total=count, n_measured=count, fresh_reads=fresh, n_avoided=0,
                        measurement_ratio=1.0, avoidance_ratio=0.0, avoidance_pct=0.0,
                        acquisition_s=elapsed, has_ground_truth=mode == 1)
            if mode == 1:
                reference = plans[mode][number][3]
                item["independent_reference"] = reference is not None
                # The fully sampled simulation is the reference. Never reread the source.
                item["ground_truth"] = measured if reference is None else _fill_reference(item, reference, independent=True)
                if reference is not None:
                    item["rmse_final_grid"] = _rmse(measured, item["ground_truth"])
                    item["nrmse_final"] = _relative_error(measured, item["ground_truth"])
            results[mode][number] = item
            row = scan_summary(item)
            row["measured"] = row.pop("n_measured")
            comparison.append(row)
            if data_dir:
                dest = Path(data_dir)
                dest.mkdir(parents=True, exist_ok=True)
                arrays = {key: item[key] for key in ("measured", "mask", "coords", "coords_xy",
                          "sensor_coords_xy", "ground_truth", "independent_reference") if key in item}
                path = dest / f"{path_key}_mode{mode}_function{number}_{value_type}.npz"
                np.savez_compressed(path, **arrays, x=grid.x, y=grid.y, scan_order=path_key,
                                    scan_order_code=order, scan_center=center,
                                    turn_spacing=spacing if spacing is not None else np.nan,
                                    n_measured=count, route_s=route_s, acquisition_s=elapsed)
    for path, rows in ((csv_path, comparison), (stage_csv_path, passes)):
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            save_comparison(rows, path)
    return dict(raster_scan=True, raster_results=results, comparison=comparison, stage_log=passes,
                progress=passes, experiments={}, refit_comparison=[], mode_checks=[],
                plan={mode: list(sources) for mode, sources in plans.items()})


def print_raster_summary(report):
    """Count acquisition time once even when both reporting modes are requested."""
    for row in report["comparison"]:
        if row["fresh_reads"]:
            print(f"Stage 1/1 · {row['order_name']} · {row['option']} · {row['ny']} × {row['nx']}"
                  f" · {row['measured']:,} readings · 0% skipped · route {row['route_s']:.6f} s"
                  f" · acquisition {row['acquisition_s']:.6f} s · {1e3*row['seconds_per_point']:.6g} ms/point")
        if row.get("independent_reference"):
            error = row["nrmse_final"]
            print("  Independent reference · NRMSE", "undefined" if error is None else f"{error:.6%}")


def run_all(scan_mode=0, option="all", value_type="complex", shape="k20", *,
            regression_model=0, center_mode=2, threshold_policy=2, center_check=True,
            pilot_fraction=.25, rbf_pilot_tuning=True, phase_correction=4,
            base_stride=None, var_threshold="auto", dynamic_rate=.5, target_ratio=1.,
            threshold_cost=2., roughness_guard=3., rbf_configs=None,
            x_range=None, y_range=None, f_prior=None, regression_scaling=None, settings=None, energy_fraction=.99,
            custom_function=None, device_function=None, compute_k10=True,
            function_modes=None, functions=None, raster_scan=False,
            scan_order=0, order_scope="all", scan_center=None, turn_spacing=None,
            verbose=True, csv_path=None, stage_csv_path=None, data_dir=None, fmax_mode=None, fmax_budget=2048,
            fmax_refit=0, compare_refit=False, refit_csv_path=None,budget_control=None, detail_analysis=None, smoothing=None,
            joint_stopping=None, adaptive_tolerance=None, stage_tolerances=None, signal_mode=None,
            adaptive_stage3_grid=None):
    """Run both modes where possible (0), validation (1) or measurement only (2).

    Set scan_order to "rings" (1), "spiral" (2) or "raster" (3). Order 0 keeps the
    original adaptive ordering. Adaptive scans reorder only within each acquisition batch.
    With raster_scan=True, read every input point in Stage 1 using the chosen path
    (raster for order 0). Both reporting modes share one acquisition. No models are fitted.
    Use report["raster_results"][mode][function]["measured"] for the raw spatial array.
    With the standard adaptive settings, budget_control=False removes the overall measurement
    cap. Joint Scan still uses its pilot, verification batches and convergence rules.
    With SIGNAL_MODE="legacy" the previous routing and pilot checks are unchanged.
    Set adaptive_stage3_grid=True to reassess each planned global grid from Stage 3
    using the latest frequency change and bandwidth. Stopping limits are unchanged.
    Set signal_mode="auto" to review the Stage 2 choice as new measurements arrive.
    Use "auto_once" to freeze the Stage 2 choice, or force "low_frequency", "high_frequency"
    or "defect". Both automatic settings can screen 256 sites at Stage 2. In "auto", a
    low-frequency pilot exit needs an extra spatial check. Stage 3 may use up to 1,024
    review sites. Localized evidence overrides an early stop and triggers local refinement
    when the remaining stages and measurement budget allow it.
    The default "low_noise_only" selects adaptive_spatial at Stage 2 when the estimated
    relative noise is at most 0.40% for real or 0.50% for complex data. Otherwise it
    selects adaptive. The selected rule is fixed for the remainder of the scan.
    Use joint_stopping="adaptive" for independent verification and noise-aware tolerances.
    Use joint_stopping="adaptive_spatial" to require a 256-site regional test at stages
    5 through 7 and correct validation power near the estimated 40 dB noise level.
    The adaptive base defaults to .0075 for real data and .003 for complex data.
    Pass adaptive_tolerance as a fraction to override it. The strict rule uses .001.
    Choose joint_stopping="stagewise" for the shared schedule with a 0.1% pilot limit.
    Choose "continuous_noise" to vary the spectral fit and corrected limit with measured noise.
    A denser pilot profile is screened for unresolved detail. The smoothing grid can grow
    per axis, and concentrated fit or probe errors block confirmation on this path.
    Cross splines above degree five are checked for boundary ringing in every mode.
    Choose joint_stopping="stagewise_by_mode" for editable examples or "stagewise_optimized"
    for limits fitted on 300 synthetic fields. Specify "low_frequency", "high_frequency" or
    "defect" for a known signal. With signal_mode="auto", the optimized rule uses a separate
    fit for Stage 2 screening and the selected mode. These limits apply to prediction checks
    and cannot guarantee a 1% error on the full output grid.
    Override individual entries with stage_tolerances={2: (.0005, None), 5: (.002, .008)}.
    Each pair sets the ordinary and secondary limits as fractions. The secondary limit
    covers confirmation, broad-spectrum local checks and noise-corrected smoothing.
    Set smoothing to "qr", "svd" or "direct_svd" to override JOINT_SMOOTHING for the noise branch.
    Set detail_analysis=True to compute image changes, or leave it unset to follow DETAIL_ANALYSIS.
    Override the mode per function with function_modes={1:1, 2:2, 3:0}.
    functions={101: formula, 102: {"measure": sensor}, 103: {"measure": obs, "truth": ref}}
    Find each result in experiments[mode][center][policy][model][function].
    """
    if not isinstance(raster_scan, bool):
        raise ValueError("Set RASTER_SCAN to True or False.")
    signal_mode = _resolve_signal_mode(signal_mode)
    adaptive_stage3_grid = _stage3_grid_enabled(adaptive_stage3_grid)
    if raster_scan and signal_mode != "legacy":
        raise ValueError("Signal modes require Joint Scan. Use signal_mode='legacy' for a full-grid scan.")
    preset = isinstance(shape,str) and shape=="k20"
    numbers = selected_options(option,functions)
    manual = None if preset else resolve_grid_shape(shape, min_points=2 if raster_scan else 3)
    x_range, y_range = _scan_ranges(x_range, y_range)
    grids = {n: input_grid(n, value_type, "k20" if preset else manual,
                           x_range=x_range, y_range=y_range, f_prior=f_prior,
                           regression_scaling=regression_scaling, raster_scan=raster_scan) for n in numbers}
    plans = _plan_sources(scan_mode, option, function_modes, functions,
                          grids, value_type,
                          settings, custom_function, device_function, raster_scan=raster_scan)
    if raster_scan:
        return _run_full_grid(grids, plans, value_type, scan_order=scan_order, scan_center=scan_center,
                              turn_spacing=turn_spacing, csv_path=csv_path, stage_csv_path=stage_csv_path,
                              data_dir=data_dir, verbose=verbose)
    if fmax_mode is None:
        fmax_mode = FMAX_MODE
    _check_refit(fmax_refit,compare_refit)
    paths=[Path(p).resolve() for p in (csv_path,stage_csv_path,refit_csv_path) if p]
    if len(paths)!=len(set(paths)):
        raise ValueError("Use separate files for the comparison table, stage log and refit results.")
    if refit_csv_path and not compare_refit:
        raise ValueError("Set COMPARE_REFIT=True to save the refit table.")
    refit_rows=[]
    # Start without a reference in measurement-only mode. Fit a separate model for validation.
    all_runs = {}
    comparison, stage_log = [], []
    for mode, sources in plans.items():
        options = tuple(sources)
        if verbose:
            print(f"\n▶ {SCAN_MODES[mode]} · Functions {list(options)}",flush=True)
        with (nullcontext() if verbose else redirect_stdout(StringIO())):
            group = {}
            for number in options:
                part = run_experiments(mode,(number,),value_type,grids[number].shape,
                    regression_scaling=grids[number].regression_scaling,
                    scan_order=scan_order, order_scope=order_scope, scan_center=scan_center, turn_spacing=turn_spacing,
                    regression_model=regression_model,center_mode=center_mode,threshold_policy=threshold_policy,
                    center_check=center_check,pilot_fraction=pilot_fraction,rbf_pilot_tuning=rbf_pilot_tuning,
                    phase_correction=phase_correction,base_stride=base_stride,var_threshold=var_threshold,
                    dynamic_rate=dynamic_rate,target_ratio=target_ratio,threshold_cost=threshold_cost,
                    roughness_guard=roughness_guard,rbf_configs=rbf_configs,x_range=x_range,y_range=y_range,
                    settings=settings,energy_fraction=energy_fraction,_sources=sources,
                    fmax_mode=fmax_mode,fmax_budget=fmax_budget,
                    fmax_refit=fmax_refit,_compare_refit=compare_refit,budget_control=budget_control,
                    compute_k10=compute_k10, detail_analysis=detail_analysis, smoothing=smoothing,
                    joint_stopping=joint_stopping, adaptive_tolerance=adaptive_tolerance, stage_tolerances=stage_tolerances, signal_mode=signal_mode,
                    adaptive_stage3_grid=adaptive_stage3_grid)
                for c,policies in part.items():
                    for p,models in policies.items():
                        target = group.setdefault(c,{}).setdefault(p,{})
                        for m,items in models.items():
                            target.setdefault(m,{}).update(items)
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
                    comparison.append(dict(row,scan_name=SCAN_MODES[mode],stages_completed=row["stages_run"]))
                for row in stage_rows({p:models}):
                    stage_log.append(dict(row,scan_mode=mode,scan_name=SCAN_MODES[mode],center_mode=c,
                                          threshold_policy=p,rbf_pilot_tuning=bool(rbf_pilot_tuning)))
    checks=[]
    for mode,c,p,m,n,item in iter_scans(all_runs):
        h=item["history"]
        if ([r["stage"] for r in h]!=list(range(1,len(h)+1)) or
            sum(r["new_measured"] for r in h)!=item["n_measured"] or
            item["n_measured"]!=int(item["mask"].sum())):
            raise RuntimeError("The sum of new points by stage does not match the final measurement count.")
        if mode==2 and any(k in item for k in ("ground_truth","ground_truth_k10","rmse_k10","rmse_final_grid")):
            raise RuntimeError("The measurement-only result unexpectedly contains reference data.")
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
    progress = [dict(scan_mode=mode, option=n, model=m, center=c, policy=p,
                     regression_scaling=item["regression_scaling"], **row)
                for mode,c,p,m,n,item in iter_scans(all_runs) for row in item["progress"]]
    return dict(progress=progress,experiments=all_runs,comparison=comparison,refit_comparison=refit_rows,stage_log=stage_log,mode_checks=checks,
                plan={mode:list(sources) for mode,sources in plans.items()})


def run_configured(**overrides):
    """Use the top-level settings with any overrides applied to this run only."""
    configuration=dict(scan_mode=SCAN_MODE,raster_scan=RASTER_SCAN,option=OPTION,
        function_modes=FUNCTION_MODES,functions=FUNCTIONS,
        value_type=VALUE_TYPE,shape=GRID_SHAPE,
        scan_order=SCAN_ORDER, order_scope=ORDER_SCOPE, scan_center=SCAN_CENTER, turn_spacing=TURN_SPACING,
        regression_model=REGRESSION_MODEL,regression_scaling=REGRESSION_SCALING,
        center_mode=CENTER_MODE,threshold_policy=THRESHOLD_POLICY,
        x_range=X_RANGE,y_range=Y_RANGE,base_stride=INITIAL_STRIDE,var_threshold=VAR_THRESHOLD,
        phase_correction=PHASE_CORRECTION,rbf_configs=RBF_MEMBERS,dynamic_rate=DYNAMIC_RATE,
        target_ratio=TARGET_RATIO,threshold_cost=THRESHOLD_COST,roughness_guard=ROUGHNESS_GUARD,
        center_check=CENTER_CHECK,pilot_fraction=PILOT_FRACTION,rbf_pilot_tuning=RBF_PILOT_TUNING,
        fmax_refit=FMAX_REFIT,compare_refit=COMPARE_REFIT,refit_csv_path=REFIT_CSV_PATH,
        energy_fraction=ENERGY_FRACTION,fmax_mode=FMAX_MODE,fmax_budget=FMAX_BUDGET,
        budget_control=BUDGET_CONTROL,settings=antenna_settings(),custom_function=CUSTOM_FUNCTION,device_function=DEVICE_FUNCTION,
        compute_k10=PREDICT_K10,verbose=VERBOSE,csv_path=CSV_PATH,stage_csv_path=STAGE_CSV_PATH,
        data_dir=DATA_DIR,detail_analysis=DETAIL_ANALYSIS,smoothing=JOINT_SMOOTHING,
        adaptive_stage3_grid=ADAPTIVE_STAGE3_GRID,
        signal_mode=SIGNAL_MODE, joint_stopping=JOINT_STOPPING,adaptive_tolerance=ADAPTIVE_TOLERANCE)
    configuration.update(overrides)
    if configuration["custom_function"] is example_function and configuration["value_type"] != VALUE_TYPE:
        configuration["custom_function"] = None
    return run_all(**configuration)


# Formal validation covers five synthetic signals and seven electric fields.
# ID 13 and registered instruments remain available for explicit user scans.
BENCHMARK_IDS = tuple(range(1, 13))
BENCHMARK_MODES = ("real", "complex")
BENCHMARK_MODELS = (1, 2)


def _check_benchmark_id(number):
    if not _integer(number) or number not in BENCHMARK_IDS:
        raise ValueError("Official benchmarks accept only IDs 1–12. Use OPTION=13 for a user scan.")


def check_benchmark_coverage(rows):
    expected = {(n, MODEL_NAMES[m], v) for n in BENCHMARK_IDS
                for m in BENCHMARK_MODELS for v in BENCHMARK_MODES}
    actual = {(row["option"], row["model"], row["value_type"]) for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Expected exactly one result for each of the 48 official combinations.")


def benchmark_summary(rows):
    """Sum independent readings and report the worst rates and errors in each group."""
    check_benchmark_coverage(rows)
    groups = [(MODEL_NAMES[m], v) for v in BENCHMARK_MODES for m in BENCHMARK_MODELS]
    summary = []
    for model, kind in groups + [(None, None)]:
        subset = [r for r in rows if model is None or
                  (r["model"] == model and r["value_type"] == kind)]
        summary.append({
            "신호": {"real":"실수", "complex":"복소수", None:"전체"}[kind],
            "모델": model or "전체",
            "조합 수": len(subset),
            "측정점 합계": sum(r["measured"] for r in subset),
            "최소 k=10 회피율(%)": min(r["avoidance_pct"] for r in subset),
            "최소 정답 기준 회피율(%)": min(r["truth_avoidance_pct"] for r in subset),
            "최대 입력 NRMSE(%)": max(100*r["nrmse_final"] for r in subset),
            "최대 k=10 NRMSE(%)": max(100*r["nrmse_k10"] for r in subset),
            "엄격 검정 통과": sum(bool(r["strict_pass"]) for r in subset),
        })
    return summary


def joint_benchmark_pair(n, mode, *, x_range=None, y_range=None, f_prior=None, regression_scaling=None,
                         detail_analysis=None, smoothing=None, budget_control=None,
                         joint_stopping=None, adaptive_tolerance=None, stage_tolerances=None, signal_mode=None,
                         adaptive_stage3_grid=None):
    """Repeat the accelerated scan with both regressors, omitting unused raw ensemble maps."""
    _check_benchmark_id(n)
    grid = input_grid(n, mode, x_range=x_range, y_range=y_range, f_prior=f_prior,
                      regression_scaling=regression_scaling)
    read,_ = make_reader(grid,n,mode,settings=antenna_settings())
    result, stages = [], []
    for model in BENCHMARK_MODELS:
        def acquire(stage,rc):
            return read(*grid.xy(rc).T)
        scan = _joint_sample(grid,mode,acquire,model,4,RBF_MEMBERS,.99,
                             0,"all",None,None,2048,detail_analysis=detail_analysis,smoothing=smoothing,
                             budget_control=budget_control, joint_stopping=joint_stopping,
                             adaptive_tolerance=adaptive_tolerance, stage_tolerances=stage_tolerances, signal_mode=signal_mode,
                             adaptive_stage3_grid=adaptive_stage3_grid)
        count = scan["n_measured"]
        if count!=scan["mask"].sum() or count!=len(np.unique(scan["coords"],axis=0)):
            raise RuntimeError("Measurement count mismatch")
        spec = scan["grid_k10"]
        if not spec:
            raise ValueError(f"No k=10 estimate for simulation {n}, {mode}, model {model}")
        target = grid.output_grid((spec["ny"],spec["nx"]))
        # Evaluate truth only after this scan finishes. Share the full reference across models.
        if model==1:
            truth = _fill_reference(scan,read)
            freq = estimate_ground_truth_f_max(truth,*grid.lengths)
        scan.update(has_ground_truth=True,ground_truth=truth,f_max_truth=freq,
                    f_max_relative_error_pct=100*abs(scan["f_max"]/freq-1),
                    prediction_grid_k10=target)
        scan["ground_truth_k10"] = _reference_k10(scan,target,read)[0]
        _audit_scan(scan)
        key = dict(option=n, model=MODEL_NAMES[model], value_type=mode,regression_scaling=grid.regression_scaling,
                   x0=grid.x[0],x1=grid.x[-1],y0=grid.y[0],y1=grid.y[-1],dx=grid.dx,dy=grid.dy,
                   early_local=scan["early_local"], adaptive_order=scan["adaptive_order"],
                   adaptive_stage3_grid=scan["adaptive_stage3_grid"],
                   cubic_backend=scan["cubic_backend"], joint_reuse=scan["joint_reuse"], smoothing=scan["smoothing"],
                   requested_signal_mode=scan["requested_signal_mode"], signal_mode=scan["signal_mode"],
                   signal_screen_n=scan["signal_screen_n"],
                   requested_joint_stopping=scan["requested_joint_stopping"], low_noise_threshold=scan["low_noise_threshold"],
                   joint_stopping=scan["joint_stopping"], adaptive_tolerance=scan["adaptive_tolerance"])
        row = dict(**key,ny=grid.ny,nx=grid.nx,k10_ny=target.ny,k10_nx=target.nx,
                   measured=count,avoidance_pct=100*scan["avoidance_ratio"],
                   calibration_n=scan["calibration_n"],validation_n=scan["validation_n"],
                   estimated_noise_ratio=scan["estimated_noise_ratio"],prediction_tolerance=scan["prediction_tolerance"],
                   stages=len(scan["history"]),local_min_stage=scan["local_min_stage"],
                   f_max=scan["f_max"],truth_f_max=freq,frequency_error_pct=scan["f_max_relative_error_pct"],
                   stop=scan["stop_reason"],**scan["audit"])
        result.append(row)
        for h in scan["history"]:
            stages.append(dict(**key,stage=h["stage"],method=h["method"],measured=h["cum_measured"],
                               budget_control=scan["controlled"],budget_limit=h["budget"],
                               working_ny=h["working_shape"][0],working_nx=h["working_shape"][1],
                               new=h["new_measured"],checked=h["checked"],transfer_degree=h.get("transfer_degree"),
                               calibration_n=h["calibration_n"],validation_n=h["validation_n"],
                               validation_pass=h["validation_pass"], validation_nrmse=h["validation_nrmse"],
                               **{key: h[key] for key in ("validation_kind", "validation_score", "validation_worst",
                                                       "validation_sigma", "validation_limit", "validation_bend")},
                               estimated_noise_ratio=h["estimated_noise_ratio"],prediction_tolerance=h["prediction_tolerance"],
                               transfer_n=h.get("transfer_n",0),
                               f_max=h["stage_fmax"],change=h["frequency_change"],check=h["check_nrmse"],
                               nrmse=_relative_error(h["mu_map"],truth),
                               **_stage_change_fields(h)))
            if "stage_test" in h:
                stages[-1].update(stage_test=h["stage_test"], tolerance_pass=h["tolerance_pass"],
                                  confirmation_tolerance=h["confirmation_tolerance"], corrected_check=h["corrected_check"])
        print(n,mode,model,count,row["nrmse_final"],row["strict_pass"],row["stop"],flush=True)
        del scan
    return result,stages


def _smoothing_map_times(scan, shape, orders):
    """Replay the stage 3 fit and one output map per method without any new readings."""
    grid = scan["grid"]
    nodes = [_nodes(n, k) for n, k in zip(grid.shape, scan["history"][2]["working_shape"])]
    values = scan["measured"][np.ix_(*nodes)]
    axes = grid.unit_axes(nodes)
    backend = _stage_cubic_backend(scan["cubic_backend"], 3)
    times = {method: [] for method in orders[0]}
    for order in orders:
        for method in order:
            start = perf_counter()
            info = {} if scan["joint_stopping"] == "continuous_noise" else None
            surface, _ = _smooth_surface(axes, values, smoothing=method, cubic_backend=backend, noise_info=info)
            field = surface(shape)
            times[method].append(1000 * (perf_counter() - start))
            del surface, field
    return {method: float(np.median(samples)) for method, samples in times.items()}


def noise_benchmark(number, trials=5, seed_base=202600, model=2, *, x_range=None, y_range=None, f_prior=None,
                    regression_scaling=None, smoothing=None, budget_control=None,
                    joint_stopping=None, adaptive_tolerance=None, stage_tolerances=None, signal_mode=None,
                    adaptive_stage3_grid=None, snr_db=40., scan_order=0):
    """Simulate complex Gaussian noise at the requested SNR (40 dB by default).

    Use smoothing="all" to compare backends on identical noisy fields. The controller
    receives only requested samples. The clean k=5 and k=10 references are for scoring.
    Processing time includes the joint controller and output map, excluding reader calls and scoring.
    The comparison also times the fit and one output map separately on the same smoothing grid.
    """
    from itertools import permutations
    if number not in range(6,13):
        raise ValueError("The noise suite covers electric fields 6 through 12.")
    if not _integer(trials) or trials < 1:
        raise ValueError("Set trials to a positive integer.")
    if (isinstance(snr_db, (bool, np.bool_)) or not isinstance(snr_db, (float, int, np.number))
            or not np.isrealobj(snr_db) or not np.isfinite(snr_db)):
        raise ValueError("snr_db must be a finite real number.")
    with np.errstate(over="ignore", under="ignore"):
        noise_fraction = float(np.power(10., -float(snr_db)/20))
    if not (0 < noise_fraction < np.inf):
        raise ValueError("snr_db gives a noise scale outside the representable range.")
    methods = SMOOTHING_METHODS if smoothing == "all" else (_resolve_smoothing(smoothing),)
    orders = tuple(permutations(methods))
    grid = input_grid(number, "complex", x_range=x_range, y_range=y_range, f_prior=f_prior,
                      regression_scaling=regression_scaling)
    read,_ = make_reader(grid,number,"complex",settings=antenna_settings())
    clean = read(*np.meshgrid(grid.x,grid.y))
    scale = np.sqrt(np.mean(abs(clean)**2))
    reference_f = estimate_ground_truth_f_max(clean,*grid.lengths)
    target = uniform_grid_stats(reference_f,0,*grid.lengths,k=10)
    shape = target["ny"],target["nx"]
    output = grid.output_grid(shape)
    truth = read(*np.meshgrid(output.x,output.y))
    target5 = uniform_grid_stats(reference_f,0,*grid.lengths,k=5)
    shape5 = target5["ny"], target5["nx"]
    output5 = grid.output_grid(shape5)
    truth5 = read(*np.meshgrid(output5.x,output5.y))
    rows = []
    for trial in range(1,trials+1):
        seed = seed_base+10*number+trial
        rng = np.random.default_rng(seed)
        obs = clean+noise_fraction*scale/np.sqrt(2)*(rng.standard_normal(grid.shape)+1j*rng.standard_normal(grid.shape))

        def acquire(stage,rc):
            return obs[tuple(rc.T)]

        # Rotate execution order without changing the random field or the order of reported rows.
        order = orders[((number-6)*trials+trial-1) % len(orders)]
        runs = {}
        for method in order:
            start = perf_counter()
            scan = _joint_sample(grid,"complex",acquire,model,4,RBF_MEMBERS,.99,scan_order,"all",None,None,2048,
                                 smoothing=method, detail_analysis=False if len(methods)>1 else None,
                                 budget_control=budget_control, joint_stopping=joint_stopping,
                                 adaptive_tolerance=adaptive_tolerance, stage_tolerances=stage_tolerances, signal_mode=signal_mode,
                                 adaptive_stage3_grid=adaptive_stage3_grid)
            pred = scan["joint_surface"](shape)
            processing_ms = 1000*(perf_counter()-start-scan["timing"]["acquisition"])
            valid = (abs(pred)>0)&(abs(truth)>0)
            count = scan["n_measured"]
            avoidance = 100*(1-count/target["total"])
            estimated = 100*scan["avoidance_ratio"]
            error = 100*_relative_error(pred,truth)
            avoidance5 = 100*(1-count/target5["total"])
            error5 = 100*_relative_error(scan["joint_surface"](shape5),truth5)
            last = scan["history"][-1]
            row = dict(ID=number,model=model,trial=trial,M=count,N=target["total"],A=avoidance,
                       snr_db=float(snr_db),N5=target5["total"],A5=avoidance5,E5=error5,
                       N10=target["total"],A10=avoidance,E10=error,
                       joint5=bool(avoidance5>=50 and error5<=1),joint10=bool(avoidance>=50 and error<=1),
                       smoothing_weight=scan["smoothing_weight"],smoothing_noise_ratio=scan["smoothing_noise_ratio"],
                       pooled_checks=last.get("pooled_checks"),
                       budget_control=scan["controlled"],budget_limit=scan["budget"],
                       adaptive_stage3_grid=scan["adaptive_stage3_grid"],
                       smoothing_requested=method,smoothing=scan["smoothing"],processing_ms=processing_ms,
                       requested_signal_mode=scan["requested_signal_mode"],signal_mode=scan["signal_mode"],
                       signal_screen_n=scan["signal_screen_n"],
                       requested_joint_stopping=scan["requested_joint_stopping"],low_noise_threshold=scan["low_noise_threshold"],
                       joint_stopping=scan["joint_stopping"],adaptive_tolerance=scan["adaptive_tolerance"],
                       validation_n=scan["validation_n"],calibration_n=scan["calibration_n"],
                       validation_nrmse=last["validation_nrmse"],validation_pass=last["validation_pass"],
                       estimated_noise_ratio=scan["estimated_noise_ratio"],prediction_tolerance=scan["prediction_tolerance"],
                       regression_scaling=grid.regression_scaling,
                       error=error,amp=_rmse(abs(pred),abs(truth)),
                       amplitude_nrmse_pct=100*_relative_error(abs(pred),abs(truth)),
                       phase=np.sqrt(np.mean(np.angle(pred[valid]*truth[valid].conj())**2)),
                       early_local=scan["early_local"],adaptive_order=scan["adaptive_order"],
                       stages=last["stage"],method=scan["joint_method"],check=last["check_nrmse"],
                       corrected=last["corrected_check"],sigma=last["noise_rms"],
                       stop=scan["stop_reason"],freq=scan["f_max"],seed=seed,reference_f=reference_f,
                       estimated_A=estimated,input_error=100*_relative_error(scan["accelerated_final"],clean),
                       passed=bool(min(avoidance,estimated)>=50 and error<=1))
            runs[method] = row, scan["coords"], scan["stages"]
        map_times = {}
        if len(methods) > 1 and scan["smoothing"] is not None:
            map_times = _smoothing_map_times(scan, shape, orders)
        for method in methods:
            row, coords, stages = runs[method]
            if len(methods)>1:
                row["smoothing_map_ms"] = map_times.get(method)
                _, ref_coords, ref_stages = runs["qr"]
                row["same_route_as_qr"] = (np.array_equal(coords,ref_coords)
                                            and np.array_equal(stages,ref_stages))
            rows.append(row)
    return rows


def compare_smoothing(trials=5, seed_base=202600, models=BENCHMARK_MODELS, **grid_options):
    """Compare all smoothers on simulated complex fields 6–12 without accessing instruments."""
    models = tuple(models)
    rows = [row for model in models for number in range(6,13)
            for row in noise_benchmark(number, trials, seed_base, model, smoothing="all", **grid_options)]
    for model in models:
        for method in SMOOTHING_METHODS:
            group = [r for r in rows if r["model"] == model and r["smoothing_requested"] == method]
            active = [r for r in group if r["smoothing"] == method]
            print(f"{MODEL_NAMES[model]} {method}: smoothing used in {len(active)}/{len(group)} scans")
            if active:
                print(f"  Median k=10 NRMSE {np.median([r['error'] for r in active]):.5f}% | "
                      f"Median fit and output map {np.median([r['smoothing_map_ms'] for r in active]):.3f} ms | "
                      f"Median processing time {np.median([r['processing_ms'] for r in active]):.3f} ms | "
                      f"Same route as QR {sum(r['same_route_as_qr'] for r in active)}/{len(active)}")
    return rows


def benchmark_case(number, model, mode, shape="k20", *, x_range=None, y_range=None, f_prior=None,
                   regression_scaling=None):
    """Compare the two budget settings on the same input and controlled k=10 output grids."""
    _check_benchmark_id(number)
    grid = input_grid(number, mode, shape, x_range=x_range, y_range=y_range, f_prior=f_prior,
                      regression_scaling=regression_scaling)
    shape = grid.shape

    def execute(control):
        with redirect_stdout(StringIO()):
            return run_selected(1,number,mode,shape,x_range=grid.x_range,y_range=grid.y_range,
                settings=antenna_settings(),regression_model=model,regression_scaling=grid.regression_scaling,
                center_check=True,center_mode=2,threshold_policy=2,phase_correction=4,
                var_threshold="auto",rbf_pilot_tuning=True,fmax_mode=2,fmax_refit=2,
                budget_control=control)[number]

    baseline = execute(False)
    current = execute(True)
    spec = current["grid_k10"]
    previous = None
    if spec:
        if "joint_surface" in baseline:
            previous = baseline["joint_surface"]((spec["ny"], spec["nx"]))
        else:
            _, previous = predict_k10(dict(baseline,grid_k10=spec,prediction_k10=None))
    old_final = baseline["audit"]["nrmse_final"]
    old_k10 = _relative_error(previous,current["ground_truth_k10"])
    audit = current["audit"]
    maintained = all(a is not None and b is not None and a<=b
                     for a,b in ((audit["nrmse_final"],old_final),(audit["nrmse_k10"],old_k10)))
    def percent(item):
        rate = item["avoidance_ratio"]
        return None if rate is None else 100*rate
    return dict(option=number,model=MODEL_NAMES[model],mode=mode,ny=shape[0],nx=shape[1],
                regression_scaling=grid.regression_scaling,
                baseline_stages=len(baseline["history"]),baseline_stop=baseline["stop_reason"],
                baseline_measured=baseline["n_measured"],baseline_avoidance_pct=percent(baseline),
                baseline_truth_avoidance_pct=baseline["audit"]["truth_avoidance_pct"],
                measured=current["n_measured"],extra_probes=current["n_fmax_extra"],
                f_max=current["f_max"],truth_fmax=current["f_max_truth"],avoidance_pct=percent(current),
                baseline_final=old_final,baseline_same_k10=old_k10,
                ensemble_final=_relative_error(current["prediction"],current["ground_truth"]),
                ensemble_k10=_relative_error(current["prediction_k10"],current["ground_truth_k10"]),
                early_local=current.get("early_local"),adaptive_order=current.get("adaptive_order"),
                stages=len(current["history"]),stop=current["stop_reason"],
                k10_nx=spec["nx"] if spec else None,k10_ny=spec["ny"] if spec else None,**audit,
                maintained=maintained,joint_pass=maintained and audit["avoidance_pass"])


def benchmark_all(shape="k20", path="benchmark_k20_run.csv", numbers=BENCHMARK_IDS,
                  models=BENCHMARK_MODELS, modes=BENCHMARK_MODES, *, x_range=None, y_range=None, f_prior=None,
                  regression_scaling=None):
    """Save progress after each case. Never call registered instruments or user functions."""
    numbers = tuple(numbers)
    for n in numbers:
        _check_benchmark_id(n)
    rows = []
    for n in numbers:
        for model in models:
            for mode in modes:
                rows.append(benchmark_case(n,model,mode,shape,x_range=x_range,y_range=y_range,f_prior=f_prior,
                                           regression_scaling=regression_scaling))
                if path:
                    Path(path).parent.mkdir(exist_ok=True,parents=True)
                    save_comparison(rows,path)
    if rows:
        for key in ("avoidance_pass","maintained","joint_pass","strict_pass"):
            print(key,sum(bool(r[key]) for r in rows),"/",len(rows))
    return rows


def label_phase_scale(colorbar):
    colorbar.set_ticks(
        [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], labels=[r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
    )


def draw_component(ax, data, name, *, normalized=False, grid=None, limits=None):
    """Use a cyclic scale for phase and observed or shared limits for other components."""
    if name == "Phase":
        style = dict(cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi)
    else:
        style = dict(cmap="viridis")
        if limits is not None:
            style.update(vmin=limits[0], vmax=limits[1])
        elif normalized:
            style.update(vmin=0.0, vmax=1.0)
    grid = grid or ScanGrid(data.shape, X_RANGE, Y_RANGE, prediction_only=True)
    return grid.imshow(ax, data, **style)


def _shared_limits(name, *arrays):
    """Use the same color scale for predictions and references or for all stages."""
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
    """Show measured points on the final grid, with both rates once acquisition is complete."""
    grid = grid if isinstance(grid, ScanGrid) else ScanGrid(grid, X_RANGE, Y_RANGE)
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


def plot_raster(item):
    """Display the raw measured field on its physical grid without resampling."""
    fields = image_components(item["measured"])
    grid = item["grid"]
    fig, axes = plt.subplots(1, len(fields), squeeze=False, constrained_layout=True,
                             figsize=(6 * len(fields), 5))
    for ax, (name, values) in zip(axes.flat, fields.items()):
        image = draw_component(ax, values, name, grid=grid)
        bar = fig.colorbar(image, ax=ax, shrink=.8, label=_component_label(name, item["antenna"]))
        if name == "Phase":
            label_phase_scale(bar)
        if item["antenna"]:
            ax.set(xlabel="x (m)", ylabel="y (m)")
        ax.set_title(name)
    fig.suptitle(f"{item['order_name']} · {item['option']} · {item['function_name']} · "
                 f"{grid.ny} × {grid.nx} · {item['n_measured']:,} readings")
    return fig


def raster_plots(report):
    """Yield one measured field per function, including both components for complex data."""
    for group in report["raster_results"].values():
        for number, item in group.items():
            if item["fresh_reads"] and (PLOT_OPTIONS is None or number in selected_options(PLOT_OPTIONS, FUNCTIONS)):
                yield number, plot_raster(item)


def show_measurement_results(result):
    """Display predicted fields and measurement locations in the same coordinate system."""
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
    # Reserve space below the x-axis label for the colorbar, even on wide grids.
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
    """Compare the full ensemble mean and ground truth on a shared scale for each component."""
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


def plot_accelerated(scan):
    """Show the two accelerated fields used by the audit, with a shared error scale."""
    target = scan.get("prediction_grid_k10")
    if target is None:
        return None
    fields = [scan["accelerated_final"],scan["accelerated_k10"]]
    view = [np.abs(a) for a in fields] if np.iscomplexobj(fields[0]) else fields
    label = "Amplitude" if np.iscomplexobj(fields[0]) else "Value"
    known = scan["has_ground_truth"]
    row_height = 1.1 + 3.7 / scan["grid"].display_ratio
    fig,axes = plt.subplots(2 if known else 1,2,figsize=(10,row_height*(2 if known else 1)),
                            squeeze=False,constrained_layout=True)
    axis_unit = " (m)" if scan.get("antenna") else ""
    limits = _shared_limits(label,*view)
    if known:
        errors = [np.abs(a-scan[key]) for a,key in zip(fields,("ground_truth","ground_truth_k10"))]
        high = max(float(np.max(a)) for a in errors)
    for i,(g,name,key) in enumerate(((scan["grid"],"Input","nrmse_final"),(target,"k=10","nrmse_k10"))):
        im = draw_component(axes[0,i],view[i],label,grid=g,limits=limits)
        axes[0,i].set_title(f"{name}   {g.nx} × {g.ny}")
        g.set_axes(axes[0,i],5)
        axes[0,i].set(xlabel="x"+axis_unit,ylabel="y"+axis_unit)
        if known:
            err = g.imshow(axes[1,i],errors[i],cmap="magma",vmin=0,vmax=high or 1.)
            g.set_axes(axes[1,i],5)
            axes[1,i].set(xlabel="x"+axis_unit,ylabel="y"+axis_unit)
            score = scan["audit"][key]
            axes[1,i].set_title(f"NRMSE   {score:.4%}" if score is not None else "NRMSE unavailable")
    field_unit = " (V/m)" if scan.get("antenna") else ""
    fig.colorbar(im,ax=axes[0],label=label+field_unit,shrink=.85)
    if known:
        fig.colorbar(err,ax=axes[1],label="Absolute error"+field_unit,shrink=.85)
    fig.suptitle(f"Accelerated prediction   ·   {scan['audit']['interpolation']}   ·   "
                 f"{scan['n_measured']:,} readings   ·   {scan['avoidance_ratio']:.2%} avoided at k=10")
    return fig


def plot_k10_prediction(scan, target, mean):
    """Show only k=10 predictions. The input grid plot shows the measured locations."""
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
    """Plot ground truth, ensemble mean and absolute error on the final grid above the k=10 grid."""
    if not scan.get("has_ground_truth") or scan.get("ground_truth_k10") is None:
        raise ValueError("To compare both grids, enable k=10 prediction in validation mode.")
    grids = (scan["grid"], scan["prediction_grid_k10"])
    pairs = ((scan["ground_truth"], scan["prediction"]),
             (scan["ground_truth_k10"], scan["prediction_k10"]))
    names = ("Amplitude", "Phase") if np.iscomplexobj(pairs[0][0]) else ("Value",)
    if component not in names:
        raise ValueError("Choose a component from " + ", ".join(names))

    rows = []
    for grid, (truth, mean) in zip(grids, pairs):
        if grid is None or mean is None or truth.shape != grid.shape or mean.shape != grid.shape:
            raise ValueError("Check the reference and prediction array shapes on each grid.")
        ref = image_components(truth)[component]
        pred = image_components(mean)[component]
        # Use raw predictions before replacing samples. Compare phase by the shortest angular difference.
        rows.append((ref, pred, component_error(pred, ref, component)))

    phase = component == "Phase"
    antenna = scan.get("antenna")
    kind = "Amplitude" if antenna and component == "Value" else component
    unit = " rad" if phase else (" V/m" if antenna else "")
    axis_unit = " (m)" if antenna else ""
    # Preserve each grid and align only the color scales and physical axis limits.
    limits = _shared_limits(component, rows[0][0], rows[0][1], rows[1][0], rows[1][1])
    upper = np.pi if phase else max(float(row[2].max()) for row in rows)
    if phase and scan.get("phase_info", {}).get("selected"):
        # Use a shared error range for both rows to make small residuals visible after correction.
        peak = max(float(np.max(row[2], where=np.isfinite(row[2]), initial=0.)) for row in rows)
        if 0 < peak < np.pi / 4:
            upper = max(peak, 1e-10)
    notes = [antenna_caption(antenna)] if antenna else []
    if phase and any(not np.isfinite(row[2]).all() for row in rows):
        notes.append("Gray indicates undefined phase at zero amplitude")

    # Set spacing in inches to align axes and colorbars across both rows.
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
            # Align the endpoints and leave space for the row and column labels.
            ax.set(xlim=source.x_range, ylim=source.y_range[::-1], aspect="equal", xlabel="", ylabel="")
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
    """Show both grids in validation mode and only the k=10 predictions in measurement-only mode."""
    mean = scan.get("prediction_k10")
    if mean is None:
        return
    if not scan["has_ground_truth"]:
        yield "Prediction", plot_k10_prediction(scan, scan["prediction_grid_k10"], mean)
        return
    for name in (("Amplitude", "Phase") if np.iscomplexobj(mean) else ("Value",)):
        yield name, plot_k10_comparison(scan, name)


def plot_scan_results(ground_truth, measured_mask, stage_history, last_stats):
    """Display ground truth, reconstruction, absolute error and progress by stage."""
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
    complexity_ax.set_title("Reconstruction · fourth derivative" if last_stats.get("joint") else "Sampling complexity\n4th derivative + local 2D FFT")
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
    """Compare component-wise absolute errors and ensemble standard deviations at unmeasured locations."""
    final = stage_history[-1]
    if measured_mask.all():
        print("All pixels were measured. No unmeasured pixels remain for comparison.")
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
    # Group pixels with identical standard deviations together and skip empty bins.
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
    label = {"Value": "Real value", "Amplitude": "Amplitude", "Phase": "Phase (rad)"}[name]
    if antenna and name != "Phase":
        label = "Amplitude (V/m)"
    print(
        f"{label} | Unmeasured pixels {error.size:,} | Mean absolute error {error.mean():.5f} | "
        f"Mean standard deviation {sigma.mean():.5f}"
    )
    print(f"Pearson correlation r = {r_text} | Fraction with absolute error above sigma {np.mean(error > sigma):.2%}")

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


def _stage_change_map(previous, current, key):
    """The RMS of the finite pixel values equals the corresponding stage statistic."""
    if key == "delta_phase_mrad":
        valid = (np.abs(previous) > 0) & (np.abs(current) > 0)
        phase = np.abs(np.angle(current * np.conj(previous)))
        phase[~valid] = np.nan
        return 1000 * phase
    if key == "delta_amplitude_pct":
        previous, current = np.abs(previous), np.abs(current)
    elif key != "delta_s_pct":
        raise ValueError(f"Unknown change metric: {key}")
    rms = np.linalg.norm(previous.ravel()) / np.sqrt(previous.size)
    if not rms:
        return np.full(previous.shape, np.nan)
    return 100 * np.abs(current - previous) / rms


def plot_stage_change_maps(scan):
    """Yield one figure per quantity, with a common scale across adjacent stages."""
    pairs = stage_change_rows(scan)
    if not pairs:
        return
    from matplotlib.colors import PowerNorm
    images = [h.get("stage_snapshot", h)["mu_map"] for h in scan["history"]]
    grid = scan["grid"]
    cols = 2 if len(pairs) == 4 else min(3, len(pairs))
    rows = (len(pairs) + cols - 1) // cols
    size = (max(6.5, 4.1 * cols + 1.0), 1.0 + rows * (1.1 + 3.1 / grid.display_ratio))
    cmap = plt.get_cmap("magma").with_extremes(bad="#d1d5db")
    for key, _ in stage_change_columns(scan["mode"]):
        name, unit = {"delta_s_pct": ("Field", "%"),
                      "delta_amplitude_pct": ("Amplitude", "%"),
                      "delta_phase_mrad": ("Phase", " mrad")}[key]
        fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False, constrained_layout=True)
        fig.suptitle(f"{name} change  ·  Case {scan['option']}  ·  {scan['model_name']}  ·  "
                     f"{SCAN_MODES[scan['scan_mode']]}", fontsize=13, fontweight="bold")
        artists = []
        peak = 0.
        for ax, pair, prev, curr in zip(axes.flat, pairs, images, images[1:]):
            title = f"{pair['from_stage']} → {pair['to_stage']}"
            if pair[key] is None:
                ax.text(.5, .5, f"{title}\nUndefined", ha="center", va="center", transform=ax.transAxes)
                ax.axis("off")
                continue
            change = _stage_change_map(prev, curr, key)
            peak = max(peak, np.nanmax(change))
            artists.append(grid.imshow(ax, change, cmap=cmap))
            # Keep isolated changes visible when the full grid is reduced to a panel.
            active = (prev != curr) & (change > 0)
            if 0 < np.count_nonzero(active) <= min(256, .01 * change.size):
                xy = grid.xy(np.argwhere(active))
                artists.append(ax.scatter(*xy.T, c=change[active], cmap=cmap, s=14, linewidths=0))
            ax.set_title(f"{title}    RMS {pair[key]:.5g}{unit}", fontsize=10)
            ax.tick_params(labelsize=8)
        for ax in list(axes.flat)[len(pairs):]:
            ax.axis("off")
        if artists:
            norm = PowerNorm(gamma=.5, vmin=0, vmax=peak or 1.)
            for artist in artists:
                artist.set_norm(norm)
            if peak:
                label = ("Absolute relative phase (mrad)" if name == "Phase" else
                         f"Absolute {name.lower()} change (% of previous RMS)")
                fig.colorbar(artists[0], ax=axes, shrink=.86, pad=.02, label=label)
        yield name, fig


def plot_stage_progression(ground_truth, stage_history):
    """Show the same input-grid images used for stage changes in either scan mode."""
    grid, antenna = stage_history[-1]["grid"], stage_history[-1].get("antenna")
    snapshots = [h.get("stage_snapshot", h) for h in stage_history]
    components = [image_components(h["mu_map"]) for h in snapshots]
    references = image_components(ground_truth) if ground_truth is not None else {}
    for name in components[0]:
        height = 2.0 + 6.8 / max(1.0, grid.display_ratio)
        fig, axes = plt.subplots(2, 4, figsize=(16, height), constrained_layout=True)
        reference = references.get(name)
        images = [fields[name] for fields in components]
        limits = _shared_limits(name, *images) if reference is None else _shared_limits(name, reference, *images)
        label = _component_label(name, antenna)
        key, change, unit = {"Value": ("delta_s_pct", "Δₛ", "%"),
                             "Amplitude": ("delta_amplitude_pct", "Amplitude Δ", "%"),
                             "Phase": ("delta_phase_mrad", "Phase RMS", " mrad")}[name]
        fig.suptitle(f"Reconstruction by stage · {label}", fontsize=15, fontweight="bold")
        for ax, h, snapshot, data in zip(axes.flat, stage_history, snapshots, images):
            im = draw_component(ax, data, name, limits=limits, grid=grid)
            pts = grid.xy(snapshot["new_coords"])
            if len(pts):
                ax.scatter(*pts.T, s=3.5, c="red", alpha=0.7)
            details = []
            if key in h:
                delta = h[key]
                details.append(f"{change} {delta:.4g}{unit}" if delta is not None else f"{change} —")
            if reference is not None:
                details.append(_rmse_caption(component_error(data, reference, name), name, antenna))
            detail = " · ".join(details)
            ax.set_title(f"Stage {h['stage']} · +{len(pts):,} pts · {snapshot['cum_measured']:,} total\n"
                         f"{detail}", fontsize=9.5)
            ax.tick_params(labelsize=8)
        for unused in list(axes.flat)[len(stage_history):]:
            unused.axis("off")
        if reference is not None:
            ax_gt = axes.flat[-1]
            ax_gt.axis("on")
            im = draw_component(ax_gt, reference, name, limits=limits, grid=grid)
            ax_gt.set_title("Ground truth")
            ax_gt.tick_params(labelsize=8)
        bar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01, label=label)
        if name == "Phase":
            label_phase_scale(bar)
        yield name, fig


def main():
    """Run with the configured defaults and apply command-line overrides."""
    import argparse
    parser=argparse.ArgumentParser(description="Adaptive scanning or single-stage full-grid acquisition")
    parser.add_argument("--raster", "--full-grid", action=argparse.BooleanOptionalAction, default=RASTER_SCAN,
                        help="Read every point in Stage 1 using --scan-order (default raster), without adaptive processing")
    parser.add_argument("--scan-mode",type=int,choices=(0,1,2),default=SCAN_MODE,help="0 both where available, 1 validation, 2 measurement only")
    parser.add_argument("--scan-order", choices=(*SCAN_ORDER_KEYS, "0", "1", "2", "3"), default=SCAN_ORDER,
                        help="0 original order, 1 expanding rings, 2 spiral, 3 row-by-row raster")
    parser.add_argument("--order-scope",choices=("all","centers"),default=ORDER_SCOPE)
    parser.add_argument("--scan-center",nargs=2,type=float,metavar=("X","Y"),default=SCAN_CENTER)
    parser.add_argument("--turn-spacing",type=float,default=TURN_SPACING)
    parser.add_argument("--route-stage",type=int,choices=range(1,8),default=ROUTE_STAGE)
    parser.add_argument("--compare-smoothing", action="store_true",
                        help="Run only the 40 dB smoothing comparison on simulated complex cases 6-12")
    parser.add_argument("--signal-mode", choices=SIGNAL_MODES, default=SIGNAL_MODE,
                        help="Keep legacy routing, review classifications with auto, freeze the Stage 2 "
                             "choice with auto_once, or force a signal mode for Joint Scan.")
    parser.add_argument("--adaptive-stage3-grid", action=argparse.BooleanOptionalAction,
                        default=ADAPTIVE_STAGE3_GRID, help="Reassess frequency stability and bandwidth before each global grid from Stage 3")
    parser.add_argument("--joint-stopping", choices=JOINT_STOPPING_RULES, default=JOINT_STOPPING,
                        help="The default low_noise_only selects regional checks at or below 0.40%% estimated noise "
                             "for real data or 0.50%% for complex data. Use stagewise for shared limits, "
                             "continuous_noise for noise-dependent spectral smoothing and stopping, "
                             "stagewise_by_mode for examples or stagewise_optimized for fitted limits. "
                             "The two mode-specific rules require --signal-mode auto, auto_once, low_frequency, "
                             "high_frequency or defect. Automatic and manual fits are separate.")
    parser.add_argument("--stage-tolerance", action="append", metavar="STAGE=LIMIT[,SECONDARY]",
                        help="Override a stagewise row in fractions. Repeat for multiple stages, "
                             "e.g. --stage-tolerance 2=.001 --stage-tolerance 5=.003,.01.")
    parser.add_argument("--adaptive-tolerance", type=float, default=ADAPTIVE_TOLERANCE,
                        help="Override the adaptive base as a fraction. Defaults to 0.0075 for real data and 0.003 for complex data.")
    parser.add_argument("--joint-smoothing", choices=SMOOTHING_METHODS, default=JOINT_SMOOTHING,
                        help="Smoother used only when the joint controller detects noise")
    parser.add_argument("--regression-scaling", choices=("minmax","standard","isotropic"),
                        default=REGRESSION_SCALING, help="Coordinate scaling shared by Multi-KNN and Multi-RBF")
    parser.add_argument("--model",type=int,choices=(0,1,2),default=REGRESSION_MODEL,help="0 both, 1 Multi-KNN, 2 Multi-RBF")
    parser.add_argument("--option",nargs="+",default=OPTION,help="all for all sources, 0 for built-in functions 1-5, or one or more function IDs")
    parser.add_argument("--function-modes",nargs="+",metavar="N=M",help="Override modes per function, e.g. 1=1 2=2 3=0")
    parser.add_argument("--value-type",choices=("real","complex"),default=VALUE_TYPE)
    parser.add_argument("--shape",nargs=2,type=int,metavar=("NY","NX"),default=None)
    parser.add_argument("--x-range", nargs=2, type=float, metavar=("X0","X1"), default=X_RANGE)
    parser.add_argument("--y-range", nargs=2, type=float, metavar=("Y0","Y1"), default=Y_RANGE)
    parser.add_argument("--f-prior", type=float, default=F_PRIOR, help="Prior frequency in cycles per unit for the k20 grid")
    parser.add_argument("--center-mode",type=int,choices=(0,1,2),default=CENTER_MODE)
    parser.add_argument("--threshold-policy",type=int,choices=(0,1,2),default=THRESHOLD_POLICY)
    parser.add_argument("--fmax-refit",type=int,choices=(0,1,2),default=FMAX_REFIT)
    parser.add_argument("--compare-refit",action=argparse.BooleanOptionalAction,default=COMPARE_REFIT)
    parser.add_argument("--fmax-mode",type=int,choices=(0,1,2),default=FMAX_MODE)
    parser.add_argument("--fmax-budget",type=int,default=FMAX_BUDGET)
    parser.add_argument("--energy-fraction",type=float,default=ENERGY_FRACTION,help="Cumulative energy fraction for f_max in (0, 1]")
    parser.add_argument("--plots",action=argparse.BooleanOptionalAction,default=SHOW_PLOTS)
    parser.add_argument("--detail-analysis", action=argparse.BooleanOptionalAction, default=DETAIL_ANALYSIS,
                        help="Compute image changes, write stage_changes.csv and, with plots enabled, save change maps")
    parser.add_argument("--error-vs-sigma",action=argparse.BooleanOptionalAction,default=SHOW_ERROR_VS_SIGMA,
                        help="Save absolute error vs. ensemble standard deviation plots for unmeasured validation points")
    parser.add_argument("--tune-rbf",action=argparse.BooleanOptionalAction,default=RBF_PILOT_TUNING)
    parser.add_argument("--output",type=Path,default=Path("results_retrain"))
    parser.add_argument("--budget-control",action=argparse.BooleanOptionalAction,default=BUDGET_CONTROL,
                        help="Limit cumulative readings (default on). --no-budget-control keeps Joint Scan active.")
    args=parser.parse_args()
    stage_tolerances = None
    if args.stage_tolerance:
        stage_tolerances = {}
        try:
            for spec in args.stage_tolerance:
                number, values = spec.split("=")
                stage = int(number)
                if stage in stage_tolerances:
                    parser.error(f"Duplicate tolerance for stage {stage}.")
                limits = tuple(map(float, values.split(",")))
                stage_tolerances[stage] = limits + (None,) if stage == 2 else limits
        except ValueError as exc:
            parser.error(f"Invalid --stage-tolerance. {exc}")
    if stage_tolerances is not None or args.joint_stopping in MODE_STAGEWISE_RULES:
        try:
            _prepare_stage_schedules(args.joint_stopping, stage_tolerances, args.signal_mode)
        except ValueError as exc:
            parser.error(str(exc))
    if args.raster and args.compare_smoothing:
        parser.error("--compare-smoothing requires adaptive scanning. Disable --full-grid or --raster to run it.")
    args.output.mkdir(parents=True,exist_ok=True)
    if args.compare_smoothing:
        models = (args.model,) if args.model else BENCHMARK_MODELS
        rows = compare_smoothing(models=models, x_range=args.x_range, y_range=args.y_range,
                                 f_prior=args.f_prior, regression_scaling=args.regression_scaling,
                                 budget_control=args.budget_control, joint_stopping=args.joint_stopping,
                                 adaptive_tolerance=args.adaptive_tolerance, stage_tolerances=stage_tolerances,
                                 signal_mode=args.signal_mode, adaptive_stage3_grid=args.adaptive_stage3_grid)
        path = args.output/"smoothing_40db.csv"
        save_comparison(rows, path)
        print("Comparison saved to", path.resolve())
        return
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
                    parser.error(f"Duplicate mode assignment for function {n}.")
                modes[n] = mode
    except ValueError:
        parser.error("Check function IDs and modes. Example --option 1 2 3 --function-modes 1=1 2=2 3=0")
    args.scan_order = _scan_order_code(args.scan_order, full_grid=args.raster)
    prefix = SCAN_ORDER_KEYS[args.scan_order] + "_" if args.raster else ""
    report=run_configured(raster_scan=args.raster,x_range=args.x_range,y_range=args.y_range,f_prior=args.f_prior,
           regression_scaling=args.regression_scaling,smoothing=args.joint_smoothing,
           joint_stopping=args.joint_stopping,adaptive_tolerance=args.adaptive_tolerance,
           stage_tolerances=stage_tolerances, signal_mode=args.signal_mode,
           adaptive_stage3_grid=args.adaptive_stage3_grid,
           detail_analysis=args.detail_analysis,
           budget_control=args.budget_control,fmax_refit=args.fmax_refit,compare_refit=args.compare_refit,
           refit_csv_path=(REFIT_CSV_PATH or args.output/"refit_comparison.csv") if args.compare_refit else None,
           fmax_mode=args.fmax_mode,fmax_budget=args.fmax_budget,
           energy_fraction=args.energy_fraction,scan_mode=args.scan_mode,function_modes=modes,regression_model=args.model,option=option,
           scan_order=args.scan_order,order_scope=args.order_scope,scan_center=args.scan_center,turn_spacing=args.turn_spacing,
           value_type=args.value_type,shape=args.shape if args.shape else GRID_SHAPE,center_mode=args.center_mode,
           threshold_policy=args.threshold_policy,rbf_pilot_tuning=args.tune_rbf,
           csv_path=CSV_PATH or args.output/f"{prefix}comparison.csv",
           stage_csv_path=STAGE_CSV_PATH or args.output/f"{prefix}stages.csv",
           data_dir=DATA_DIR or args.output/"data")
    if args.raster:
        print_raster_summary(report)
        if args.plots:
            for number, fig in raster_plots(report):
                base = f"{prefix}function{number}_{args.value_type}"
                fig.savefig(args.output/f"{base}.png", dpi=120, bbox_inches="tight")
                plt.close(fig)
                if SHOW_ROUTE:
                    item = next(group[number] for group in report["raster_results"].values() if number in group)
                    route = plot_scan_routes(item)
                    route.savefig(args.output/f"{base}_routes.png", dpi=120, bbox_inches="tight")
                    plt.close(route)
        print("Output folder", args.output.resolve())
        return
    save_comparison(report["progress"],args.output/"progress.csv")
    if args.detail_analysis:
        changes = [dict(scan_mode=mode, option=n, model=m, center=c, policy=p, value_type=item["mode"], **row)
                   for mode,c,p,m,n,item in iter_scans(report["experiments"]) for row in stage_change_rows(item)]
        if changes:
            save_comparison(changes, args.output/"stage_changes.csv")
            print("Changes between stages", (args.output/"stage_changes.csv").resolve())
    for _,_,_,_,n,item in iter_scans(report["experiments"]):
        known = item["has_ground_truth"]
        print(f"\n{SCAN_MODES[item['scan_mode']]} · {n} · {item['model_name']} · {item['center_name']} · {item['policy_name']}")
        print("Regression scaling", item["regression_scaling"], "| x", item["x_range"], "| y", item["y_range"])
        if item.get("smoothing") is not None:
            print("Smoothing", item["smoothing"])
        if item.get("signal_mode") not in (None, "legacy"):
            print(f"Signal mode {item['requested_signal_mode']} -> {item['signal_mode']} | "
                  f"Extra classification readings {item['signal_screen_n']}")
        if item.get("requested_signal_mode") == "auto":
            print(f"Initial mode {item['initial_signal_mode']} | Extra review readings {item['signal_review_n']}")
            for stage, event in item["signal_reviews"].items():
                print(f"  Stage {stage} | {event}")
        if item.get("joint_stopping") in STAGEWISE_RULES:
            limits = [f"S{h['stage']} {h['stage_test']} {h['prediction_tolerance']:.3%}"
                      for h in item["history"] if h["stage_test"]]
            print("Stagewise NRMSE limits", " | ".join(limits))
            if item.get("smoothing_weight") is not None:
                print(f"Fitted noise ratio {item['smoothing_noise_ratio']:.3%} | "
                      f"Component weight {item['smoothing_weight']:.3f}")
        columns = stage_change_columns(item["mode"]) if args.detail_analysis else ()
        print("Step     Measured        f_max" + "".join(f"{label:>19}" for _, label in columns)
              + ("       NRMSE" if known else ""))
        for row in item["progress"]:
            frequency = "—" if row["f_max"] is None else f"{row['f_max']:.6g}"
            error = ""
            if known:
                error = "           —" if row["nrmse"] is None else f"{row['nrmse']:12.4%}"
            changes = "".join(f"{row[key]:19.5g}" if row[key] is not None else f"{'—':>19}"
                              for key, _ in columns)
            print(f"{row['step']:<7}{row['measured']:10,d}{frequency:>13}{changes}{error}")
    if report["refit_comparison"]:
        print("\nRefit comparison on the common k=10 grid")
        for rec in report["refit_comparison"]:
            err = [f"{k}={rec[k]:.6g}" for k in ("common_amplitude_rmse","common_phase_rmse_rad","common_value_rmse")
                   if rec[k] is not None]
            rate=rec["common_avoidance_pct"]
            print(rec["scan_mode"],rec["option"],rec["model"],rec["fmax_refit"],rec["applied"],
                  rec["measured"],"points",f"{rate:.2f}%" if rate is not None else "—",
                  *err,f"{rec['compute_s']:.3f} s")
    print("\nResults on the common k=10 grid")
    for r in report["comparison"]:
        a=r["common_avoidance_pct"]
        pct=f"{a:.2f}%" if a is not None else "Unavailable"
        print(r["scan_name"], r["option"], r["model"], r["center"], r["policy"], r["measured"],"points",pct,
              f"{r['compute_s']:.3f} s")
        extra_label = "final checks" if r.get("joint_stopping") in ADAPTIVE_RULES else "frequency probes"
        print(f"  {r['n_fit']} original training points + {r['n_fmax_extra']} {extra_label} | {r['n_train_final']} final training points | Initial f_max {r['fmax_before']} | {r['fmax_status']}")
        if r.get("low_noise_threshold") is not None:
            print(f"  Noise cutoff {100*r['low_noise_threshold']:.2f}% | Selected rule {r['joint_stopping']}")
        if r.get("joint_stopping") in ADAPTIVE_RULES:
            print(f"  Calibration readings {r['calibration_n']} | Independent checks {r['validation_n']} | "
                  f"Adaptive base {100*r['adaptive_tolerance']:.4g}% | "
                  f"Raw prediction tolerance {100*r['prediction_tolerance']:.4g}%")
        if r["scan_mode"]==1:
            print("  Accelerated prediction",r["interpolation"],"| final / k10 NRMSE",r["nrmse_final"],r["nrmse_k10"],
                  "| truth avoidance (%)",r["truth_avoidance_pct"],"| strict pass",r["strict_pass"])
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
            save_plot(plot_stage_metrics(item),"progress")
            if args.detail_analysis:
                save_plot(plot_stage_changes(item), "stage_changes")
                for tag, fig in plot_stage_change_maps(item):
                    save_plot(fig, "stage_change_" + tag)
                for tag, fig in plot_stage_progression(item.get("ground_truth"), item["history"]):
                    save_plot(fig, "stages_" + tag)
            route_stage = min(len(item["history"]),args.route_stage or (2 if args.order_scope=="centers" else 1))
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
                if args.detail_analysis:
                    save_plot(plot_scan_results(*data,item["last_stats"]),"process")
            else:
                save_plot(show_measurement_results(item),"measurement")
            if item.get("prediction_k10") is not None:
                save_plot(plot_accelerated(item),"accelerated")
                for name,fig in plot_k10_figures(item):
                    save_plot(fig,"k10_"+name)
    print("Output folder",args.output.resolve())


if __name__=="__main__":
    main()
