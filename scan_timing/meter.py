"""Time non-overlapping sections of Joint Scan. The on-disk algorithm is never edited."""
import inspect
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps

from common import Counter, now, np, patch, scan

# Every interval belongs to one stage and one category. The output grid and the
# final input copy use stage 0 so these costs are not attributed to refinement.
BINS = ("reader", "grid", "priority", "probes", "route", "ingest", "phase", "fit", "predict",
        "profile", "fft1", "fft2", "order", "spectrum", "transfer", "spline", "scattered",
        "cross", "smooth", "reuse", "output", "control")
GROUPS = dict(selection=("grid", "priority", "probes", "route"),
              fft=("fft1", "fft2"), interpolation=("transfer", "spline", "scattered", "output"),
              ensemble=("fit", "predict"), spectral_rest=("order", "spectrum"),
              remaining=("ingest", "phase", "profile", "cross", "smooth", "reuse", "control"))
if sorted(k for names in GROUPS.values() for k in names) != sorted(set(BINS)-{"reader"}):
    raise RuntimeError("Time categories must form a partition.")


class Meter:
    def __init__(self):
        self.stage = 1
        self.name = "control"
        self.ns = defaultdict(Counter)
        self.calls = defaultdict(Counter)
        self.pool_size = Counter()

    def start(self):
        self.first = self.last = now()

    def switch(self, name, stage=None, stamp=None):
        t = now() if stamp is None else stamp
        saved = self.name
        self.ns[self.stage][saved] += t - self.last
        if stage is not None:
            self.stage = stage
        self.name, self.last = name, t
        return saved

    def finish(self):
        self.switch("control")
        elapsed = self.last - self.first
        if elapsed != sum(sum(r.values()) for r in self.ns.values()):
            raise RuntimeError("Missing or double-counted intervals.")
        return elapsed

    def timed(self, name):
        def decorate(fn):
            @wraps(fn)
            def run(*args, **kwargs):
                prev = self.switch(name)
                try:
                    return fn(*args, **kwargs)
                finally:
                    self.switch(prev)
                    self.calls[self.stage][name] += 1
            return run
        return decorate

    def spline(self, *args, **kwargs):
        f = self.timed("spline")(scan._surface)(*args, **kwargs)
        return self.timed("spline")(f)

    def predict(self, model, pool):
        self.pool_size[self.stage] += len(pool)
        return self.timed("predict")(model.predict_points)(pool)[1]


def instrument(meter):
    """Insert timing boundaries in a private copy. Reject missing or ambiguous anchors."""
    source = inspect.getsource(scan._joint_sample)
    anchors = {}

    def at(prefix, command, count=1):
        anchors[prefix] = (command, count)

    for fn, bucket in (("read", "route"), ("lattice", "grid"), ("probes", "probes"),
                       ("score", "control"), ("checkpoint", "control"), ("scattered", "scattered")):
        at("def " + fn + "(", f'@meter.timed("{bucket}")')
    at('times["acquisition"] +=', 'meter.switch("ingest")')
    at("return z[np.ix_(ys,xs)]", 'meter.switch("ingest")')
    at("freq = None", 'meter.switch("spectrum")', 2)
    at('times["frequency"] +=', 'meter.switch("control")')
    at("stage,batches = 1,", 'meter.switch("grid", 1)')
    at("info = choose_phase(", 'meter.switch("phase")')
    at("model = _new_ensemble(", 'meter.switch("fit")')
    at('times["fit"] +=', 'meter.switch("control")')
    at("stage,batches = 2,", 'meter.switch("control", 2)')
    at("u = _nodes(n,max(33", 'meter.switch("grid")')
    at("residuals.append(", 'meter.switch("profile")')
    at("q = probes(12 ", 'meter.switch("control")')
    at("bw,crest,_,_ =", 'meter.switch("profile")')
    at("if smooth:", 'meter.switch("control")')
    at("batches = []", 'meter.switch("control", stage)', 2)
    at("surface, sigma = _smooth_surface", 'meter.switch("smooth")')
    at('label = "spectral shrinkage"', 'meter.switch("control")')
    at("residual = surface(", 'meter.switch("smooth")')
    at("signal = np.mean(", 'meter.switch("control")')
    at("stage_cubic = _stage_cubic_backend(cubic_backend, stage)", 'meter.switch("grid")')
    at("fine = [_nodes", 'meter.switch("grid")')
    at("sharp = abs(", 'meter.switch("priority")')
    at("known = mask[", 'meter.switch("transfer")')
    at("if compare:", 'meter.switch("control")', 2)
    at("from scipy.interpolate import Clough", 'meter.switch("scattered")')
    at("q = probes(32)", 'meter.switch("control")')
    at("q = probes(32 if", 'meter.switch("control")')
    at("p,c = (block", 'meter.switch("cross")')
    at("for k in (3,5,", 'meter.switch("control")')
    at("if reuse and surface is", 'meter.switch("reuse", 0)')
    at('f = history[-1]["stage_fmax"]', 'meter.switch("control")')
    out = []
    found = Counter()
    for line in source.splitlines():
        body = line.lstrip()
        for prefix, (command, _) in anchors.items():
            if body.startswith(prefix):
                out.append(line[:len(line) - len(body)] + command)
                found[prefix] += 1
        out.append(line)
    for prefix, (_, count) in anchors.items():
        if found[prefix] != count:
            raise RuntimeError(f"Check timing boundary {prefix!r} in _joint_sample.")
    source = "\n".join(out)
    prediction = "model.predict_points(pool)[1]"
    if source.count(prediction) != 1:
        raise RuntimeError("Check the prediction call in _joint_sample.")
    source = source.replace(prediction, "meter.predict(model, pool)")
    scope = dict(vars(scan), meter=meter, _surface=meter.spline)
    scope["_radial_order"] = meter.timed("order")(scan._radial_order)
    exec(compile(source, "<timed Joint Scan>", "exec"), scope)
    return scope["_joint_sample"]


@contextmanager
def timed_sample(meter):
    def unexpected(*args, **kwargs):
        raise RuntimeError("D4 or local FFT reached the online joint controller.")
    with ExitStack() as stack:
        for key, name in (("fft", "fft1"), ("fft2", "fft2")):
            stack.enter_context(patch.object(np.fft, key, meter.timed(name)(getattr(np.fft, key))))
        for key in ("compute_4th_derivative_score", "compute_local_fft_hf_score"):
            stack.enter_context(patch.object(scan, key, unexpected))
        yield instrument(meter)
