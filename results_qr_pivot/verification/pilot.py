"""Generate the shared input and output references separately from the measured batches."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info


def scan(m, n, kind, model, order, source=None, detail=False):
    grid = m.input_grid(n, kind)
    if source is None:
        sensor = m.make_reader(grid, n, kind, settings=m.antenna_settings())[0]

        def read(stage, rc):
            return sensor(*grid.xy(rc).T)

    else:

        def read(stage, rc):
            return source[tuple(rc.T)]

    return m._joint_sample(
        grid,
        kind,
        read,
        model,
        4,
        m.RBF_MEMBERS,
        0.99,
        order,
        "all",
        None,
        None,
        2048,
        detail_analysis=detail,
    )


def pilot(group):
    import original as s

    assert all(c["num_threads"] == 1 for c in threadpool_info() if c["user_api"] == "blas")
    for n, field in list(product(range(1, 13), ["real", "complex"]))[group::4]:
        sc = scan(s, n, field, 1, 0)
        g = sc["grid"]
        rd = s.make_reader(g, n, field, settings=s.antenna_settings())[0]
        truth = s._fill_reference(sc, rd, independent=True)
        freq = s.estimate_ground_truth_f_max(truth, *g.lengths)
        spec = sc["grid_k10"]
        out = g.output_grid((spec["ny"], spec["nx"]))
        sc.update(
            has_ground_truth=True,
            ground_truth=truth,
            f_max_truth=freq,
            f_max_relative_error_pct=100 * abs(sc["f_max"] / freq - 1),
            prediction_grid_k10=out,
        )
        target = s._reference_k10(sc, out, rd)[0]
        sc["ground_truth_k10"] = target
        s._audit_scan(sc)
        name = "refs/%02d_%s" % (n, field)
        np.save(name + "_input", truth)
        np.save(name + "_out", target)
        Path(name + "_freq").write_text(str(freq))

        print(n, field, "input", g.shape, "output", out.shape, flush=True)


if __name__ == "__main__":
    pilot(int(sys.argv[1]))
