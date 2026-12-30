"""Run the notebook in memory for both models, truth modes and diagnostic settings."""

import sys
import contextlib
import io
import gc
from pathlib import Path
import numpy as np
import nbformat
from pilot import scan

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import scan_7stage_retrain as s

nb = nbformat.read(Path(s.__file__).with_suffix(".ipynb"), as_version=4)
nbformat.validate(nb)
for kind in ["real", "complex"]:
    for detail in (False, True):
        env = {"__name__": "__main__"}
        with contextlib.redirect_stdout(io.StringIO()):
            for i, c in enumerate(nb.cells):
                if c.cell_type != "code":
                    continue
                exec(compile(c.source, "notebook_cell_%d" % i, "exec"), env)
                if i == 1:
                    env.update(
                        OPTION=[7, 11],
                        SCAN_MODE=0,
                        VALUE_TYPE=kind,
                        REGRESSION_MODEL=0,
                        COMPARE_REFIT=False,
                        SHOW_ROUTE=False,
                        SHOW_PLOTS=False,
                        DETAIL_ANALYSIS=detail,
                        SHOW_FMAX_DIAGNOSTICS=False,
                        SHOW_ERROR_VS_SIGMA=False,
                        VERBOSE=False,
                    )
                if i == 7:
                    env["display"] = lambda *a: None
        items = list(env["iter_scans"](env["all_experiments"]))
        assert len(items) == 8, len(items)
        for mode, _, _, model, num, item in items:
            core = scan(s, num, kind, model, 1, detail=detail)
            assert np.array_equal(core["coords"], item["coords"]), (kind, detail, num, mode, model)
            assert np.array_equal(core["stages"], item["stages"])
            assert (mode == 1) == item["has_ground_truth"]
            assert all(("delta_s_pct" in h) == detail for h in item["history"])
            if mode == 1:
                assert item["audit"]["strict_pass"]
        print(
            kind,
            "detail",
            detail,
            [(mode, model, n, r["n_measured"]) for mode, _, _, model, n, r in items],
            flush=True,
        )
        env.clear()
        gc.collect()
print("OK")
