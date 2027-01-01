"""Replay the locked scenes. Only the simulated instrument and the scorer see the SNR."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["MPLBACKEND"] = "Agg"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent


def setup(repo, program):
    global sim, m, runner
    sys.path.insert(0, str(repo / "results_adaptive_by_type"))
    import rerun as runner
    runner.setup(repo, program)
    sim, m = runner.b, runner.scan


def pct(x):
    return None if x is None else 100*float(x)


def scene(cohort, p, rule):
    grid = m.ScanGrid((sim.B, sim.B), (0., 1.), (0., 1.), regression_scaling="isotropic")
    rms = sim.rms_calibration(p, grid.x)
    core = m._joint_sample
    rows, logs, fits = [], [], []

    def instrument(grid, mode, read, *args, **kwargs):
        sc = core(grid, mode, read, *args, **kwargs, joint_stopping=rule)
        assert sc["joint_stopping"] == rule and sc["adaptive_tolerance"] == runner.EXPECTED[mode]
        assert sc.get("ground_truth") is None and sc["calibration_n"] == 112
        assert sc["validation_n"] == sum(h["validation_n"] for h in sc["history"])
        last = sc["history"][-1]
        if sc["stop_reason"] in sim.GOOD:
            assert last["validation_pass"] is True and last["frequency_change"] <= .02
        for h in sc["history"]:
            v = h["validation_coords"]
            assert len(v) == h["validation_n"]
            if len(v):
                assert h["frequency_change"] <= .02 and np.array_equal(v, h["batches"][-1])
                assert h["cum_measured"] <= h["budget"]
                passed = h["validation_score"] is not None and h["validation_score"] <= h["validation_limit"]
                if h["validation_kind"] == "regional":
                    assert len(v) == 256 and rule == "adaptive_spatial"
                    cells = ((v+1)*16-1)//grid.shape
                    assert np.array_equal(cells, np.indices((16,16)).reshape(2,-1).T)
                    passed = passed and h["validation_worst"] <= m.REGION_LIMIT
                else:
                    assert 24 <= len(v) <= 168
                assert passed == h["validation_pass"]
            else:
                assert h["validation_pass"] is not True
            meta.append(dict(validation_n=len(v), test=h["validation_kind"], raw_pct=pct(h["validation_nrmse"]),
                             validation_pct=pct(h["validation_score"]), worst_pct=pct(h["validation_worst"]),
                             limit_pct=pct(h["validation_limit"]), bend_pct=pct(h["validation_bend"]),
                             noise_rms_used=h["validation_sigma"], accepted=h["validation_pass"]))
        readings.update(calibration_n=sc["calibration_n"], validation_n=sc["validation_n"],
                        noise_est_pct=pct(sc["estimated_noise_ratio"]), budget=sc["budget"],
                        tolerance_pct=pct(sc["prediction_tolerance"]))
        return sc

    for kind in ("real","complex"):
        noise = sim.noise(p, kind, grid.shape)
        for snr in sim.LEVELS:
            for model in (1,2):
                meta, readings = [], {}
                with patch.object(m, "_joint_sample", instrument):
                    row, steps, fit, _, _ = sim.blind(p, kind, model, snr, grid, noise, rms)
                for step, extra in zip(steps, meta, strict=True):
                    logs.append(dict(cohort=cohort, policy=rule, **step, **extra))
                row.update(cohort=cohort, policy=rule, **readings)
                rows.append(row)
                fits.append(fit)
    # Acquire all 16 scans first. The estimator never receives scoring arrays.
    for row, fit in zip(rows, fits, strict=True):
        cache = {}
        for k in (5,10):
            stats = m.uniform_grid_stats(row["f_hat"], row["measured"], 1., 1., k)
            row[f"est{k}_E_pct"] = sim.score(p, row["kind"], fit, stats["nx"], cache)
            row[f"est{k}_N"] = stats["total"]
            row[f"est{k}_A_pct"] = 100*(1-row["measured"]/stats["total"])
    return rows, logs


def save(target, data):
    with target.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(data, key=lambda r:(r["run_id"],r["stage"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parent)
    parser.add_argument("--program", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rule", choices=["adaptive", "adaptive_spatial"], default="adaptive_spatial")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled.")
    repo = args.repo.resolve()
    program = (args.program or repo).resolve()
    setup(repo, program)
    sets = runner.load_fields(repo)
    sets["new"] = json.loads((HERE/"new_fields.json").read_text())
    assert len(set(x["field_id"] for group in sets.values() for x in group)) == 900
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    info = dict(program=runner.digest(program/"scan_7stage_retrain.py"), simulator=runner.digest(Path(sim.__file__)),
                cohorts=runner.FIELDS, third=runner.digest(HERE/"new_fields.json"), rule=args.rule,
                workers=args.workers, blas_threads=1, levels=sim.LEVELS, input_side=sim.B, limit=args.limit,
                python=platform.python_version(), platform=platform.platform(), numpy=np.__version__, scipy=sim.scipy.__version__)
    (dest/"protocol.json").write_text(json.dumps(info,indent=2)+"\n")
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=(repo,program)) as pool:
        for label, fields in sets.items():
            np.random.default_rng(23341).shuffle(fields)
            jobs = [pool.submit(scene, label, p, args.rule) for p in fields[:args.limit]]
            rows, histories = [], []
            for count, job in enumerate(as_completed(jobs),1):
                current, records = job.result()
                rows.extend(current)
                histories.extend(records)
                if count == 1 or count%20 == 0 or count == len(jobs):
                    print(label, count, len(rows), round(time.monotonic()-start,1), flush=True)
            save(dest/(label+".csv"), rows)
            save(dest/(label+"_stages.csv"), histories)


if __name__=="__main__":
    main()
