"""Run paired blind scans with the existing 300-scene design. Does not change the paper controller."""
import argparse
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
import time


def setup(repo):
    global sim, scan, np, core
    sys.path[:0] = [str(repo / 'results_generalization'), str(repo)]
    import blind_scan as sim
    import scan_7stage_retrain as scan
    import numpy as np
    sim.M = scan
    core = scan._joint_sample
    assert scan.BUDGET_CONTROL and scan.JOINT_REUSE and scan.JOINT_EARLY_LOCAL
    assert scan.FMAX_REL_TOL == .02 and scan.TARGET_AVOIDANCE == .6 and scan.FMAX_BUDGET == 2048
    assert scan.JOINT_ERROR == .003 and scan.NRMSE_TARGET == .01
    assert scan.JOINT_SMOOTHING == 'qr' and not scan.JOINT_ADAPTIVE_ORDER
    assert all(x['num_threads'] == 1 for x in sim.threadpool_info() if x["user_api"] == "blas")


def pc(x):
    return None if x is None else float(100*x)


def run_one(scene, mode):
    rule = mode if mode in ('baseline', 'strict') else 'adaptive'
    base = float(mode)/100 if rule == 'adaptive' else .003
    records = []
    logs = []

    def measure(*args, **kwargs):
        result = core(*args, **kwargs, joint_stopping=rule, adaptive_tolerance=base)
        assert result['joint_stopping'] == rule
        hist = result['history']
        assert not result.get("ground_truth") and 2 <= len(hist) <= 7
        stage_log = []
        for h in hist:
            nv = h['validation_n']
            v = h['validation_coords']
            assert nv == len(v) and nv <= h['checked'] <= h['new_measured']
            if nv:
                assert rule == 'adaptive' and h['frequency_change'] <= scan.FMAX_REL_TOL
                assert np.array_equal(v, h['batches'][-1])
                assert np.isfinite(h['validation_nrmse'])
                assert h['validation_pass'] == (h['validation_nrmse'] <= h['prediction_tolerance'])
                assert h['new_measured'] > nv
                assert h['cum_measured'] <= h['budget']
            stage_log.append(dict(calibration_n=h['calibration_n'],noise_est_pct=pc(h['estimated_noise_ratio']),
                                  tolerance_pct=pc(h['prediction_tolerance']),confirmation_pct=pc(h['confirmation_tolerance']),
                                  validation_n=nv,validation_pct=pc(h['validation_nrmse']),
                                  validation_pass=h['validation_pass'],
                                  validation_sha256=hashlib.sha256(v.astype('<i4').tobytes()).hexdigest() if nv else None))
        if rule == 'adaptive':
            assert result['estimated_noise_ratio'] is not None
            if result['stop_reason'] in sim.GOOD:
                assert stage_log[-1]['validation_pass'] is True
                assert hist[-1]['frequency_change'] <= scan.FMAX_REL_TOL
                v = hist[-1]['validation_coords']
                e = scan._relative_error(result['joint_surface'](points=result['grid'].unit_rc(v)),
                                         result['measured'][tuple(v.T)])
                assert abs(e-hist[-1]['validation_nrmse']) < 1.e-12
        else:
            assert result['calibration_n'] == result['validation_n'] == 0
        assert result['validation_n'] == sum(h['validation_n'] for h in hist)
        assert sum(h['checked'] + h['calibration_n'] + h.get('transfer_n',0) for h in hist) <= scan.FMAX_BUDGET
        records.append(dict(rule=rule,base_pct=pc(base) if rule=='adaptive' else None,
                            noise_est_pct=pc(result['estimated_noise_ratio']),
                            tolerance_pct=pc(result['prediction_tolerance']),
                            calibration_n=result['calibration_n'],validation_n=result['validation_n'],
                            attempts=sum(h['validation_n']>0 for h in hist),
                            rejected=sum(h['validation_pass'] is False for h in hist),
                            final_validation_pct=stage_log[-1]['validation_pct']))
        logs.extend(stage_log)
        return result

    scan._joint_sample = measure
    try:
        rows, stages = sim.run_field(scene)
    finally:
        scan._joint_sample = core
    for r, record in zip(rows, records, strict=True):
        r.update(record)
    for step, diag in zip(stages, logs, strict=True):
        step.update(diag)
    return rows, stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rules', nargs='+', default=['baseline','strict','0.30','0.10','0.20','0.50','0.75','1.00'],
                        help="baseline, strict, or an adaptive clean prediction tolerance in percent")
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--fields', nargs='+', help='Run only listed field IDs for a smoke test')
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep Python assertions enabled to check acquisition and scoring.")
    names = []
    for mode in args.rules:
        if mode in ('baseline', 'strict'):
            names.append(mode)
            continue
        try:
            percent = float(mode)
        except ValueError:
            parser.error("Use baseline, strict or a numeric percentage.")
        if not 0 < percent <= 1 or abs(100*percent-round(100*percent)) > 1.e-9:
            parser.error("Use an adaptive percentage from 0.01 to 1.00, in 0.01 increments.")
        names.append(f'adaptive_{round(percent*100):03d}')
    if len(set(names)) != len(names):
        parser.error("Each rule may appear once.")
    repo = args.repo.resolve()
    setup(repo)
    scenes = sim.design()
    if args.fields:
        scenes = [p for p in scenes if p['field_id'] in set(args.fields)]
        assert len(scenes)==len(set(args.fields))
    np.random.default_rng(sim.SEED).shuffle(scenes)
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=(repo,)) as pool:
        for mode, name in zip(args.rules, names, strict=True):
            print(name, 'started', flush=True)
            start = time.monotonic()
            rows, hist = [], []
            futures = [pool.submit(run_one, p, mode) for p in scenes]
            for i, job in enumerate(as_completed(futures), 1):
                results, steps = job.result()
                rows.extend(results)
                hist.extend(steps)
                if i % 50 == 0 or i == len(scenes):
                    print(name, len(rows), round(time.monotonic()-start, 2), flush=True)
            assert len(rows) == 16*len(scenes) == len(set(r['run_id'] for r in rows))
            sim.save(args.out/(name+'.csv'), sorted(rows, key=lambda r:r['run_id']))
            if name in ('adaptive_030', 'baseline', 'strict'):
                sim.save(args.out/(name+'_stages.csv'), sorted(hist, key=lambda h:(h['run_id'],h['stage'])))
            print(name, 'complete', sum(r['measured'] for r in rows), sum(r['converged'] for r in rows),
                  sum(r['est10_joint'] for r in rows), flush=True)


if __name__ == '__main__':
    main()
