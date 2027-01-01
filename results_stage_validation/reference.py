"""Extract the unmodified adaptive paths, excluding the post-scan research audits."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
COLUMNS = ("field_id block band count sigma rep location run_id kind model snr stage stop converged method measured "
           "f_hat route_sha256 readings_sha256 callback_reads signal_rms noise_rms pred_pct adjusted_pct change_pct "
           "est5_E_pct est5_N est10_E_pct est10_N noise_est_pct validation_n tolerance_pct").split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parent)
    args = parser.parse_args()
    src = args.repo.resolve()
    provenance = {}
    rows = []
    for group in ("discovery","holdout","new"):
        path = (src/"results_adaptive_by_type"/"raw"/(group+".csv") if group!="new"
                else src/"results_convergence_study"/"new_probe.csv")
        provenance[str(path.relative_to(src))] = hashlib.sha256(path.read_bytes()).hexdigest()
        data = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
        subset = data.loc[data.policy.eq("adaptive"), COLUMNS].copy()
        subset["cohort"], subset["policy"] = group, "adaptive"
        assert len(subset)==4800 and subset.measured.eq(subset.callback_reads).all()
        assert subset.run_id.is_unique and subset.field_id.nunique()==300
        rows.append(subset)
    all_runs = pd.concat(rows, ignore_index=True).sort_values("run_id")
    assert all_runs.run_id.is_unique
    assert all_runs.converged.sum()==3264
    all_runs.to_csv(HERE/"reference.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    (HERE/"reference_sources.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__":
    main()
