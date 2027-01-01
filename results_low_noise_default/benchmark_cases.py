"""Check all built-in cases with the default Joint Scan policy and both regressors."""
import argparse
import csv
from pathlib import Path
from verify_defaults import CUTOFF, ROOT
import scan_7stage_retrain as scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled.")
    assert Path(scan.__file__).resolve() == ROOT/"scan_7stage_retrain.py"
    rows, stages = [], []
    for mode in ("real", "complex"):
        for number in scan.BENCHMARK_IDS:
            results, trace = scan.joint_benchmark_pair(number, mode)
            for row in results:
                assert row["requested_joint_stopping"] == "low_noise_only"
                r = row["estimated_noise_ratio"]
                assert row["low_noise_threshold"] == CUTOFF[mode]
                selected = "adaptive_spatial" if r is not None and r <= CUTOFF[mode] else "adaptive"
                assert row["joint_stopping"] == selected
                hist = [h for h in trace if h["model"] == row["model"]]
                assert len(hist) == row["stages"] <= 7
                assert row["measured"] == sum(h["new"] for h in hist)
                assert row["validation_n"] == sum(h["validation_n"] for h in hist)
            rows.extend(results)
            stages.extend(trace)
    scan.check_benchmark_coverage(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in (("cases.csv", rows), ("case_stages.csv", stages)):
        with (args.out/name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    print(len(rows),"scans,",len(stages),"stages")


if __name__ == "__main__":
    main()
