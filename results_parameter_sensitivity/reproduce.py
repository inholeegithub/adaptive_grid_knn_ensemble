"""Run all parameter sweeps and verification scans in a new output directory."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory to create for the replicated results")
    args = parser.parse_args()
    src = Path(__file__).resolve().parent
    dst = args.output.resolve()
    scan = Path(os.environ.get("SCAN_ROOT", src.parent)) / "scan_7stage_retrain.py"
    fingerprint = hashlib.sha256(scan.read_bytes()).hexdigest()
    if fingerprint != "4ba235e5ed5a43c9432995262abf18fefc52e341c68043df01714f6eb8e43a3b":
        print("Warning: the scanner differs from the version used for this report.")
    dst.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        SCAN_ROOT=str(scan.parent.resolve()),
        SCAN_OUTPUT=str(dst / "run"),
        MPLCONFIGDIR=str(dst / "mpl"),
        MPLBACKEND="Agg",
        PYTHONDONTWRITEBYTECODE="1",
    )

    def run(script, *options):
        subprocess.run([sys.executable, "-B", str(src / script), *options], env=env, check=True)

    run("sensitivity.py", "full", "baseline")
    for task in ("pilot", "axes", "joint", "fine", "detail", "neighbours", "verify"):
        run("sensitivity.py", task)
    run("check_repeat.py")
    run("confirm.py")
    if (src / "README.md").is_file():
        (dst / "README.md").write_bytes((src / "README.md").read_bytes())
    run("report.py")
    print(dst / "report.html")


if __name__ == "__main__":
    main()
