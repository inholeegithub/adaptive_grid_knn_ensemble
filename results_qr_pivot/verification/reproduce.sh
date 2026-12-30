#!/bin/sh
# Rebuild in a fresh directory so reruns never overwrite the published measurements.
set -eu
scripts=$(CDPATH= cd "$(dirname "$0")" && pwd)
root=$(CDPATH= cd "$scripts/../.." && pwd)
case "${1:-full}" in
    full) repeats=100 ;;
    smoke) repeats=1 ;;
    *) echo "Usage: sh reproduce.sh [full|smoke]" >&2; exit 2 ;;
esac
baseline=a81edcd95a2f6ff85cf7523a4717b3743962c756
work=$(mktemp -d "${TMPDIR:-/tmp}/scan-qr.XXXXXXXX")
echo "Benchmark directory: $work"
git -C "$root" show "$baseline:scan_7stage_retrain.py" > "$work/original.py"
cp "$root/scan_7stage_retrain.py" "$work/revised.py"
cp "$scripts"/pilot.py "$scripts"/run_scans.py "$scripts"/same_reads.py "$scripts"/collect_results.py "$scripts"/launch.sh "$work"
cd "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
mkdir refs
for group in 0 1 2 3; do
    python3 pilot.py "$group"
done
if [ "$repeats" -eq 1 ]; then
    sh launch.sh original 1 1 1 all primary
    sh launch.sh revised 1 1 1 all matched
else
    sh launch.sh original 5 1 20 all primary
    sh launch.sh revised 5 1 20 all matched
    for version in original revised; do
        sh launch.sh "$version" 5 21 100 antenna extra
        sh launch.sh "$version" 8 21 100 other rest
    done
fi
python3 same_reads.py
python3 collect_results.py --export results --repeats "$repeats"
echo "Saved comparison: $work/results"
