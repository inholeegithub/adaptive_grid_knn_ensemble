#!/bin/sh
set -eu
tools=$(CDPATH='' cd -- "$(dirname "$0")" && pwd)
repo=$(CDPATH='' cd -- "$tools/../.." && pwd)
w=$(mktemp -d "${TMPDIR:-/tmp}/scan-stability.XXXXXXXX")
export repo w tools PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$w/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export SCAN_PREV="$w/old" SCAN_NOISE_WORKERS=2
export SCAN_LOCAL_TESTS=0
case "${1:-}" in
  --with-local-tests) export SCAN_LOCAL_TESTS=1 ;;
  --check|"") ;;
  *) echo "Usage: sh run.sh [--check|--with-local-tests]" >&2; exit 2 ;;
esac
echo "Working directory: $w"
cd "$w"
python3 - <<'PY'
from pathlib import Path
import subprocess,os,shutil,hashlib
src=Path(os.environ['repo'])
fl=Path(os.environ['tools'])/'inputs.sha256'
inputs=fl.read_text().splitlines()
if os.environ['SCAN_LOCAL_TESTS']=='1':
    inputs.extend(fl.with_name('local-tests.sha256').read_text().splitlines())
for line in inputs:
    sha,rel=line.split('  ',1)
    p=src/rel
    if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
        raise ValueError(f'Local benchmark input changed: {p}')
    for copy in ('old','release'):
        q=Path(copy)/rel
        q.parent.mkdir(exist_ok=True,parents=True)
        if copy=='old' and p.name.startswith('scan_7stage_retrain.'):
            q.write_bytes(subprocess.check_output(['git','-C',str(src),'show','31ad56b:'+rel]))
        else:shutil.copyfile(p,q)
assert hashlib.sha256(Path('old/scan_7stage_retrain.py').read_bytes()).hexdigest()=='2e7220b9fc1c7ef680d9143eb2f409bfcbf616627543c39d55347c8e21c2845f'
PY
export SCAN_SRC="$w/release"
if [ "${1:-}" = --check ]; then
    sh "$tools/regression.sh"
    python3 "$tools/verify_stability.py"
    for side in old release; do
        mkdir "$w/$side-check"
        cd "$w/$side-check"
        SCAN_SRC="$w/$side" python3 "$tools/holdout.py" --workers 1 --limit 1
    done
    exit 0
fi
for side in before checked;do
    mkdir -p "$w/$side/noise" "$w/$side/holdout"
    cd "$w/$side"
    if [ "$side" = before ];then export SCAN_SRC="$w/old";else export SCAN_SRC="$w/release";fi
    python3 "$tools/builtin.py" square --workers 3
    python3 "$tools/builtin.py" rectangles --workers 3
    python3 "$tools/noise_extra.py"
    python3 "$tools/density.py"
    python3 "$tools/holdout.py" --workers 8
    python3 "$tools/extremes.py"
done
python3 "$tools/builtin.py" public --workers 3
python3 "$tools/notebook_check.py"
cd "$w"
sh "$tools/regression.sh"
python3 "$tools/verify_stability.py" >verified.log 2>&1
python3 "$tools/analyze.py"
python3 "$tools/plots.py"
python3 "$tools/edge_maps.py"
cp -R "$tools" "$w/out/reproduce"
python3 "$tools/report.py"
echo "$w/out"
