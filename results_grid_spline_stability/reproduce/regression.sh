set -eu
export PYTHONPATH="$SCAN_SRC"
mkdir -p "$w/release_tests"
cd "$SCAN_SRC"
for f in test_*.py results*/test*.py results*/reproduce/test*.py; do
  [ -f "$f" ] || continue
  out="$w/release_tests/$(basename "$f" .py).txt"
  (cd "$(dirname "$f")" && python3 -m unittest -v "$(basename "$f" .py)") >"$out" 2>&1 || { tail -25 "$out";exit 1; }
  echo "$f"
  tail -3 "$out"
done
