set -eu
method=$1
workers=$2
first=$3
last=$4
which_cases=$5
path=$6
mkdir -p "$path"
i=0
jobs=""
while [ "$i" -lt "$workers" ]; do
 python3 -B run_scans.py "$method" "$i" "$workers" "$first" "$last" "$which_cases" "$path" > "$path/$method-$i.log" 2>&1 &
 jobs="$jobs $!"
 i=$((i+1))
done
status=0
for id in $jobs; do wait "$id" || status=1; done
wc -l "$path"/"$method"_*/runs.jsonl
exit "$status"
