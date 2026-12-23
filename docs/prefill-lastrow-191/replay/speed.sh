set -eu
cd "$(dirname "$0")"
mkdir -p samples
for name in "$@"; do
  id=1
  if [ "$name" = OU ]; then id=2; fi
  DUMP=samples/"$name" bash paired.sh both "$name" "$(python3 schedule.py "$name")" "$id" > "samples/$name.log" 2>&1
  tail -4 "samples/$name.log"
done
